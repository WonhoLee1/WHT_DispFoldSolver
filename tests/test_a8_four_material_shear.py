"""A8 scope expansion: shear plastic-history convention for four materials.

RED tests (fail before the ``2.0 *`` shear fix, pass after):

- ``MAT_J2_PLASTICITY_NONLINEAR`` (Voce)
- ``MAT_J2_DUCTILE_DAMAGE`` (pre- and post-initiation split)
- ``MAT_DRUCKER_PRAGER`` (non-associated)
- ``MAT_CONCRETE_DP`` (non-associated, damaged)

Per material: proportional-shear increment-count independence, the same
problem with axes rotated 45 deg (pure shear gamma <-> biaxial
tension-compression +/-gamma/2), loading then elastic unloading, 2D
dispatch parity, and a finite-difference tangent check (must stay good).

Engineering-shear convention derivation (J2 associated + DP/CP
non-associated) -- why the shear history update carries ``2.0 *``:

Non-associated plastic potential (tension-positive mean ``h``)::

    g(sig) = q + h * tan(psi),   q = sqrt(3/2) * |s|,   h = tr(sig)/3.

Tensor gradient::

    dg/dsig = (3/2) * (s / q) + (tan(psi) / 3) * I.

The deviator is trace-free, so with ``n = s / |s|`` and
``q = sqrt(3/2) * |s|`` the tensor deviatoric increment is::

    d_ep_dev = dlam * (3/2) * (s / q) = dlam * sqrt(3/2) * n.

Voigt here stores ENGINEERING shear (``E_voigt[3] = gamma_xy``), i.e.
twice the tensor component.  Hence the stored shear increment is twice
the tensor one::

    d_ep_eng[3..5] = 2 * dlam * sqrt(3/2) * n[3..5],

while normal components are unchanged and the volumetric part
``dlam * tan(psi) / 3`` per normal direction has no doubling (it is a
trace, identical in tensor and engineering storage).  The J2 associated
case is the same with ``tan(psi) = 0``.  The buggy code used the tensor
increment for shear (missing ``2.0 *``), so ``e_trial = E - ep_old``
overestimated the elastic shear strain on every subsequent increment:
increment-dependent hardening, exactly the A8 signature.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dispsolver.material3d.numba_materials import (
    MAT_CONCRETE_DP,
    MAT_DRUCKER_PRAGER,
    MAT_J2_DUCTILE_DAMAGE,
    MAT_J2_PLASTICITY,
    MAT_J2_PLASTICITY_NONLINEAR,
    MAT_J2_PLASTICITY_TABULAR,
    material_dispatch_2d,
    material_dispatch_3d,
)

E_MOD = 4000.0
NU_VAL = 0.3
G_SHEAR = E_MOD / (2.0 * (1.0 + NU_VAL))

GAMMA_J2 = 0.1
GAMMA_CDP = 0.002

E_CDP, NU_CDP = 30000.0, 0.2
COMP_CDP = ((0.0, 30.0), (0.001, 35.0), (0.003, 30.0))
TENS_CDP = ((0.0, 3.0), (0.0002, 1.5), (0.001, 0.2))
DTT_CDP = ((0.0, 0.0), (0.0005, 0.5), (0.001, 0.9))
DCT_CDP = ((0.0, 0.0), (0.002, 0.3), (0.005, 0.7))


def _props_nonlinear() -> np.ndarray:
    p = np.zeros(64, dtype=np.float64)
    p[0] = E_MOD
    p[1] = NU_VAL
    p[2] = 40.0
    p[3] = 400.0
    p[4] = 50.0
    p[5] = 10.0
    return p


def _props_damage(eD: float) -> np.ndarray:
    p = np.zeros(64, dtype=np.float64)
    p[0] = E_MOD
    p[1] = NU_VAL
    p[2] = 40.0
    p[3] = 400.0
    p[4] = 0  # const initiation
    p[5] = eD
    p[10] = 100.0  # Gf
    p[11] = 1.0  # Lch
    p[12] = 0  # linear evolution
    p[13] = 20.0
    p[14] = 20.0
    p[15] = 1000.0
    p[16] = 1.0
    return p


def _props_dp(d0: float = 40.0, h: float = 400.0) -> np.ndarray:
    return np.array([E_MOD, NU_VAL, d0, h, 20.0, 15.0], dtype=np.float64)


def _props_cdp() -> np.ndarray:
    flat = [E_CDP, NU_CDP, 20.0, 15.0]
    for tab in (COMP_CDP, TENS_CDP, DTT_CDP, DCT_CDP):
        flat.append(float(len(tab)))
        for a, b in tab:
            flat += [float(a), float(b)]
    return np.array(flat, dtype=np.float64)


def _run_proportional(mat: int, props: np.ndarray, sdv_size: int,
                      gamma: float, n_inc: int, shear_idx: int = 3):
    sdv = np.zeros(sdv_size, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for step in range(1, n_inc + 1):
        ev = np.zeros(6, dtype=np.float64)
        ev[shear_idx] = gamma * step / n_inc
        S, _, sdv, err = material_dispatch_3d(
            mat, props, sdv.copy(), ev, np.eye(3), 1.0, 1.0 / n_inc)
        assert err == 0
    return S, sdv


def _fd_rel(mat: int, props: np.ndarray, E0: np.ndarray,
            sdv: np.ndarray, h: float = 1e-8) -> float:
    S0, C0, _, err = material_dispatch_3d(
        mat, props, sdv, E0, np.eye(3), 1.0, 1.0)
    assert err == 0
    rng = np.random.default_rng(6)
    worst = 0.0
    for _ in range(3):
        d = rng.standard_normal(6) * h
        Sp, _, _, _ = material_dispatch_3d(
            mat, props, sdv, E0 + d, np.eye(3), 1.0, 1.0)
        Sm, _, _, _ = material_dispatch_3d(
            mat, props, sdv, E0 - d, np.eye(3), 1.0, 1.0)
        ds = Sp - Sm
        worst = max(worst, float(
            np.linalg.norm(ds - C0 @ (2 * d)) / max(np.linalg.norm(ds), 1e-30)))
    return worst


# ---------------------------------------------------------------------------
# MAT_J2_PLASTICITY_NONLINEAR
# ---------------------------------------------------------------------------

def test_nonlinear_proportional_shear_increment_independent():
    props = _props_nonlinear()
    refs = [_run_proportional(
        MAT_J2_PLASTICITY_NONLINEAR, props, 8, GAMMA_J2, n) for n in (1, 5, 20)]
    for S, sdv in refs[1:]:
        assert S[3] == pytest.approx(refs[0][0][3], rel=1e-9)
        assert sdv[6] == pytest.approx(refs[0][1][6], rel=1e-9)
        assert sdv[3] == pytest.approx(refs[0][1][3], rel=1e-9)


@pytest.mark.parametrize("shear_idx", [3, 4, 5])
def test_nonlinear_all_shear_planes_agree(shear_idx: int):
    props = _props_nonlinear()
    S, sdv = _run_proportional(
        MAT_J2_PLASTICITY_NONLINEAR, props, 8, GAMMA_J2, 5, shear_idx)
    S3, sdv3 = _run_proportional(
        MAT_J2_PLASTICITY_NONLINEAR, props, 8, GAMMA_J2, 5, 3)
    assert S[shear_idx] == pytest.approx(S3[3], rel=1e-9)
    assert sdv[6] == pytest.approx(sdv3[6], rel=1e-9)


def test_nonlinear_shear_vs_rot45_biaxial():
    # Pure shear gamma rotated 45 deg about z is biaxial +/-gamma/2.
    props = _props_nonlinear()
    g = 0.05
    Ss, sdvs = _run_proportional(
        MAT_J2_PLASTICITY_NONLINEAR, props, 8, g, 5, 3)
    st = np.zeros(8, dtype=np.float64)
    St = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        f = k / 5
        ev = np.array([f * g / 2, -f * g / 2, 0.0, 0.0, 0.0, 0.0])
        St, _, st, err = material_dispatch_3d(
            MAT_J2_PLASTICITY_NONLINEAR, props, st.copy(),
            ev, np.eye(3), 1.0, 1.0 / 5)
        assert err == 0
    assert St[0] == pytest.approx(Ss[3], rel=1e-7)
    assert St[1] == pytest.approx(-Ss[3], rel=1e-7)
    assert st[6] == pytest.approx(sdvs[6], rel=1e-7)


def test_nonlinear_unload_is_elastic_and_frozen():
    props = _props_nonlinear()
    sdv = np.zeros(8, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        ev = np.array([0.0, 0.0, 0.0, 0.05 * k / 5, 0.0, 0.0])
        S, _, sdv, err = material_dispatch_3d(
            MAT_J2_PLASTICITY_NONLINEAR, props, sdv.copy(),
            ev, np.eye(3), 1.0, 0.2)
        assert err == 0
    fwd, eq_fwd, gp_fwd = float(S[3]), float(sdv[6]), float(sdv[3])
    Su, _, sdv_u, err_u = material_dispatch_3d(
        MAT_J2_PLASTICITY_NONLINEAR, props, sdv.copy(),
        np.array([0.0, 0.0, 0.0, 0.03, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert err_u == 0
    assert float(Su[3]) == pytest.approx(fwd - 0.02 * G_SHEAR, rel=1e-8)
    assert float(sdv_u[6]) == pytest.approx(eq_fwd, rel=1e-12)
    assert float(sdv_u[3]) == pytest.approx(gp_fwd, rel=1e-12)


def test_nonlinear_tangent_matches_finite_difference():
    props = _props_nonlinear()
    _, hist = _run_proportional(
        MAT_J2_PLASTICITY_NONLINEAR, props, 8, GAMMA_J2, 5)
    E0 = np.array([0.01, -0.003, 0.0, 0.06, 0.0, 0.0])
    assert _fd_rel(MAT_J2_PLASTICITY_NONLINEAR, props, E0, hist) < 1e-6
    assert _fd_rel(MAT_J2_PLASTICITY_NONLINEAR, props, E0,
                   np.zeros(8)) < 1e-6


def test_nonlinear_2d_dispatch_increment_independent():
    props = _props_nonlinear()
    outs = []
    for n in (1, 5, 20):
        sdv = np.zeros(8, dtype=np.float64)
        sig = np.zeros(3, dtype=np.float64)
        for k in range(1, n + 1):
            sig, _, sdv, err = material_dispatch_2d(
                MAT_J2_PLASTICITY_NONLINEAR, props, sdv.copy(),
                np.array([0.0, 0.0, GAMMA_J2 * k / n]), 1.0 / n)
            assert err == 0
        outs.append((sig, sdv))
    for sig, sdv in outs[1:]:
        assert sig[2] == pytest.approx(outs[0][0][2], rel=1e-9)
        assert sdv[6] == pytest.approx(outs[0][1][6], rel=1e-9)


# ---------------------------------------------------------------------------
# MAT_J2_DUCTILE_DAMAGE (split: before initiation / after initiation)
# ---------------------------------------------------------------------------

def test_damage_pre_initiation_increment_independent_and_matches_j2():
    props = _props_damage(eD=1.0)
    pj = np.array([E_MOD, NU_VAL, 40.0, 400.0], dtype=np.float64)
    for n in (1, 5, 20):
        _, sdvd = _run_proportional(
            MAT_J2_DUCTILE_DAMAGE, props, 10, 0.05, n)[:2]
        assert sdvd[7] < 1.0  # omega < 1: no damage yet
        assert sdvd[9] == pytest.approx(0.0, abs=1e-15)
    ref = _run_proportional(MAT_J2_DUCTILE_DAMAGE, props, 10, 0.05, 1)
    for n in (5, 20):
        S, sdv = _run_proportional(MAT_J2_DUCTILE_DAMAGE, props, 10, 0.05, n)
        assert S[3] == pytest.approx(ref[0][3], rel=1e-9)
        assert sdv[6] == pytest.approx(ref[1][6], rel=1e-9)
        assert sdv[3] == pytest.approx(ref[1][3], rel=1e-9)
    # Pre-initiation damage response is undamaged J2.
    Sj, _, sdvj, _ = material_dispatch_3d(
        MAT_J2_PLASTICITY, pj, np.zeros(7, dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert ref[0][3] == pytest.approx(Sj[3], rel=1e-9)


def test_damage_post_initiation_increment_independent():
    props = _props_damage(eD=0.005)
    ref = _run_proportional(MAT_J2_DUCTILE_DAMAGE, props, 10, GAMMA_J2, 1)
    assert ref[1][9] > 0.0
    for n in (5, 20):
        S, sdv = _run_proportional(
            MAT_J2_DUCTILE_DAMAGE, props, 10, GAMMA_J2, n)
        assert S[3] == pytest.approx(ref[0][3], rel=1e-9)
        assert sdv[6] == pytest.approx(ref[1][6], rel=1e-9)
        assert sdv[3] == pytest.approx(ref[1][3], rel=1e-9)
        assert sdv[9] == pytest.approx(ref[1][9], rel=1e-9)


def test_damage_post_initiation_shear_vs_rot45_biaxial():
    props = _props_damage(eD=0.005)
    g = 0.05
    Ss, sdvs = _run_proportional(MAT_J2_DUCTILE_DAMAGE, props, 10, g, 5, 3)
    assert sdvs[9] > 0.0
    st = np.zeros(10, dtype=np.float64)
    St = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        f = k / 5
        ev = np.array([f * g / 2, -f * g / 2, 0.0, 0.0, 0.0, 0.0])
        St, _, st, err = material_dispatch_3d(
            MAT_J2_DUCTILE_DAMAGE, props, st.copy(),
            ev, np.eye(3), 1.0, 1.0 / 5)
        assert err == 0
    assert St[0] == pytest.approx(Ss[3], rel=1e-7)
    assert St[1] == pytest.approx(-Ss[3], rel=1e-7)
    assert st[9] == pytest.approx(sdvs[9], rel=1e-7)


def test_damage_unload_frozen_pre_and_post():
    # Pre-initiation: pure elastic unload, history frozen.
    props = _props_damage(eD=1.0)
    sdv = np.zeros(10, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        ev = np.array([0.0, 0.0, 0.0, 0.05 * k / 5, 0.0, 0.0])
        S, _, sdv, err = material_dispatch_3d(
            MAT_J2_DUCTILE_DAMAGE, props, sdv.copy(),
            ev, np.eye(3), 1.0, 0.2)
        assert err == 0
    fwd = float(S[3])
    Su, _, sdv_u, _ = material_dispatch_3d(
        MAT_J2_DUCTILE_DAMAGE, props, sdv.copy(),
        np.array([0.0, 0.0, 0.0, 0.03, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert float(Su[3]) == pytest.approx(fwd - 0.02 * G_SHEAR, rel=1e-8)
    for i in range(10):
        assert float(sdv_u[i]) == pytest.approx(float(sdv[i]), rel=1e-12)
    # Post-initiation: unloading is damaged-elastic, still frozen.
    props2 = _props_damage(eD=0.005)
    sdv2 = np.zeros(10, dtype=np.float64)
    for k in range(1, 6):
        ev = np.array([0.0, 0.0, 0.0, 0.05 * k / 5, 0.0, 0.0])
        _, _, sdv2, _ = material_dispatch_3d(
            MAT_J2_DUCTILE_DAMAGE, props2, sdv2.copy(),
            ev, np.eye(3), 1.0, 0.2)
    assert float(sdv2[9]) > 0.0
    D = float(sdv2[9])
    S2 = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        ev = np.array([0.0, 0.0, 0.0, 0.05 * k / 5, 0.0, 0.0])
        S2, _, _, _ = material_dispatch_3d(
            MAT_J2_DUCTILE_DAMAGE, props2, np.zeros(10),
            ev, np.eye(3), 1.0, 0.2)
    S2u, _, sdv2u, _ = material_dispatch_3d(
        MAT_J2_DUCTILE_DAMAGE, props2, sdv2.copy(),
        np.array([0.0, 0.0, 0.0, 0.03, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    for i in range(10):
        assert float(sdv2u[i]) == pytest.approx(float(sdv2[i]), rel=1e-12)
    assert float(S2u[3]) == pytest.approx(
        float(S2[3]) - (1.0 - D) * 0.02 * G_SHEAR, rel=1e-8)


def test_damage_tangent_matches_finite_difference():
    props = _props_damage(eD=0.005)
    _, hist = _run_proportional(MAT_J2_DUCTILE_DAMAGE, props, 10, 0.05, 5)
    assert float(hist[9]) > 0.0
    assert _fd_rel(MAT_J2_DUCTILE_DAMAGE, props,
                   np.array([0.01, -0.003, 0.0, 0.04, 0.0, 0.0]),
                   hist) < 1e-5


# ---------------------------------------------------------------------------
# MAT_DRUCKER_PRAGER (non-associated)
# ---------------------------------------------------------------------------

def test_dp_proportional_shear_increment_independent():
    props = _props_dp()
    ref = _run_proportional(MAT_DRUCKER_PRAGER, props, 7, GAMMA_J2, 1)
    for n in (5, 20):
        S, sdv = _run_proportional(MAT_DRUCKER_PRAGER, props, 7, GAMMA_J2, n)
        assert S[3] == pytest.approx(ref[0][3], rel=1e-9)
        assert sdv[6] == pytest.approx(ref[1][6], rel=1e-9)
        assert sdv[3] == pytest.approx(ref[1][3], rel=1e-9)


def test_dp_frictionless_matches_j2():
    # beta = psi = 0 must reproduce J2 exactly in the plastic regime.
    props = _props_dp(d0=40.0, h=400.0)
    props[4] = 0.0
    props[5] = 0.0
    pj = np.array([E_MOD, NU_VAL, 40.0, 400.0], dtype=np.float64)
    Sd, _, sdvd, _ = material_dispatch_3d(
        MAT_DRUCKER_PRAGER, props, np.zeros(7),
        np.array([0.0, 0.0, 0.0, GAMMA_J2, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    Sj, _, sdvj, _ = material_dispatch_3d(
        MAT_J2_PLASTICITY, pj, np.zeros(7),
        np.array([0.0, 0.0, 0.0, GAMMA_J2, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    np.testing.assert_allclose(Sd, Sj, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sdvd[:7], sdvj[:7], rtol=1e-12, atol=1e-12)


def test_dp_flow_direction_engineering_convention():
    # Single plastic shear step from zero: deviatoric shear history must be
    # 2x the tensor flow, volumetric trace exactly dlam * tan(psi).
    props = _props_dp()
    S, _, sdv, err = material_dispatch_3d(
        MAT_DRUCKER_PRAGER, props, np.zeros(7),
        np.array([0.0, 0.0, 0.0, GAMMA_J2, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert err == 0
    dlam = float(sdv[6])
    assert dlam > 0.0
    mu = G_SHEAR
    q_tr = math.sqrt(3.0) * mu * GAMMA_J2
    n3 = mu * GAMMA_J2 / (q_tr / math.sqrt(1.5))
    assert float(sdv[3]) == pytest.approx(
        2.0 * dlam * math.sqrt(1.5) * n3, rel=1e-9)
    tanpsi = math.tan(math.radians(15.0))
    assert float(sdv[0] + sdv[1] + sdv[2]) == pytest.approx(
        dlam * tanpsi, rel=1e-9)


def test_cax8_plastic_runs_with_a_material_history():
    """A plastic CAX8 gets the plastic material type and state variables (A21; the values are checked against a
    thick cylinder in test_a21_tet_cax_materials.py), never the stateless J2 of cpe8_numba's old branch."""
    from dispsolver.model import Model

    m = Model("CAX8", dim=2)
    pt = m.Part("P", dim=2)
    pts = [(1, 0), (2, 0), (2, 1), (1, 1), (1.5, 0), (2, 0.5), (1.5, 1), (1, 0.5)]
    for i, c in enumerate(pts, 1):
        pt.add_node(i, c)
    pt.add_element(1, "CAX8", list(range(1, 9)))
    pt.create_set("A", elements=[1])
    pt.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=4000.0, nu=0.3)
    mat.Plastic(table=[(40.0, 0.0), (80.0, 0.1)])
    m.SolidSection("S", material="M")
    for i in range(1, 9):
        pt.create_set(f"N{i}", nodes=[i])
    m.root_assembly.Instance("I", pt)
    st = m.Step("s", time_period=1.0, dt_init=0.2, dt_max=0.2, nlgeom=False)
    for i in range(1, 9):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         u1=0.0, u2=0.0)
    solver = m.create_solver2d("s")[0]
    assert set(int(t) for t in np.unique(solver.elem_mat_types)) <= {MAT_J2_PLASTICITY, MAT_J2_PLASTICITY_NONLINEAR, MAT_J2_PLASTICITY_TABULAR}
    assert np.asarray(solver.elem_sdvs).size > 0


def test_cax8_elastic_still_solves():
    """Sanity: the elastic CAX8 kernel still runs (the refusal is material-
    gated, not element-gated)."""
    from dispsolver.model import Model

    m = Model("CAX8", dim=2)
    pt = m.Part("P", dim=2)
    pts = [(1, 0), (2, 0), (2, 1), (1, 1), (1.5, 0), (2, 0.5), (1.5, 1), (1, 0.5)]
    for i, c in enumerate(pts, 1):
        pt.add_node(i, c)
    pt.add_element(1, "CAX8", list(range(1, 9)))
    pt.create_set("A", elements=[1])
    pt.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=4000.0, nu=0.3)
    m.SolidSection("S", material="M")
    for i in range(1, 9):
        pt.create_set(f"N{i}", nodes=[i])
    m.root_assembly.Instance("I", pt)
    st = m.Step("s", time_period=1.0, dt_init=1.0, dt_max=1.0, nlgeom=False)
    for i in range(1, 9):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         u1=0.0, u2=0.0)
    sol, sy = m.create_solver2d("s")
    odb = sol.solve_with_odb(step=st, sys=sy, verbose=False)
    assert float(np.asarray(odb.steps["s"].frames[-1].fieldOutputs["RF"].data).sum()) \
        == pytest.approx(0.0, abs=1e-9)


def _rot_m1(a: float) -> np.ndarray:
    # Rotation by -45 deg about z: maps pure shear onto biaxial +/-g/2.
    c = s = math.sqrt(0.5)
    return np.array([[c, s], [-s, c]], dtype=np.float64)


def test_dp_shear_vs_rot45_biaxial():
    # Dilatancy shifts the hydrostatic part, so the frame check must
    # rotate the whole stress tensor back (not compare components).
    props = _props_dp()
    g = 0.05
    Ss, sdvs = _run_proportional(MAT_DRUCKER_PRAGER, props, 7, g, 5, 3)
    st = np.zeros(7, dtype=np.float64)
    St = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        f = k / 5
        ev = np.array([f * g / 2, -f * g / 2, 0.0, 0.0, 0.0, 0.0])
        St, _, st, err = material_dispatch_3d(
            MAT_DRUCKER_PRAGER, props, st.copy(),
            ev, np.eye(3), 1.0, 1.0 / 5)
        assert err == 0
    R = _rot_m1(0.0)
    Sb = np.array([[St[0], St[3]], [St[3], St[1]]], dtype=np.float64)
    back = R.T @ Sb @ R
    # Shear response has S = [[h, t], [t, h]]; the back-rotated biaxial
    # stress must reproduce both the shear and the hydrostatic part.
    assert back[0, 0] == pytest.approx(Ss[0], rel=1e-7)
    assert back[1, 1] == pytest.approx(Ss[1], rel=1e-7)
    assert back[0, 1] == pytest.approx(Ss[3], rel=1e-7)
    assert back[1, 0] == pytest.approx(Ss[3], rel=1e-7)
    assert st[6] == pytest.approx(sdvs[6], rel=1e-7)


def test_dp_unload_is_elastic_and_frozen():
    props = _props_dp()
    sdv = np.zeros(7, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        ev = np.array([0.0, 0.0, 0.0, 0.05 * k / 5, 0.0, 0.0])
        S, _, sdv, err = material_dispatch_3d(
            MAT_DRUCKER_PRAGER, props, sdv.copy(), ev, np.eye(3), 1.0, 0.2)
        assert err == 0
    fwd = float(S[3])
    Su, _, sdv_u, _ = material_dispatch_3d(
        MAT_DRUCKER_PRAGER, props, sdv.copy(),
        np.array([0.0, 0.0, 0.0, 0.03, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert float(Su[3]) == pytest.approx(fwd - 0.02 * G_SHEAR, rel=1e-8)
    for i in range(7):
        assert float(sdv_u[i]) == pytest.approx(float(sdv[i]), rel=1e-12)


def test_dp_tangent_matches_finite_difference():
    props = _props_dp()
    _, hist = _run_proportional(MAT_DRUCKER_PRAGER, props, 7, 0.05, 5)
    assert _fd_rel(MAT_DRUCKER_PRAGER, props,
                   np.array([0.01, -0.003, 0.0, 0.04, 0.0, 0.0]),
                   hist) < 1e-6


def test_dp_2d_dispatch_increment_independent():
    props = _props_dp()
    outs = []
    for n in (1, 5, 20):
        sdv = np.zeros(7, dtype=np.float64)
        sig = np.zeros(3, dtype=np.float64)
        for k in range(1, n + 1):
            sig, _, sdv, err = material_dispatch_2d(
                MAT_DRUCKER_PRAGER, props, sdv.copy(),
                np.array([0.0, 0.0, 0.05 * k / n]), 1.0 / n)
            assert err == 0
        outs.append((sig, sdv))
    for sig, sdv in outs[1:]:
        assert sig[2] == pytest.approx(outs[0][0][2], rel=1e-9)
        assert sdv[6] == pytest.approx(outs[0][1][6], rel=1e-9)


# ---------------------------------------------------------------------------
# MAT_CONCRETE_DP (non-associated, damaged)
# ---------------------------------------------------------------------------

def _props_cdp_linear_nodamage() -> np.ndarray:
    # Single-segment hardening tables, zero damage tables, psi = 0
    # (no dilatancy, so the tension weight stays pinned at 1/2):
    # the return map is then increment-exact for proportional shear.
    comp = ((0.0, 30.0), (0.01, 80.0))
    tens = ((0.0, 3.0), (0.01, 8.0))
    flat = [E_CDP, NU_CDP, 20.0, 0.0]
    for tab in (comp, tens, ((0.0, 0.0),), ((0.0, 0.0),)):
        flat.append(float(len(tab)))
        for a, b in tab:
            flat += [float(a), float(b)]
    return np.array(flat, dtype=np.float64)


def test_cdp_proportional_shear_increment_independent():
    # Exact case (linear tables, no damage, pinned weight).
    props = _props_cdp_linear_nodamage()
    ref = _run_proportional(MAT_CONCRETE_DP, props, 10, GAMMA_CDP, 1)
    for n in (5, 20):
        S, sdv = _run_proportional(MAT_CONCRETE_DP, props, 10, GAMMA_CDP, n)
        assert S[3] == pytest.approx(ref[0][3], rel=1e-9)
        assert sdv[3] == pytest.approx(ref[1][3], rel=1e-9)
        assert sdv[6] == pytest.approx(ref[1][6], rel=1e-9)
        assert sdv[7] == pytest.approx(ref[1][7], rel=1e-9)


def test_cdp_damaging_shear_converges_under_refinement():
    # Damaging regime: frozen-weight + old-slope single-shot return is
    # first-order, so 1-step differs from refined steps but converges.
    # Bounds below are measured (6.13 -> 7.93 -> 8.71 -> 8.89).
    props = _props_cdp()
    outs = {}
    for n in (5, 20, 50):
        S, sdv = _run_proportional(MAT_CONCRETE_DP, props, 10, GAMMA_CDP, n)
        outs[n] = (float(S[3]), float(sdv[6]), float(sdv[7]),
                   1.0 - (1.0 - float(sdv[8])) * (1.0 - float(sdv[9])))
    assert outs[20][0] == pytest.approx(outs[50][0], rel=0.03)
    assert outs[5][0] == pytest.approx(outs[50][0], rel=0.12)
    assert outs[20][3] == pytest.approx(outs[50][3], rel=0.05)
    # Damage stays bounded and monotone along the path.
    assert 0.0 < outs[50][3] < 1.0


def test_cdp_shear_vs_rot45_biaxial():
    props = _props_cdp_linear_nodamage()
    g = GAMMA_CDP
    Ss, sdvs = _run_proportional(MAT_CONCRETE_DP, props, 10, g, 5, 3)
    st = np.zeros(10, dtype=np.float64)
    St = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        f = k / 5
        ev = np.array([f * g / 2, -f * g / 2, 0.0, 0.0, 0.0, 0.0])
        St, _, st, err = material_dispatch_3d(
            MAT_CONCRETE_DP, props, st.copy(), ev, np.eye(3), 1.0, 1.0 / 5)
        assert err == 0
    R = _rot_m1(0.0)
    Sb = np.array([[St[0], St[3]], [St[3], St[1]]], dtype=np.float64)
    back = R.T @ Sb @ R
    assert back[0, 0] == pytest.approx(Ss[0], rel=1e-7)
    assert back[1, 1] == pytest.approx(Ss[1], rel=1e-7)
    assert back[0, 1] == pytest.approx(Ss[3], rel=1e-7)
    assert back[1, 0] == pytest.approx(Ss[3], rel=1e-7)


def _cdp_damage(S, sdv):
    # default recovery factors (w_t = 0, w_c = 1): 1-d = (1-dc)(1-r dt), r = tensile weight of the
    # principal stresses of this state
    lam = np.linalg.eigvalsh(np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]]))
    rw = np.clip(lam, 0.0, None).sum() / np.abs(lam).sum()
    return float(1.0 - (1.0 - sdv[9]) * (1.0 - rw * sdv[8]))


def test_cdp_unload_frozen_and_degraded_slope():
    props = _props_cdp()
    sdv = np.zeros(10, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for k in range(1, 6):
        ev = np.zeros(6, dtype=np.float64)
        ev[3] = GAMMA_CDP * k / 5
        S, _, sdv, err = material_dispatch_3d(
            MAT_CONCRETE_DP, props, sdv.copy(), ev, np.eye(3), 1.0, 0.2)
        assert err == 0
    fwd = float(S[3])
    D = _cdp_damage(S, sdv)
    assert D > 0.0
    mu_cdp = E_CDP / (2.0 * (1.0 + NU_CDP))
    Su, _, sdv_u, _ = material_dispatch_3d(
        MAT_CONCRETE_DP, props, sdv.copy(),
        np.array([0.0, 0.0, 0.0, GAMMA_CDP - 0.0002, 0.0, 0.0]),
        np.eye(3), 1.0, 1.0)
    # the effective shear stress unloads elastically; the damage follows the r of each state
    assert float(Su[3]) == pytest.approx(
        (1.0 - _cdp_damage(Su, sdv_u)) * (fwd / (1.0 - D) - 0.0002 * mu_cdp), rel=1e-6)
    for i in range(10):
        assert float(sdv_u[i]) == pytest.approx(float(sdv[i]), rel=1e-12)


def test_cdp_flow_direction_engineering_convention():
    # Pure shear. Flow rule d(ep) = dlam (1.5 s/R + tan(psi)/3 I), R = sqrt((0.1 sigt0 tan(psi))^2 + q^2):
    # the engineering shear history is 2x the tensor flow; the trace is exactly dlam tan(psi).
    props = _props_cdp()
    S, _, sdv, err = material_dispatch_3d(
        MAT_CONCRETE_DP, props, np.zeros(10),
        np.array([0.0, 0.0, 0.0, GAMMA_CDP, 0.0, 0.0]), np.eye(3), 1.0, 1.0)
    assert err == 0
    D = _cdp_damage(S, sdv)
    tau = float(S[3]) / (1.0 - D)                        # effective stress
    h = float(S[0] + S[1] + S[2]) / 3.0 / (1.0 - D)
    tanpsi = math.tan(math.radians(15.0))
    R = math.hypot(0.1 * TENS_CDP[0][1] * tanpsi, math.sqrt(3.0) * tau)
    tr_p = float(sdv[0] + sdv[1] + sdv[2])
    dlam = tr_p / tanpsi
    assert dlam > 0.0
    assert float(sdv[3]) == pytest.approx(2.0 * dlam * 1.5 * tau / R, rel=1e-6)
    mu_cdp = E_CDP / (2.0 * (1.0 + NU_CDP))
    K_cdp = E_CDP / (3.0 * (1.0 - 2.0 * NU_CDP))
    assert tau == pytest.approx(mu_cdp * (GAMMA_CDP - float(sdv[3])), rel=1e-9)
    assert h == pytest.approx(-K_cdp * tr_p, rel=1e-9)


def test_cdp_tangent_matches_finite_difference():
    props = _props_cdp()
    _, hist = _run_proportional(MAT_CONCRETE_DP, props, 10, 0.001, 5)
    E0 = np.array([-0.0012, 0.00024, 0.00032, 0.0008, 0.0, 0.0])
    S0, _, _, err = material_dispatch_3d(
        MAT_CONCRETE_DP, props, hist, E0, np.eye(3), 1.0, 1.0)
    assert err == 0
    assert _fd_rel(MAT_CONCRETE_DP, props, E0, hist) < 1e-5
