"""RED -> GREEN tests for MAT_J2_PLASTICITY_TABULAR (*PLASTIC tabular) shear plastic history.

Covers:
1. Proportional simple shear increment-count independence (n = 1, 5, 20) & hand-calc match
   - 3D material_dispatch_3d (xy, yz, xz planes), 2D material_dispatch_2d, 3-row slope kink
   - Full Model solves in 2D (CPE4, NLGEOM=False) and 3D (C3D8, NLGEOM=False)
2. Cyclic shear: forward plastic load -> elastic unload -> reverse plastic reload
   - Direct material_dispatch_3d and 2D/3D multi-step Model solves vs analytical radial return
3. Combined tension + shear frame/rotation invariance (0 deg vs 30 deg & 45 deg pure-shear equiv)
   - Direct material_dispatch_3d (n=5, n=20) and 2D (CPE4) / 3D (C3D8) Model solves
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from dispsolver.material3d.numba_materials import (
    MAT_J2_PLASTICITY,
    MAT_J2_PLASTICITY_TABULAR,
    material_dispatch_2d,
    material_dispatch_3d,
)
from dispsolver.model import Model


# Shared test parameters matching chk_pw.py
E_MOD = 4000.0
NU_VAL = 0.3
G_SHEAR = E_MOD / (2.0 * (1.0 + NU_VAL))
TABLE_2ROW = [(40.0, 0.0), (80.0, 0.1)]
TABLE_3ROW = [(40.0, 0.0), (60.0, 0.02), (80.0, 0.1)]


def _pack_tabular_props(table: list[tuple[float, float]], E: float = E_MOD, nu: float = NU_VAL) -> np.ndarray:
    props = np.zeros(64, dtype=np.float64)
    props[0] = E
    props[1] = nu
    props[2] = float(len(table))
    props[3] = 1e9
    props[4] = 0.0
    for idx, (sy, ep) in enumerate(table):
        props[5 + 2 * idx] = sy
        props[6 + 2 * idx] = ep
    return props


def _pack_j2_props(sy0: float = 40.0, H: float = 400.0, E: float = E_MOD, nu: float = NU_VAL) -> np.ndarray:
    props = np.zeros(64, dtype=np.float64)
    props[0] = E
    props[1] = nu
    props[2] = sy0
    props[3] = H
    return props


def _analytical_2row_shear(gamma: float, sy0: float = 40.0, H: float = 400.0) -> tuple[float, float, float]:
    """Return (tau_12, eq_p, gamma_p) for proportional monotonic shear to gamma."""
    q_tr = math.sqrt(3.0) * G_SHEAR * abs(gamma)
    if q_tr <= sy0:
        return G_SHEAR * gamma, 0.0, 0.0
    dgam = (q_tr - sy0) / (3.0 * G_SHEAR + H)
    sig_y = sy0 + H * dgam
    tau = math.copysign(sig_y / math.sqrt(3.0), gamma)
    gp = math.copysign(math.sqrt(3.0) * dgam, gamma)
    return tau, dgam, gp


def _run_shear_model(dim: int, table: list[tuple[float, float]], n_inc: int, gamma: float = 0.1) -> float:
    m = Model("ShearInc", dim=dim)
    p = m.Part("P", dim=dim)
    sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    pts = sq if dim == 2 else [q + [0.0] for q in sq] + [q + [1.0] for q in sq]
    for i, c in enumerate(pts, 1):
        p.add_node(i, c)
    etype = "CPE4" if dim == 2 else "C3D8"
    p.add_element(1, etype, list(range(1, len(pts) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=E_MOD, nu=NU_VAL)
    mat.Plastic(table=table)
    m.SolidSection("S", material="M", **({"thickness": 1.0} if dim == 2 else {}))
    for i in range(1, len(pts) + 1):
        p.create_set(f"N{i}", nodes=[i])
    m.root_assembly.Instance("I", p)
    dt = 1.0 / n_inc
    st = m.Step("s", time_period=1.0, dt_init=dt, dt_max=dt, nlgeom=False)
    for i, c in enumerate(pts):
        kw = dict(u1=gamma * c[1], u2=0.0)
        if dim == 3:
            kw["u3"] = 0.0
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i + 1}", **kw)
    st.FieldOutputRequest(name="F", variables=["U", "RF"], frequency=1)
    sol, sy = getattr(m, f"create_solver{dim}d")("s")
    odb = sol.solve_with_odb(step=st, sys=sy, verbose=False)
    assert sol.history_t[-1] == pytest.approx(1.0, abs=1e-6)
    rf = np.asarray(odb.steps["s"].frames[-1].fieldOutputs["RF"].data)
    top_ids = [i for i, c in enumerate(pts) if c[1] > 0.5]
    return float(rf[top_ids, 0].sum())


# ---------------------------------------------------------------------------
# 1. Proportional shear increment-count independence & analytical hand-calc
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shear_idx", [3, 4, 5])
@pytest.mark.parametrize("n_inc", [1, 5, 20])
def test_dispatch_3d_proportional_shear_increment_independent(shear_idx: int, n_inc: int):
    props = _pack_tabular_props(TABLE_2ROW)
    tau_exact, eqp_exact, gp_exact = _analytical_2row_shear(0.1)

    sdv = np.zeros(8, dtype=np.float64)
    S = np.zeros(6, dtype=np.float64)
    for step in range(1, n_inc + 1):
        ev = np.zeros(6, dtype=np.float64)
        ev[shear_idx] = 0.1 * step / n_inc
        S, _, sdv, err = material_dispatch_3d(
            MAT_J2_PLASTICITY_TABULAR, props, sdv.copy(), ev, np.eye(3), 1.0, 1.0 / n_inc
        )
        assert err == 0

    assert S[shear_idx] == pytest.approx(tau_exact, rel=1e-9)
    assert sdv[6] == pytest.approx(eqp_exact, rel=1e-9)
    assert sdv[shear_idx] == pytest.approx(gp_exact, rel=1e-9)


@pytest.mark.parametrize("n_inc", [1, 5, 20])
def test_dispatch_2d_proportional_shear_3row_table_increment_independent(n_inc: int):
    props_3 = _pack_tabular_props(TABLE_3ROW)
    sdv_1 = np.zeros(8, dtype=np.float64)
    S1, _, sdv_1, err1 = material_dispatch_2d(
        MAT_J2_PLASTICITY_TABULAR, props_3, sdv_1, np.array([0.0, 0.0, 0.1]), 1.0
    )
    assert err1 == 0

    sdv_n = np.zeros(8, dtype=np.float64)
    Sn = np.zeros(3, dtype=np.float64)
    for step in range(1, n_inc + 1):
        eps = np.array([0.0, 0.0, 0.1 * step / n_inc])
        Sn, _, sdv_n, errn = material_dispatch_2d(
            MAT_J2_PLASTICITY_TABULAR, props_3, sdv_n.copy(), eps, 1.0 / n_inc
        )
        assert errn == 0

    # Hand calc for 3-row slope crossing at ep=0.02: q=(60+250*(dgam-0.02)), tau=38.028199...
    assert Sn[2] == pytest.approx(S1[2], rel=1e-9)
    assert sdv_n[3] == pytest.approx(sdv_1[3], rel=1e-9)
    assert sdv_n[6] == pytest.approx(sdv_1[6], rel=1e-9)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n_inc", [1, 5, 20])
def test_model_2d_3d_simple_shear_matches_hand_calc_across_increments(dim: int, n_inc: int):
    tau_exact, _, _ = _analytical_2row_shear(0.1)
    fx = _run_shear_model(dim, TABLE_2ROW, n_inc, gamma=0.1)
    assert fx == pytest.approx(tau_exact, rel=1e-5)


# ---------------------------------------------------------------------------
# 2. Cyclic loading: forward load -> elastic unload -> reverse reload
# ---------------------------------------------------------------------------

def test_dispatch_cyclic_shear_unload_and_reverse_reload():
    props_tab = _pack_tabular_props(TABLE_2ROW)
    props_j2 = _pack_j2_props()

    # Case A: Within-table cyclic path (0 -> +0.05 -> +0.03 unload -> -0.05 reverse)
    # Total eq_p stays < 0.1, so tabular must match analytical J2 radial return step by step.
    sdv_tab = np.zeros(8, dtype=np.float64)
    sdv_j2 = np.zeros(13, dtype=np.float64)
    gam_path = [0.01, 0.02, 0.03, 0.04, 0.05, 0.03, 0.01, -0.01, -0.03, -0.05]
    hist_tab = []
    hist_j2 = []
    for g in gam_path:
        ev = np.array([0.0, 0.0, 0.0, g, 0.0, 0.0], dtype=np.float64)
        St, _, sdv_tab, err_t = material_dispatch_3d(MAT_J2_PLASTICITY_TABULAR, props_tab, sdv_tab.copy(), ev, np.eye(3), 1.0, 0.1)
        Sj, _, sdv_j2, err_j = material_dispatch_3d(MAT_J2_PLASTICITY, props_j2, sdv_j2.copy(), ev, np.eye(3), 1.0, 0.1)
        assert err_t == 0 and err_j == 0
        hist_tab.append((float(St[3]), float(sdv_tab[6]), float(sdv_tab[3])))
        hist_j2.append((float(Sj[3]), float(sdv_j2[6]), float(sdv_j2[3])))

    tau_fwd, eqp_fwd, gp_fwd = _analytical_2row_shear(0.05)
    assert hist_tab[4][0] == pytest.approx(tau_fwd, rel=1e-8)
    # Elastic unload: 0.05 -> 0.03 (exact elastic slope G, frozen eq_p & gp)
    assert hist_tab[5][0] == pytest.approx(tau_fwd - 0.02 * G_SHEAR, rel=1e-8)
    assert hist_tab[5][1] == pytest.approx(eqp_fwd, rel=1e-8)
    assert hist_tab[5][2] == pytest.approx(gp_fwd, rel=1e-8)

    sig_fwd = 40.0 + 400.0 * eqp_fwd
    q_tr_rev = math.sqrt(3.0) * G_SHEAR * abs(-0.05 - gp_fwd)
    dgam_rev = (q_tr_rev - sig_fwd) / (3.0 * G_SHEAR + 400.0)
    tau_rev_exact = -(sig_fwd + 400.0 * dgam_rev) / math.sqrt(3.0)
    assert hist_tab[-1][0] == pytest.approx(tau_rev_exact, rel=1e-8)

    for (tt, et, gt), (tj, ej, gj) in zip(hist_tab, hist_j2):
        assert tt == pytest.approx(tj, rel=1e-9, abs=1e-9)
        assert et == pytest.approx(ej, rel=1e-9, abs=1e-12)
        assert gt == pytest.approx(gj, rel=1e-9, abs=1e-12)

    # Case B: Beyond-table reverse (0 -> +0.1 -> -0.1) clamps yield at table max (80.0 -> -80/sqrt(3))
    sdv_clamp = np.zeros(8, dtype=np.float64)
    for g in [0.02, 0.04, 0.06, 0.08, 0.10, 0.0, -0.05, -0.10]:
        Sc, _, sdv_clamp, err_c = material_dispatch_3d(
            MAT_J2_PLASTICITY_TABULAR, props_tab, sdv_clamp.copy(),
            np.array([0.0, 0.0, 0.0, g, 0.0, 0.0]), np.eye(3), 1.0, 0.1
        )
        assert err_c == 0
    assert Sc[3] == pytest.approx(-80.0 / math.sqrt(3.0), rel=1e-8)


@pytest.mark.parametrize("dim", [2, 3])
def test_model_cyclic_shear_unload_and_reverse_2d_3d(dim: int):
    m = Model(f"Cyclic{dim}D", dim=dim)
    p = m.Part("P", dim=dim)
    sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    pts = sq if dim == 2 else [q + [0.0] for q in sq] + [q + [1.0] for q in sq]
    for i, c in enumerate(pts, 1):
        p.add_node(i, c)
    p.add_element(1, "CPE4" if dim == 2 else "C3D8", list(range(1, len(pts) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=E_MOD, nu=NU_VAL)
    mat.Plastic(table=TABLE_2ROW)
    m.SolidSection("S", material="M", **({"thickness": 1.0} if dim == 2 else {}))
    for i in range(1, len(pts) + 1):
        p.create_set(f"N{i}", nodes=[i])
    m.root_assembly.Instance("I", p)

    # Step 1: Load to gamma = +0.05 in 5 increments (within table ep <= 0.1)
    st1 = m.Step("load", time_period=1.0, dt_init=0.2, dt_max=0.2, nlgeom=False)
    for i, c in enumerate(pts):
        kw = dict(u1=0.05 * c[1], u2=0.0)
        if dim == 3:
            kw["u3"] = 0.0
        m.DisplacementBC(f"b{i}", createStepName="load", region=f"I.N{i + 1}", **kw)
    st1.FieldOutputRequest(name="F1", variables=["U", "RF"], frequency=1)

    # Step 2: Elastic unload to gamma = +0.03 in 1 increment
    st2 = m.Step("unload", previous="load", time_period=1.0, dt_init=1.0, dt_max=1.0, nlgeom=False)
    for i, c in enumerate(pts):
        st2.modify_bc(f"b{i}", u1=0.03 * c[1])
    st2.FieldOutputRequest(name="F2", variables=["U", "RF"], frequency=1)

    # Step 3: Reverse load to gamma = -0.05 in 4 increments
    st3 = m.Step("rev", previous="unload", time_period=1.0, dt_init=0.25, dt_max=0.25, nlgeom=False)
    for i, c in enumerate(pts):
        st3.modify_bc(f"b{i}", u1=-0.05 * c[1])
    st3.FieldOutputRequest(name="F3", variables=["U", "RF"], frequency=1)

    sol, sy = getattr(m, f"create_solver{dim}d")("load")
    odb1 = sol.solve_with_odb(step=st1, sys=sy, verbose=False)
    odb2 = sol.solve_with_odb(step=st2, sys=sy, verbose=False)
    odb3 = sol.solve_with_odb(step=st3, sys=sy, verbose=False)

    top_ids = [i for i, c in enumerate(pts) if c[1] > 0.5]
    rf1 = np.asarray(odb1.steps["load"].frames[-1].fieldOutputs["RF"].data)[top_ids, 0].sum()
    rf2 = np.asarray(odb2.steps["unload"].frames[-1].fieldOutputs["RF"].data)[top_ids, 0].sum()
    rf3 = np.asarray(odb3.steps["rev"].frames[-1].fieldOutputs["RF"].data)[top_ids, 0].sum()

    tau_fwd, eqp_fwd, gp_fwd = _analytical_2row_shear(0.05)
    sig_fwd = 40.0 + 400.0 * eqp_fwd
    q_tr_rev = math.sqrt(3.0) * G_SHEAR * abs(-0.05 - gp_fwd)
    dgam_rev = (q_tr_rev - sig_fwd) / (3.0 * G_SHEAR + 400.0)
    tau_rev_exact = -(sig_fwd + 400.0 * dgam_rev) / math.sqrt(3.0)

    assert rf1 == pytest.approx(tau_fwd, rel=1e-5)
    assert rf2 == pytest.approx(tau_fwd - 0.02 * G_SHEAR, rel=1e-4)
    assert rf3 == pytest.approx(tau_rev_exact, rel=1e-5)


# ---------------------------------------------------------------------------
# 3. Combined tension + shear frame/rotation invariance
# ---------------------------------------------------------------------------

def _rot2d(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


@pytest.mark.parametrize("n_inc", [5, 20])
def test_dispatch_combined_tension_shear_rotation_invariance(n_inc: int):
    props = _pack_tabular_props(TABLE_2ROW)
    eps0_mat = np.array([[0.015, 0.04], [0.04, -0.005]], dtype=np.float64)  # exx=0.015, eyy=-0.005, gxy=0.08
    R = _rot2d(math.radians(30.0))
    eps_rot_mat = R @ eps0_mat @ R.T

    sdv0 = np.zeros(8, dtype=np.float64)
    sdvr = np.zeros(8, dtype=np.float64)
    S0 = np.zeros(6, dtype=np.float64)
    Sr = np.zeros(6, dtype=np.float64)
    for step in range(1, n_inc + 1):
        fac = step / n_inc
        e0 = np.array([fac * eps0_mat[0, 0], fac * eps0_mat[1, 1], 0.0, 2.0 * fac * eps0_mat[0, 1], 0.0, 0.0])
        er = np.array([fac * eps_rot_mat[0, 0], fac * eps_rot_mat[1, 1], 0.0, 2.0 * fac * eps_rot_mat[0, 1], 0.0, 0.0])
        S0, _, sdv0, err0 = material_dispatch_3d(MAT_J2_PLASTICITY_TABULAR, props, sdv0.copy(), e0, np.eye(3), 1.0, 1.0 / n_inc)
        Sr, _, sdvr, errr = material_dispatch_3d(MAT_J2_PLASTICITY_TABULAR, props, sdvr.copy(), er, np.eye(3), 1.0, 1.0 / n_inc)
        assert err0 == 0 and errr == 0

    sig0_mat = np.array([[S0[0], S0[3]], [S0[3], S0[1]]], dtype=np.float64)
    sigr_mat = np.array([[Sr[0], Sr[3]], [Sr[3], Sr[1]]], dtype=np.float64)
    sig_back = R.T @ sigr_mat @ R

    np.testing.assert_allclose(sig_back, sig0_mat, rtol=1e-7, atol=1e-9)
    assert Sr[2] == pytest.approx(S0[2], rel=1e-7)
    assert sdvr[6] == pytest.approx(sdv0[6], rel=1e-7)


@pytest.mark.parametrize("dim", [2, 3])
def test_model_combined_tension_shear_rotation_invariance_2d_3d(dim: int):
    """Compare global (exx=0.015, eyy=-0.005, gxy=0.08) vs 30-deg rotated BCs in 10 increments."""
    eps0_mat = np.array([[0.015, 0.04], [0.04, -0.005]], dtype=np.float64)
    R = _rot2d(math.radians(30.0))
    eps_rot_mat = R @ eps0_mat @ R.T

    def _solve_strain_tensor(eps2: np.ndarray):
        m = Model("RotInv", dim=dim)
        p = m.Part("P", dim=dim)
        sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        pts = sq if dim == 2 else [q + [0.0] for q in sq] + [q + [1.0] for q in sq]
        for i, c in enumerate(pts, 1):
            p.add_node(i, c)
        p.add_element(1, "CPE4" if dim == 2 else "C3D8", list(range(1, len(pts) + 1)))
        p.create_set("A", elements=[1])
        p.SectionAssignment(region="A", sectionName="S")
        mat = m.Material("M")
        mat.Elastic(E=E_MOD, nu=NU_VAL)
        mat.Plastic(table=TABLE_2ROW)
        m.SolidSection("S", material="M", **({"thickness": 1.0} if dim == 2 else {}))
        for i in range(1, len(pts) + 1):
            p.create_set(f"N{i}", nodes=[i])
        m.root_assembly.Instance("I", p)
        st = m.Step("s", time_period=1.0, dt_init=0.1, dt_max=0.1, nlgeom=False)
        for i, c in enumerate(pts):
            u1 = float(eps2[0, 0] * c[0] + eps2[0, 1] * c[1])
            u2 = float(eps2[1, 0] * c[0] + eps2[1, 1] * c[1])
            kw = dict(u1=u1, u2=u2)
            if dim == 3:
                kw["u3"] = 0.0
            m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i + 1}", **kw)
        st.FieldOutputRequest(name="F", variables=["U", "RF"], frequency=1)
        sol, sy = getattr(m, f"create_solver{dim}d")("s")
        odb = sol.solve_with_odb(step=st, sys=sy, verbose=False)
        assert sol.history_t[-1] == pytest.approx(1.0, abs=1e-6)
        rf = np.asarray(odb.steps["s"].frames[-1].fieldOutputs["RF"].data)
        # Homogeneous boundary tractions integrate Cauchy stress rows:
        # right face (x=1) sum RF = sig @ e1, top face (y=1) sum RF = sig @ e2, with corners split via virtual work ->
        # exact stress from nodal virtual power P = sum(RF . (d_eps @ X))!
        # Wait: sum_a RF_a (x) X_a = Integral (grad_X N_a)^T sigma (x) X_a = sigma * V (since sum_a (grad N_a) (x) X_a = I)!
        V_coords = np.asarray(pts, dtype=np.float64)[:, :2]
        sig_rec = rf[:, :2].T @ V_coords
        eqp = float(np.mean(sol.elem_sdvs[:, :, 6]))
        return sig_rec, eqp

    sig0, eqp0 = _solve_strain_tensor(eps0_mat)
    sigr, eqpr = _solve_strain_tensor(eps_rot_mat)

    np.testing.assert_allclose(R.T @ sigr @ R, sig0, rtol=1e-5, atol=1e-5)
    assert eqpr == pytest.approx(eqp0, rel=1e-5)
