# -*- coding: utf-8 -*-
"""Tests for concrete damaged plasticity (MAT15): Lubliner/Lee-Fenves yield, Abaqus defaults.

The tables passed straight to the kernel (_props) are (plastic strain, nominal stress / damage).
Material.ConcreteDP takes the Abaqus input, (inelastic or cracking strain, ...), and converts it.
The yield surface is written in effective stress, nominal / (1 - d).
"""
import numpy as np
import pytest

from dispsolver.material3d.numba_materials import (
    material_dispatch_3d,
    get_default_sdv_count,
    MAT_CONCRETE_DP,
)

E, NU, BETA, PSI = 30000.0, 0.2, 20.0, 15.0
COMP = ((0.0, 30.0), (0.001, 35.0), (0.003, 30.0))
TENS = ((0.0, 3.0), (0.0002, 1.5), (0.001, 0.2))
DTT = ((0.0, 0.0), (0.0005, 0.5), (0.001, 0.9))
DCT = ((0.0, 0.0), (0.002, 0.3), (0.005, 0.7))


def _props():
    flat = [E, NU, BETA, PSI]
    for tab in (COMP, TENS, DTT, DCT):
        flat.append(float(len(tab)))
        for (a, b) in tab:
            flat.append(float(a))
            flat.append(float(b))
    return np.array(flat, dtype=np.float64)


def _call(props, E_voigt, sdv, F=None, detF=1.0, dt=1.0):
    if F is None:
        F = np.eye(3)
    return material_dispatch_3d(MAT_CONCRETE_DP, props, sdv,
                                E_voigt, F, detF, dt)


def test_sdv_count_and_bad_tables():
    assert get_default_sdv_count(MAT_CONCRETE_DP) == 10
    p = _props()
    p[4] = 7
    _, _, _, err = _call(p, np.zeros(6), np.zeros(10))
    assert err == 1


def _uniaxial(props, e_ax, sdv0=None, tol=1e-9, half=None):
    # Lateral solve for sigma_lat == 0 (true uniaxial stress state); half = lateral bracket, needed
    # when the history holds lateral plastic strain larger than the present axial strain.
    lo, hi = (-abs(e_ax), abs(e_ax)) if half is None else (-half, half)
    base = np.zeros(10) if sdv0 is None else sdv0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        S, _, _, _ = _call(props, np.array([e_ax, mid, mid, 0, 0, 0]), base)
        if S[1] > 0:
            hi = mid
        else:
            lo = mid
        if abs(S[1]) < tol:
            break
    return _call(props, np.array([e_ax, mid, mid, 0, 0, 0]), base)


def _yield_residual(St, sigc, sigt):
    """Abaqus CDP yield function on an effective stress [11, 22, 33, 0, 0, 0] (normal only)."""
    alpha, gamma = 0.16 / 1.32, 3.0             # fb0/fc0 = 1.16, Kc = 2/3
    h = St[:3].mean()
    q = np.sqrt(1.5 * np.sum((St[:3] - h) ** 2))
    beta = sigc / sigt * (1.0 - alpha) - (1.0 + alpha)
    smax = St[:3].max()
    return (q + 3.0 * alpha * h + beta * max(smax, 0.0) - gamma * max(-smax, 0.0)) / (1.0 - alpha) - sigc


def test_compression_hardening_exact():
    # Uniaxial compression: kc is the axial plastic strain and the effective stress is on the yield
    # surface, E (0.0015 - kc) = (30 + 5000 kc) / (1 - 150 kc); the nominal stress is 30 + 5000 kc.
    S, _, sdv, err = _uniaxial(_props(), -0.0015)
    assert err == 0
    kc = min(np.roots([150.0 * E, -(E * (1.0 + 150.0 * 0.0015) + 5000.0), E * 0.0015 - 30.0]).real)
    np.testing.assert_allclose(sdv[6], kc, rtol=1e-6)
    np.testing.assert_allclose(S[0], -(30.0 + 5000.0 * kc), rtol=1e-6)
    assert sdv[7] < 1e-10                       # lateral stress zero to 1e-9 MPa only


def test_tension_softening_exact():
    # Confined tension: all principal stresses positive (r = 1). The end state must satisfy the
    # elastic law, the yield surface, the flow rule and kt = axial plastic strain.
    E_v = np.array([0.00025, 0.0, 0.0, 0.0, 0.0, 0.0])
    S, _, sdv, err = _call(_props(), E_v, np.zeros(10))
    assert err == 0
    D = 1.0 - (1.0 - sdv[8]) * (1.0 - sdv[9])
    St = S / (1.0 - D)
    K, mu = E / (3.0 * (1.0 - 2.0 * NU)), E / (2.0 * (1.0 + NU))
    ee = E_v[:3] - sdv[:3]
    np.testing.assert_allclose(St[:3], K * ee.sum() + 2.0 * mu * (ee - ee.mean()), rtol=1e-9)
    kt = sdv[7]
    assert sdv[6] == 0.0 and kt > 0.0
    np.testing.assert_allclose(kt, sdv[0], rtol=1e-9)
    sigt = np.interp(kt, *np.array(TENS).T) / (1.0 - np.interp(kt, *np.array(DTT).T))
    assert abs(_yield_residual(St, COMP[0][1], sigt)) < 1e-8 * COMP[0][1]
    s = St[:3] - St[:3].mean()
    tp = np.tan(np.deg2rad(PSI))
    R = np.hypot(0.1 * TENS[0][1] * tp, np.sqrt(1.5 * np.sum(s * s)))
    dl = sdv[:3].sum() / tp
    np.testing.assert_allclose(sdv[:3], dl * (1.5 * s / R + tp / 3.0), rtol=1e-9)


def test_tension_softening_shape():
    # Multi-step confined tension: peak then decline, damage monotone. First yield is at an axial
    # strain of 9.2e-5 (yield surface on the elastic state), so the increment is 2.5e-5. The table is
    # the nominal stress (1.25 at kt = 2e-3, 0.5 at 3e-3), so the strain goes to 3e-3.
    tens_mild = ((0.0, 3.0), (0.001, 2.0), (0.003, 0.5))
    flat = [E, NU, BETA, PSI]
    for tab in (COMP, tens_mild, DTT, DCT):
        flat.append(float(len(tab)))
        for (a, b) in tab:
            flat.append(float(a))
            flat.append(float(b))
    props = np.array(flat, dtype=np.float64)
    sdv = np.zeros(10)
    peaks, dts = [], []
    for k in range(1, 121):
        S, _, sdv, err = _call(
            props, np.array([0.000025 * k, 0.0, 0.0, 0.0, 0.0, 0.0]), sdv)
        assert err == 0
        peaks.append(S[0])
        dts.append(sdv[8])
    peaks = np.array(peaks)
    ip = int(np.argmax(peaks))
    assert 0 < ip < len(peaks) - 1
    assert peaks[-1] < 0.5 * peaks[ip]
    assert all(b >= a for a, b in zip(dts, dts[1:]))


def _apex_by_bisection(e, tens, dtt=DTT):
    """Hydrostatic strain e on virgin material, solved without the kernel: q = 0 and all principal
    stresses h > 0 (r = 1), plastic strain kt in each direction, so h = 3 K (e - kt), and the yield
    function reads h (sigc0 / sbar(kt) - (1 - 2 alpha) / (1 - alpha)) = sigc0 with the effective
    cohesion sbar = sigt / (1 - dt)."""
    K = E / (3.0 * (1.0 - 2.0 * NU))
    alpha, sc0 = 0.16 / 1.32, COMP[0][1]
    x, y = np.array(tens).T
    lo, hi = 0.0, e
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        h = 3.0 * K * (e - mid)
        sbar = np.interp(mid, x, y) / (1.0 - np.interp(mid, *np.array(dtt).T))
        if h * (sc0 / sbar - (1.0 - 2.0 * alpha) / (1.0 - alpha)) > sc0:
            lo = mid
        else:
            hi = mid
    return lo, 3.0 * K * (e - lo)


def test_apex_past_steep_softening():
    # A return with the slope frozen at the start of the increment has no apex solution here and
    # used to report an error. Following the table row by row finds it, on the residual strength.
    S, _, sdv, err = _call(_props(), np.array([0.002, 0.002, 0.002, 0.0, 0.0, 0.0]),
                           np.zeros(10))
    assert err == 0
    et, h = _apex_by_bisection(0.002, TENS)
    D = 1.0 - (1.0 - sdv[8]) * (1.0 - sdv[9])
    np.testing.assert_allclose(sdv[7], et, rtol=1e-9)
    np.testing.assert_allclose(S[:3] / (1.0 - D), h, rtol=1e-9)


def test_unload_stiffness_degraded():
    # Build damage with small confined steps (k=1..6 stay in normal return;
    # deeper softening would hit apex snap-back, covered separately),
    # then unload ONE small step: stays elastic, SDVs frozen exactly,
    # tangent = degraded elasticity exactly.
    props = _props()
    sdv = np.zeros(10)
    for k in range(1, 7):
        S1, C1, sdv, err = _call(props, np.array([0.00005 * k, 0.0, 0.0,
                                                  0.0, 0.0, 0.0]), sdv)
        assert err == 0
    assert sdv[8] > 0.0
    D = 1.0 - (1.0 - sdv[8]) * (1.0 - sdv[9])
    # all principal stresses stay tensile here (r = 1), so 1-d = (1-dt)(1-dc)
    S2, C2, sdv2, err2 = _call(props, np.array([0.00025, 0.0, 0.0, 0.0, 0.0, 0.0]),
                               sdv)
    assert err2 == 0
    np.testing.assert_allclose(sdv2[6], sdv[6], atol=0.0)
    np.testing.assert_allclose(sdv2[7], sdv[7], atol=0.0)
    K = E / (3.0 * (1.0 - 2.0 * NU))
    mu = E / (2.0 * (1.0 + NU))
    np.testing.assert_allclose(C2[0, 0], (1.0 - D) * (K + 4.0 * mu / 3.0),
                               rtol=1e-9)


def test_apex_hydrostatic_tension():
    # Hydrostatic tension -> apex (q=0), past the last row of the tension table. Abaqus holds
    # material data constant outside its range, so sigt stays at the last value, 4.0 (effective 8.0).
    # The effective tensile cohesion must stay below sigc (1-alpha)/(1-2 alpha) = 35, or the surface
    # is open in hydrostatic tension; DTT (dt = 0.9, effective 40) would do that.
    tens_h = ((0.0, 3.0), (0.001, 4.0))
    dtt_h = ((0.0, 0.0), (0.001, 0.5))
    flat = [E, NU, BETA, PSI]
    for tab in (COMP, tens_h, dtt_h, DCT):
        flat.append(float(len(tab)))
        for (a, b) in tab:
            flat.append(float(a))
            flat.append(float(b))
    props = np.array(flat, dtype=np.float64)
    e = 0.002
    S, _, sdv, err = _call(props, np.array([e, e, e, 0.0, 0.0, 0.0]),
                           np.zeros(10))
    assert err == 0
    np.testing.assert_allclose(S[0], S[1], rtol=1e-9)
    np.testing.assert_allclose(S[1], S[2], rtol=1e-9)
    D = 1.0 - (1.0 - sdv[8]) * (1.0 - sdv[9])
    St = S / max(1.0 - D, 1e-300)
    assert sdv[7] > 0.001
    kt, h = _apex_by_bisection(e, tens_h, dtt_h)
    np.testing.assert_allclose(St[0], h, rtol=1e-9)
    np.testing.assert_allclose(sdv[7], kt, rtol=1e-9)


def test_damage_bounded_monotone():
    props = _props()
    sdv = np.zeros(10)
    dts, dcs = [], []
    for k in range(1, 11):
        _, _, sdv, err = _call(props, np.array([-0.001 * k, 0.0002 * k, 0.0002 * k,
                                                0, 0, 0]), sdv)
        assert err == 0
        dts.append(sdv[8])
        dcs.append(sdv[9])
    assert all(0.0 <= v <= 1.0 for v in dts + dcs)
    assert dcs[-1] >= dcs[0]


def test_uniaxial_cycle_recovers_compressive_stiffness():
    # Abaqus defaults w_t = 0, w_c = 1 (Materials Guide, uniaxial load cycle): 1-d = (1-dc)(1-r dt)
    # with r = H(sig11). Tension past cracking, compression past yield, tension again.
    props = _props()
    sdv = np.zeros(10)

    def state(e):
        S, _, new, err = _uniaxial(props, e, sdv, half=0.01)
        assert err == 0
        return S[0], new

    def slope(e1, e2):
        (s1, n1), (s2, n2) = state(e1), state(e2)
        np.testing.assert_allclose([n1[6:10], n2[6:10]], [sdv[6:10], sdv[6:10]], atol=0.0)   # elastic
        return (s2 - s1) / (e2 - e1)

    sdv = state(4e-4)[1]                                       # crack in tension
    ep, kt, dt = sdv[0], sdv[7], np.interp(sdv[7], *np.array(DTT).T)
    assert dt > 0.3 and sdv[6] < 1e-10
    np.testing.assert_allclose(slope(ep + 2e-5, ep + 6e-5), (1.0 - dt) * E, rtol=1e-6)     # unload
    np.testing.assert_allclose(slope(ep - 6e-4, ep - 3e-4), E, rtol=1e-6)                  # crack closed
    assert abs(state(ep + 1e-9)[0]) < 1e-3 and abs(state(ep - 1e-9)[0]) < 1e-3             # continuous

    sdv = state(ep - 0.002)[1]                                 # crush in compression
    ep, dc = sdv[0], np.interp(sdv[6], *np.array(DCT).T)
    assert dc > 0.1
    np.testing.assert_allclose(sdv[7], kt, rtol=1e-9)          # compression leaves kt
    np.testing.assert_allclose(slope(ep - 5e-4, ep - 1e-4), (1.0 - dc) * E, rtol=1e-6)
    np.testing.assert_allclose(slope(ep + 1e-5, ep + 4e-5), (1.0 - dt) * (1.0 - dc) * E, rtol=1e-6)


def test_shear_takes_half_of_the_tension_damage():
    # pure shear: principal effective stresses +t, -t, 0, so r = 1/2 and 1-d = 1 - dt/2
    sdv = np.zeros(10)
    sdv[7], sdv[8] = 5e-4, 0.5
    gamma = 5e-5
    S, _, new, err = _call(_props(), np.array([0.0, 0.0, 0.0, gamma, 0.0, 0.0]), sdv)
    assert err == 0
    np.testing.assert_allclose(new, sdv, atol=0.0)                                         # elastic
    np.testing.assert_allclose(S[3], (1.0 - 0.5 * 0.5) * E / (2.0 * (1.0 + NU)) * gamma, rtol=1e-12)


@pytest.mark.parametrize("E_voigt", [
    (1e-5, -2e-5, 0.0, 3e-5, 0.0, 0.0),                        # elastic, mixed principal stresses
    (2e-4, -3e-4, 0.0, 6e-4, 0.0, 0.0)])                       # plastic, mixed principal stresses
def test_tangent_includes_the_recovery_weight(E_voigt):
    sdv = np.zeros(10)
    sdv[7], sdv[8] = 5e-4, 0.5
    assert _fd_check(_props(), np.array(E_voigt), sdv) < 1e-5


def test_solver_converges_through_crack_closure():
    from dispsolver.mesh3d import Mesh3D
    from dispsolver.model.material import Material
    from dispsolver.solver3d.dynamic3d import DynamicSolver3D
    mesh = Mesh3D()
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
              (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]
    for nid, (x, y, z) in enumerate(coords, start=1):
        mesh.add_node(nid, x, y, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=0)
    mat = Material(name="CBar")
    mat.Elastic(E=E, nu=NU)
    mat.ConcreteDP(compression=COMP, tension=TENS, dt_table=DTT, dc_table=DCT)
    solver = DynamicSolver3D(mesh, materials={0: mat}, time_integrator="quasistatic")
    for nid in [1, 4, 5, 8]:
        solver.fix_dof(nid, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    solver.fix_dof(1, 2, 0.0)
    solver.fix_dof(4, 2, 0.0)
    nid_map = mesh.node_id_to_index()
    path = np.concatenate([np.arange(1, 9) * 5e-5, np.arange(7, -13, -1) * 5e-5,
                           np.arange(-11, 9) * 5e-5])            # crack, close, reopen
    forces = []
    for u in path:
        for nid in [2, 3, 6, 7]:
            solver.fix_dof(nid, 0, float(u))
        conv, _ = solver.solve_step(dt=1.0)
        assert conv
        rf = solver.compute_reaction_forces()
        forces.append(sum(rf[3 * nid_map[n] + 0] for n in [2, 3, 6, 7]))
    # at u = -6e-4 nothing has yielded in compression (|E (u - kt)| < 30): the crack is closed and
    # the stiffness is E again, stress E (u - kt)
    i_min = int(np.argmin(path[:28]))
    kt = solver.elem_sdvs[0, 0, 7]
    assert kt > 2e-4 and path[i_min] == pytest.approx(-6e-4)
    np.testing.assert_allclose(forces[i_min], E * (path[i_min] - kt), rtol=1e-2)


def _fd_check(props, E_voigt, sdv, h=1e-8):
    S0, C0, _, err = _call(props, E_voigt, sdv)
    assert err == 0
    rng = np.random.default_rng(11)
    errs = []
    for _ in range(3):
        d = rng.standard_normal(6) * h
        Sp, _, _, _ = _call(props, E_voigt + d, sdv)
        Sm, _, _, _ = _call(props, E_voigt - d, sdv)
        ds = Sp - Sm
        errs.append(float(np.linalg.norm(ds - C0 @ (2 * d)) / max(np.linalg.norm(ds), 1e-30)))
    return max(errs)


def test_tangent_fd_mid_segment():
    props = _props()
    _, _, hist, _ = _call(props, np.array([-0.0012, 0.00024, 0.00024, 0, 0, 0]),
                          np.zeros(10))
    assert _fd_check(props, np.array([-0.0016, 0.00032, 0.00032, 0, 0, 0]),
                     hist) < 1e-5


def test_api_and_packing():
    from dispsolver.model.material import Material
    mat = Material(name="C")
    mat.Elastic(E=E, nu=NU)
    mat.ConcreteDP(beta=20.0, psi=15.0, compression=COMP, tension=TENS,
                   dt_table=DTT, dc_table=DCT)
    props = mat.to_numba_props()
    assert props["cdp_tables"]["compression"][0] == (0.0, 30.0)

    from dispsolver.mesh3d import Mesh3D
    from dispsolver.solver3d.dynamic3d import DynamicSolver3D
    from dispsolver.material3d.numba_materials import MAT_CONCRETE_DP as M15
    mesh = Mesh3D()
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
              (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]
    for nid, (x, y, z) in enumerate(coords, start=1):
        mesh.add_node(nid, x, y, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=0)
    solver = DynamicSolver3D(mesh, materials={0: mat}, time_integrator="quasistatic")
    assert int(solver.elem_mat_types[0]) == int(M15)
    # compression points: the union of the strains of COMP and DCT, 0, .001, .002, .003, .005
    np.testing.assert_allclose(solver.elem_props[0, 4], 5.0)


@pytest.mark.parametrize("sign, hard, dam, i_kappa, i_d", [(1.0, TENS, DTT, 7, 8), (-1.0, COMP, DCT, 6, 9)])
def test_uniaxial_stress_equals_the_table_value(sign, hard, dam, i_kappa, i_d):
    # Abaqus input: nominal stress and damage against cracking (inelastic) strain eps_in = e - sig/E.
    # So at the total strain e = eps_in + sig/E the uniaxial stress is sig and the damage d, and the
    # plastic strain is eps_in - d/(1-d) sig/E. Checked at every strain given in either table.
    from dispsolver.model.material import Material
    from dispsolver.material.resolve import resolve_material
    mat = Material(name="C")
    mat.Elastic(E=E, nu=NU)
    mat.ConcreteDP(beta=20.0, psi=15.0, compression=COMP, tension=TENS, dt_table=DTT, dc_table=DCT)
    _, props = resolve_material(mat, 3, "concrete")
    for eps_in in np.union1d(np.array(hard).T[0], np.array(dam).T[0]):
        sig = np.interp(eps_in, *np.array(hard).T)
        d = np.interp(eps_in, *np.array(dam).T)
        S, _, sdv, err = _uniaxial(props, sign * (eps_in + sig / E))
        assert err == 0
        np.testing.assert_allclose(S[0], sign * sig, rtol=1e-6)
        np.testing.assert_allclose(sdv[i_d], d, atol=1e-6)
        np.testing.assert_allclose(sdv[i_kappa], eps_in - d / (1.0 - d) * sig / E, atol=1e-9)


@pytest.mark.parametrize("tens, dtt, message", [
    # 1e-4 - (0.9/0.1) 2.9/30000 < 0
    (((0.0, 3.0), (0.0001, 2.9)), ((0.0, 0.0), (0.0001, 0.9)), "negative or decreasing"),
    # plastic strain 9e-4 at eck = 0.001, 2e-4 at eck = 0.0011
    (((0.0, 3.0), (0.001, 3.0), (0.0011, 3.0)), ((0.0, 0.0), (0.001, 0.5), (0.0011, 0.9)),
     "negative or decreasing"),
    (((0.001, 3.0), (0.0, 1.0)), ((0.0, 0.0),), "increasing order"),
    (TENS, ((0.0, 0.0), (0.001, 1.0)), "< 1")])
def test_invalid_table_input_is_refused(tens, dtt, message):
    from dispsolver.model.material import Material
    from dispsolver.material.resolve import resolve_material
    mat = Material(name="C")
    mat.Elastic(E=E, nu=NU)
    mat.ConcreteDP(compression=COMP, tension=tens, dt_table=dtt, dc_table=((0.0, 0.0),))
    with pytest.raises(ValueError, match=message):
        resolve_material(mat, 3, "concrete")


def test_stress_continuous_in_the_strain():
    # Uniaxial tension state past the elastic limit. With the yield strength mixed by the weight r
    # the same strain had several solutions and a lateral change of 1e-7 moved the stress by 3.8 MPa.
    # E (2e-4 - kt) = (3 - 7500 kt) / (1 - 1000 kt): table slopes of TENS and DTT
    kt = min(np.roots([1000.0 * E, -(E * (1.0 + 1000.0 * 2e-4) - 7500.0), E * 2e-4 - 3.0]).real)
    seff = E * (2e-4 - kt)                               # effective stress
    tp = np.tan(np.deg2rad(PSI))
    R = np.hypot(0.1 * TENS[0][1] * tp, seff)
    dl = kt / (seff / R + tp / 3.0)
    lat = -NU * seff / E + dl * (-seff / (2.0 * R) + tp / 3.0)
    nominal = 3.0 - 7500.0 * kt                          # the table value
    for d in (0.0, 1e-7, -1e-7):
        S, _, _, err = _call(_props(), np.array([2e-4, lat + d, lat, 0.0, 0.0, 0.0]), np.zeros(10))
        assert err == 0
        assert abs(S[0] - nominal) < 0.02 and abs(S[1]) < 0.02


def _uniaxial_tension_1d(u):
    """Nominal stress of the bar at axial strain u from the Abaqus definitions: kt = eck - d/(1-d) sig/E
    at the given cracking strains, sig and d linear in kt between them, E (u - kt) = sig / (1 - d)."""
    eck = np.union1d(np.array(TENS).T[0], np.array(DTT).T[0])
    sig = np.interp(eck, *np.array(TENS).T)
    d = np.interp(eck, *np.array(DTT).T)
    pl = eck - d / (1.0 - d) * sig / E
    if E * u <= TENS[0][1]:
        return E * u
    lo, hi = 0.0, u
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if E * (u - mid) > np.interp(mid, pl, sig) / (1.0 - np.interp(mid, pl, d)):
            lo = mid
        else:
            hi = mid
    return np.interp(lo, pl, sig)


def test_solver_tension_softening_converges():
    from dispsolver.mesh3d import Mesh3D
    from dispsolver.model.material import Material
    from dispsolver.solver3d.dynamic3d import DynamicSolver3D
    mesh = Mesh3D()
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
              (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]
    for nid, (x, y, z) in enumerate(coords, start=1):
        mesh.add_node(nid, x, y, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=0)
    mat = Material(name="CBar")
    mat.Elastic(E=E, nu=NU)
    mat.ConcreteDP(beta=20.0, psi=15.0, compression=COMP, tension=TENS,
                   dt_table=DTT, dc_table=DCT)
    solver = DynamicSolver3D(mesh, materials={0: mat}, time_integrator="quasistatic")
    for nid in [1, 4, 5, 8]:
        solver.fix_dof(nid, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    solver.fix_dof(1, 2, 0.0)
    solver.fix_dof(4, 2, 0.0)            # rotation about x was free
    nid_map = mesh.node_id_to_index()
    forces = []
    du = 5e-5                            # elastic limit strain of the bar: 1e-4
    for k in range(1, 13):
        for nid in [2, 3, 6, 7]:
            solver.fix_dof(nid, 0, du * k)
        conv, _ = solver.solve_step(dt=1.0)
        assert conv
        rf = solver.compute_reaction_forces()
        forces.append(sum(rf[3 * nid_map[n] + 0] for n in [2, 3, 6, 7]))
    forces = np.array(forces)
    np.testing.assert_allclose(forces, [_uniaxial_tension_1d(du * k) for k in range(1, 13)], rtol=1e-2)
    # table points: strain sig/E + eck -> 1e-4 gives 3.0 (step 2), 2.5e-4 gives 1.5 (step 5)
    np.testing.assert_allclose(forces[[1, 4]], [3.0, 1.5], rtol=1e-2)
    peak = int(np.argmax(forces))
    assert peak == 1
    assert forces[-1] < 0.5 * forces[peak]
