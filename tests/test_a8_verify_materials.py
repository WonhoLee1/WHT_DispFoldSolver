"""Port of .omc/handoffs/a2_a7_repro/verify_materials.py gates to pytest.

Independent tensor-form references (3x3 matrices, scalar root finding, no
Voigt factors) for the nonlinear/DP backbones on a non-proportional path,
rotation of the path, increment independence (shear 1 vs 50) and the
tangent against central differences. Damage zones (ductile damaging,
concrete DP) have no reference implementation, so they carry independent
criterion tests instead:

- ductile: omega == eq_p / eD (const initiation), u_bar == Lch * max(0,
  eq_p - eD) (exact initiation crossing), D == u_bar / u_f (linear) and
  D == 1 - exp(-3 u_bar / u_f) (exponential), stress == (1-D) * effective.
- concrete: tension weight == positive-part / absolute-part of the trial
  principal stresses (checked against numpy eigvalsh on rotated states),
  ec/et split == (1-rw)/rw fractions of d_lam, dt/dc match their tables at
  the new inelastic strains, stress == (1-D) * effective.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

import dispsolver.material3d.numba_materials as M

E, NU = 4000.0, 0.3
G = E / 2.0 / (1.0 + NU)
K = E / 3.0 / (1.0 - 2.0 * NU)
I3 = np.eye(3)
IJ = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]


def _v(e):
    return np.array([e[i, j] * (1 if k < 3 else 2) for k, (i, j) in enumerate(IJ)])


def _t(s):
    a = np.zeros((3, 3))
    for k, (i, j) in enumerate(IJ):
        a[i, j] = a[j, i] = s[k]
    return a


def _props(*p):
    q = np.zeros(64)
    q[:len(p)] = p
    return q


def _j2_ref(sy_fun, c_kin=0.0):
    def up(e, st):
        ep, p, al = st
        el = e - ep
        s = 2.0 * G * (el - np.trace(el) / 3.0 * I3)
        xi = s - al
        q = np.sqrt(1.5 * np.sum(xi * xi))
        if q > sy_fun(p):
            d = brentq(lambda d: q - (3.0 * G + c_kin) * d - sy_fun(p + d), 0.0, q / (3.0 * G))
            n = 1.5 * xi / q
            ep = ep + d * n
            al = al + 2.0 / 3.0 * c_kin * d * n
            p = p + d
            s = s - 2.0 * G * d * n
        return s + K * np.trace(el) * I3, (ep, p, al)
    return up


def _dp_ref(e, st):
    ep, p, al = st
    tb, tp = np.tan(np.radians([20.0, 10.0]))
    el = e - ep
    s = 2.0 * G * (el - np.trace(el) / 3.0 * I3)
    h = K * np.trace(el)
    q = np.sqrt(1.5 * np.sum(s * s))
    f = q + h * tb - 40.0 - 400.0 * p
    if f > 0:
        d = f / (3.0 * G + K * tb * tp + 400.0)
        assert q > 3.0 * G * d
        n = 1.5 * s / q
        ep = ep + d * (n + tp / 3.0 * I3)
        p = p + d
        s = s - 2.0 * G * d * n
        h = h - K * tp * d
    return s + h * I3, (ep, p, al)


_VOCE = lambda p: 40.0 + 200.0 * p + 40.0 * (1.0 - np.exp(-10.0 * p))
_LIN = lambda p: 40.0 + 400.0 * p  # noqa: E731
_TAB = lambda p: 40.0 + 400.0 * p if p <= 0.1 else 80.0  # noqa: E731
_CDP = [E, NU, 20.0, 10.0, 2, 0, 40, 0.1, 80, 2, 0, 40, 0.1, 80, 1, 0, 0, 1, 0, 0]

CASES_REF = {
    "J2 Voce": (M.MAT_J2_PLASTICITY_NONLINEAR, _props(E, NU, 40, 200, 40, 10), 8, _j2_ref(_VOCE)),
    "J2 linear": (M.MAT_J2_PLASTICITY, _props(E, NU, 40, 400), 13, _j2_ref(_LIN)),
    "J2 table": (M.MAT_J2_PLASTICITY_TABULAR, _props(E, NU, 2, 1e9, 0, 40, 0, 80, 0.1), 8, _j2_ref(_TAB)),
    "ductile, no damage": (
        M.MAT_J2_DUCTILE_DAMAGE, _props(E, NU, 40, 400, 0, 10, 0, 0, 0, 0, 100, 1, 0), 10, _j2_ref(_LIN)),
    "Drucker-Prager": (M.MAT_DRUCKER_PRAGER, _props(E, NU, 40, 400, 20, 10), 8, _dp_ref),
}


def _path(rng):
    def sym():
        a = rng.normal(size=(3, 3))
        a = a + a.T
        return a - np.trace(a) / 3.0 * I3
    pts = [np.zeros((3, 3))] + [0.03 * sym() / 2.0 + 0.001 * rng.normal() * I3 for _ in range(5)]
    return [pts[i] + (pts[i + 1] - pts[i]) * k / 20 for i in range(5) for k in range(1, 21)]


def _drive(mt, p, n, path):
    s = np.zeros(n)
    out = []
    for e in path:
        S, C, s, err = M.material_dispatch_3d(mt, p, s.copy(), _v(e), I3.copy(), 1.0, 0.1)
        assert err == 0
        out.append(_t(S))
    return np.array(out), s


@pytest.fixture(scope="module")
def path():
    return _path(np.random.default_rng(1))


@pytest.fixture(scope="module")
def qmat():
    Q = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    return Q * np.linalg.det(Q)


@pytest.mark.parametrize("name", sorted(CASES_REF))
def test_vs_independent_reference(name, path):
    mt, p, n, ref = CASES_REF[name]
    a, _ = _drive(mt, p, n, path)
    st = (np.zeros((3, 3)), 0.0, np.zeros((3, 3)))
    r = []
    for e in path:
        x, st = ref(e, st)
        r.append(x)
    sc = np.abs(a).max()
    assert np.abs(a - np.array(r)).max() / sc < 1e-12


@pytest.mark.parametrize("name", sorted(CASES_REF))
def test_rotated_path(name, path, qmat):
    mt, p, n, _ = CASES_REF[name]
    a, _ = _drive(mt, p, n, path)
    b, _ = _drive(mt, p, n, [qmat @ e @ qmat.T for e in path])
    sc = np.abs(a).max()
    assert np.abs(np.array([qmat.T @ x @ qmat for x in b]) - a).max() / sc < 1e-12


def test_concrete_rotated_path(path, qmat):
    mt, p, n = M.MAT_CONCRETE_DP, _props(*_CDP), 10
    a, _ = _drive(mt, p, n, path)
    b, _ = _drive(mt, p, n, [qmat @ e @ qmat.T for e in path])
    sc = np.abs(a).max()
    assert np.abs(np.array([qmat.T @ x @ qmat for x in b]) - a).max() / sc < 1e-12


def test_concrete_shear_1_vs_50_end_r():
    """t12 acceptance: the 1-vs-50 gap must match the end-r column of the
    hint table (-2.5 %), NOT the 0.0 % that a frozen-r material would give."""
    mt, p, n = M.MAT_CONCRETE_DP, _props(*_CDP), 10
    shear = np.zeros((3, 3))
    shear[0, 1] = shear[1, 0] = 0.05
    o, _ = _drive(mt, p, n, [shear])
    m, _ = _drive(mt, p, n, [shear * k / 50 for k in range(1, 51)])
    gap = m[-1][0, 1] / o[-1][0, 1] - 1.0
    assert gap == pytest.approx(-0.025, abs=0.005)


def test_concrete_per_increment_matches_independent_reference():
    """Per-increment agreement with the tensor-form end-r reference to 1e-10
    (cdp_conv.ind(n, True) logic, rebuilt here without Voigt factors)."""
    E_c, nu_c = 4000.0, 0.3
    G_c = E_c / 2.0 / (1.0 + nu_c)
    K_c = E_c / 3.0 / (1.0 - 2.0 * nu_c)
    I3 = np.eye(3)
    tb, tp = np.tan(np.radians([20.0, 10.0]))
    mt, p, n = M.MAT_CONCRETE_DP, _props(*_CDP), 10
    ep = np.zeros((3, 3))
    kc = kt = 0.0
    s = np.zeros(n)
    worst = 0.0
    for k in range(1, 51):
        g = 0.1 * k / 50
        e = np.zeros((3, 3))
        e[0, 1] = e[1, 0] = g / 2
        el = e - ep
        st = 2.0 * G_c * (el - np.trace(el) / 3.0 * I3)
        h = K_c * np.trace(el)
        q = np.sqrt(1.5 * (st * st).sum())

        def wt(t):
            lv = np.linalg.eigvalsh(t)
            den = np.abs(lv).sum()
            return np.clip(lv, 0, None).sum() / den if den > 0 else 0.5

        r = wt(st + h * I3)
        dl = 0.0
        sig = st + h * I3
        for _ in range(300):
            f = q + h * tb - ((1 - r) * (40 + 400 * kc) + r * (40 + 400 * kt))
            if f <= 1e-9:
                dl = 0.0
                sig = st + h * I3
                break
            dl = f / (3.0 * G_c + K_c * tb * tp + 400.0 * ((1 - r) ** 2 + r * r))
            N = 1.5 * st / q
            sig = st - 2.0 * G_c * dl * N + (h - K_c * tp * dl) * I3
            rn = wt(sig)
            if abs(rn - r) < 1e-14:
                break
            r = rn
        if dl:
            ep = ep + dl * (1.5 * st / q + tp / 3.0 * I3)
            kc += (1 - r) * dl
            kt += r * dl
        S, _, s, err = M.material_dispatch_3d(
            mt, p, s.copy(), _v(e), I3.copy(), 1.0, 0.1)
        assert err == 0
        worst = max(worst, abs(S[3] - sig[0, 1]) / max(abs(sig[0, 1]), 1e-30))
    assert worst < 1e-10


def test_concrete_idempotent_at_converged_state():
    """t12 added acceptance: re-evaluating the material function at the
    converged strain and state must reproduce the stress exactly (the
    stress output re-evaluates the law this way). The old trial-r code
    re-yielded here (master 32 %)."""
    mt, p, n = M.MAT_CONCRETE_DP, _props(*_CDP), 10
    I3 = np.eye(3)
    for steps in (1, 5, 50):
        s = np.zeros(n)
        S = None
        for k in range(1, steps + 1):
            S, _, s, err = M.material_dispatch_3d(
                mt, p, s.copy(),
                _v(np.diag([0.0, 0.0, 0.0]) + 0.0) * 0.0
                + np.array([0, 0, 0, 0.1 * k / steps, 0, 0]),
                I3.copy(), 1.0, 0.1)
            assert err == 0
        S2, _, _, err2 = M.material_dispatch_3d(
            mt, p, s.copy(), np.array([0, 0, 0, 0.1, 0, 0]), I3.copy(), 1.0, 0.1)
        assert err2 == 0
        assert np.abs(S2 - S).max() / np.abs(S).max() < 1e-12


@pytest.mark.parametrize("name", sorted(CASES_REF))
def test_shear_1_vs_50(name):
    mt, p, n, _ = CASES_REF[name]
    shear = np.zeros((3, 3))
    shear[0, 1] = shear[1, 0] = 0.05
    o, _ = _drive(mt, p, n, [shear])
    m, _ = _drive(mt, p, n, [shear * k / 50 for k in range(1, 51)])
    assert m[-1][0, 1] / o[-1][0, 1] - 1.0 == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", sorted(CASES_REF))
def test_tangent_fd(name, path):
    mt, p, n, _ = CASES_REF[name]
    _, s = _drive(mt, p, n, path[:50])
    e0 = _v(path[50])
    C = M.material_dispatch_3d(mt, p, s.copy(), e0, I3.copy(), 1.0, 0.1)[1]
    D = np.zeros((6, 6))
    h = 1e-7
    for k in range(6):
        d = np.zeros(6)
        d[k] = h
        D[:, k] = (M.material_dispatch_3d(mt, p, s.copy(), e0 + d, I3.copy(), 1.0, 0.1)[0]
                   - M.material_dispatch_3d(mt, p, s.copy(), e0 - d, I3.copy(), 1.0, 0.1)[0]) / 2.0 / h
    assert np.abs(C - D).max() / np.abs(D).max() < 1e-9


def test_concrete_tangent_fd(path):
    mt, p, n = M.MAT_CONCRETE_DP, _props(*_CDP), 10
    _, s = _drive(mt, p, n, path[:50])
    e0 = _v(path[50])
    C = M.material_dispatch_3d(mt, p, s.copy(), e0, I3.copy(), 1.0, 0.1)[1]
    D = np.zeros((6, 6))
    h = 1e-7
    for k in range(6):
        d = np.zeros(6)
        d[k] = h
        D[:, k] = (M.material_dispatch_3d(mt, p, s.copy(), e0 + d, I3.copy(), 1.0, 0.1)[0]
                   - M.material_dispatch_3d(mt, p, s.copy(), e0 - d, I3.copy(), 1.0, 0.1)[0]) / 2.0 / h
    assert np.abs(C - D).max() / np.abs(D).max() < 1e-9

def _damage_call(eD, e, sdv, Gf=100.0, evol=0):
    p = _props(E, NU, 40, 400, 0, eD, 0, 0, 0, 0, Gf, 1.0, evol)
    return M.material_dispatch_3d(M.MAT_J2_DUCTILE_DAMAGE, p, sdv, e, I3.copy(), 1.0, 0.1)


def test_ductile_damage_independent_criteria():
    # Monotonic shear past initiation: omega, u_bar, D and the degraded
    # stress each match their closed-form definitions.
    eD, Gf, Lch = 0.005, 100.0, 1.0
    u_f = 2.0 * Gf / 40.0
    sdv = np.zeros(10)
    S = np.zeros(6)
    for k in range(1, 6):
        ev = np.zeros(6)
        ev[3] = 0.05 * k / 5
        S, _, sdv, err = _damage_call(eD, ev, sdv.copy(), Gf=Gf)
        assert err == 0
    eq, om, ub, D = float(sdv[6]), float(sdv[7]), float(sdv[8]), float(sdv[9])
    assert om == pytest.approx(eq / eD, rel=1e-9)
    assert ub == pytest.approx(Lch * max(0.0, eq - eD), rel=1e-9)
    assert D == pytest.approx(ub / u_f, rel=1e-9)
    # Histories diverge from undamaged J2 by design once damage starts, so
    # check the degraded elastic scaling instead: reload elastically ->
    # degraded slope (1-D)*mu on shear, history frozen.
    Su, _, sdv_u, _ = _damage_call(eD, np.array([0, 0, 0, 0.04, 0, 0]), sdv.copy(), Gf=Gf)
    assert float(Su[3]) == pytest.approx(float(S[3]) - (1.0 - D) * 0.01 * G, rel=1e-9)
    assert float(sdv_u[9]) == pytest.approx(D, rel=1e-12)


def test_ductile_damage_exponential_criterion():
    eD, Gf = 0.005, 100.0
    u_f = 2.0 * Gf / 40.0
    sdv = np.zeros(10)
    for k in range(1, 6):
        ev = np.zeros(6)
        ev[3] = 0.05 * k / 5
        p = _props(E, NU, 40, 400, 0, eD, 0, 0, 0, 0, Gf, 1.0, 1)
        _, _, sdv, err = M.material_dispatch_3d(
            M.MAT_J2_DUCTILE_DAMAGE, p, sdv.copy(), ev, I3.copy(), 1.0, 0.1)
        assert err == 0
    D, ub = float(sdv[9]), float(sdv[8])
    assert D == pytest.approx(1.0 - np.exp(-3.0 * ub / u_f), rel=1e-9)


def _cdp_props():
    flat = [30000.0, 0.2, 20.0, 15.0]
    comp = ((0.0, 30.0), (0.001, 35.0), (0.003, 30.0))
    tens = ((0.0, 3.0), (0.0002, 1.5), (0.001, 0.2))
    dtt = ((0.0, 0.0), (0.0005, 0.5), (0.001, 0.9))
    dct = ((0.0, 0.0), (0.002, 0.3), (0.005, 0.7))
    for tab in (comp, tens, dtt, dct):
        flat.append(float(len(tab)))
        for a, b in tab:
            flat += [float(a), float(b)]
    return np.array(flat, dtype=np.float64), (comp, tens, dtt, dct)


def _table_lookup(tab, x):
    if len(tab) == 1:
        return tab[0][1], 0.0
    if x <= tab[0][0]:
        return tab[0][1] + (tab[1][1] - tab[0][1]) / (tab[1][0] - tab[0][0]) * (x - tab[0][0]), \
            (tab[1][1] - tab[0][1]) / (tab[1][0] - tab[0][0])
    for i in range(len(tab) - 1):
        if x <= tab[i + 1][0]:
            slope = (tab[i + 1][1] - tab[i][1]) / (tab[i + 1][0] - tab[i][0])
            return tab[i][1] + slope * (x - tab[i][0]), slope
    slope = (tab[-1][1] - tab[-2][1]) / (tab[-1][0] - tab[-2][0])
    return tab[-1][1] + slope * (x - tab[-1][0]), slope


def test_concrete_damage_independent_criteria():
    # Single mixed shear/compression step from the virgin state, checked
    # against the independent END-r return: r solves w(sig_end(r)) = r
    # (fixed point from the trial weight), the ec/et split uses the END
    # weight, dt/dc match their tables at the new inelastic strains and the
    # stress equals (1-D) * sig_end.
    props, (comp, tens, dtt, dct) = _cdp_props()
    E_c, nu_c = 30000.0, 0.2
    mu_c = E_c / 2.0 / (1.0 + nu_c)
    K_c = E_c / 3.0 / (1.0 - 2.0 * nu_c)
    Ev = np.array([-0.0015, 0.0003, 0.0, 0.0012, 0.0, 0.0])
    S, _, sdv, err = M.material_dispatch_3d(
        M.MAT_CONCRETE_DP, props, np.zeros(10), Ev, I3.copy(), 1.0, 1.0)
    assert err == 0
    e_tr = Ev
    tr = e_tr[0] + e_tr[1] + e_tr[2]
    dev = e_tr.copy()
    dev[0] -= tr / 3.0
    dev[1] -= tr / 3.0
    dev[2] -= tr / 3.0
    s_tr = np.array([2 * mu_c * dev[0], 2 * mu_c * dev[1], 2 * mu_c * dev[2],
                     mu_c * dev[3], mu_c * dev[4], mu_c * dev[5]])
    h_tr = K_c * tr
    A = np.array([[s_tr[0] + h_tr, s_tr[3], s_tr[5]],
                  [s_tr[3], s_tr[1] + h_tr, s_tr[4]],
                  [s_tr[5], s_tr[4], s_tr[2] + h_tr]])
    lam = np.linalg.eigvalsh(A)
    l_dev = np.linalg.eigvalsh(np.array([[s_tr[0], s_tr[3], s_tr[5]],
                                         [s_tr[3], s_tr[1], s_tr[4]],
                                         [s_tr[5], s_tr[4], s_tr[2]]]))
    q_tr = np.sqrt(1.5 * (s_tr[0] ** 2 + s_tr[1] ** 2 + s_tr[2] ** 2
                          + 2.0 * (s_tr[3] ** 2 + s_tr[4] ** 2 + s_tr[5] ** 2)))
    sigc0, Hc = _table_lookup(comp, 0.0)
    sigt0, Ht = _table_lookup(tens, 0.0)
    tb = np.tan(np.radians(20.0))
    tp = np.tan(np.radians(15.0))

    def back(r):
        sigy = (1 - r) * sigc0 + r * sigt0
        f = q_tr + h_tr * tb - sigy
        Heff = (1 - r) ** 2 * Hc + r ** 2 * Ht
        dl = f / (3.0 * mu_c + K_c * tb * tp + Heff)
        e = np.array([l_dev[i] * (1 - 3.0 * mu_c * dl / q_tr) + h_tr
                      - K_c * tp * dl for i in range(3)])
        return dl, e

    def w3(e):
        den = np.abs(e).sum()
        return e[e > 0].sum() / den if den > 0 else 0.5

    r = w3(l_dev + h_tr)
    for _ in range(200):
        dl, e = back(r)
        rn = w3(e)
        if abs(rn - r) < 1e-13:
            break
        r = rn
    dl, e = back(r)
    ec, et = float(sdv[6]), float(sdv[7])
    assert ec == pytest.approx((1 - r) * dl, rel=1e-9)
    assert et == pytest.approx(r * dl, rel=1e-9)
    dt, _ = _table_lookup(dtt, et)
    dc, _ = _table_lookup(dct, ec)
    assert float(sdv[8]) == pytest.approx(min(max(dt, 0.0), 0.999), rel=1e-9)
    assert float(sdv[9]) == pytest.approx(min(max(dc, 0.0), 0.999), rel=1e-9)
    D = 1.0 - (1.0 - float(sdv[8])) * (1.0 - float(sdv[9]))
    S_eff = np.array([e[0], e[1], e[2], 0.0, 0.0, 0.0])
    # e holds the END principal stresses; map back to the trial frame via
    # the trial eigenvectors (flow keeps the trial principal axes).
    _, evec = np.linalg.eigh(A)
    T = np.zeros((3, 3))
    for i in range(3):
        T[i, i] = e[i]
    Full = evec @ T @ evec.T
    S_eff = np.array([Full[0, 0], Full[1, 1], Full[2, 2],
                      Full[0, 1], Full[1, 2], Full[2, 0]])
    np.testing.assert_allclose(S, (1.0 - D) * S_eff, rtol=1e-9, atol=1e-9)


# --- MAT_HYPER_VISCOELASTIC tangent acceptance (task3 addendum, ported from
#     chk_visco_tangent.py) ---------------------------------------------------

def _hv_props(base, p0, p1, p2, terms):
    q = np.zeros(64)
    q[0] = base
    q[1:4] = p0, p1, p2
    q[4] = len(terms)
    for i, (g, tau) in enumerate(terms):
        q[5 + 2 * i] = g
        q[6 + 2 * i] = tau
    return q


def _hv_call(p, s, e, F, dt):
    return M.material_dispatch_3d(M.MAT_HYPER_VISCOELASTIC, p, s.copy(),
                                  e.copy(), F.copy(), float(np.linalg.det(F)), dt)


def _voigt_to_tensor(S):
    return np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])


_HV_BASES = (
    ("NeoHooke", M.MAT_HYPERELASTIC_NEOHOOKEAN, (1.0, 1000.0, 0.0)),
    ("ArrudaBoyce", M.MAT_HYPERELASTIC_ARRUDA_BOYCE, (1.0, 3.0, 1000.0)),
    ("MooneyRivlin", M.MAT_HYPERELASTIC_MOONEY_RIVLIN, (0.4, 0.1, 0.002)),
)
_HV_TERM_SETS = (((0.3, 0.2),),
                 ((0.3, 0.2), (0.2, 2.0)),
                 ((0.1, 0.01), (0.1, 0.1), (0.1, 1.0),
                  (0.05, 10.0), (0.05, 50.0), (0.05, 100.0)))


@pytest.mark.parametrize("base_idx", range(len(_HV_BASES)))
@pytest.mark.parametrize("terms_idx", range(len(_HV_TERM_SETS)))
def test_hyper_visco_tangent_fd_and_fresh_state(base_idx, terms_idx):
    """Bases NH / AB / MR (Yeoh refused: props[5] collides with Prony g1),
    1/2/6 Prony terms, J = 0.95/1/1.05, NONZERO history:
    tangent vs central FD <= 1e-7; at dt->0 fresh state the stress equals
    the base model's own response (AB within 1e-12, others ~1e-14)."""
    bname, base, (p0, p1, p2) = _HV_BASES[base_idx]
    terms = _HV_TERM_SETS[terms_idx]
    p = _hv_props(base, p0, p1, p2, terms)
    rng = np.random.default_rng(11 + base_idx * 7 + terms_idx)
    worst_tan = 0.0
    for J in (0.95, 1.0, 1.05):
        for _trial in range(3):
            F0 = J ** (1.0 / 3.0) * I3
            dF = rng.standard_normal((3, 3)) * 0.02
            dF = dF - dF.T
            F = (F0 + dF) * (np.linalg.det(F0 + dF) / np.linalg.det(F0)) ** (-1.0 / 3.0)
            C = F.T @ F
            Ev = np.array([0.5 * (C[0, 0] - 1), 0.5 * (C[1, 1] - 1),
                           0.5 * (C[2, 2] - 1), C[0, 1], C[1, 2], C[2, 0]])
            s = np.zeros(64)
            for _k in range(3):
                dE = rng.standard_normal(6) * 0.01
                S, _, s, er = _hv_call(p, s, Ev + dE, F, 0.1)
                assert er == 0
            S0, C0, s0, er0 = _hv_call(p, s, Ev, F, 0.1)
            assert er0 == 0
            D = np.zeros((6, 6))
            h = 1e-7
            for j in range(6):
                a = Ev.copy(); a[j] += h
                b = Ev.copy(); b[j] -= h
                Sp, _, _, _ = _hv_call(p, s, a, F, 0.1)
                Sm, _, _, _ = _hv_call(p, s, b, F, 0.1)
                D[:, j] = (Sp - Sm) / (2 * h)
            # single global relative measure: per-column normalization blows
            # up on the near-zero columns (shear of an almost-rotation F)
            worst_tan = max(worst_tan, np.abs(C0 - D).max() / np.abs(D).max())
            sfresh = np.zeros(64)
            S_inst, _, _, _ = _hv_call(p, sfresh, Ev, F, 0.0)
            if base == M.MAT_HYPERELASTIC_NEOHOOKEAN:
                Sb = M._neohookean_pk2_voigt(Ev, p0, p1)
            elif base == M.MAT_HYPERELASTIC_ARRUDA_BOYCE:
                Sb = M._arruda_boyce_pk2_voigt(Ev, p0, p1, p2)
            else:
                Sb = M._mooney_rivlin_pk2_voigt(Ev, p0, p1, p2)
            # dt=0.0 is the exact glassy limit (gamma_m = 1 - xi/2): S =
            # S_vol + S_dev = the base response itself; residual is the
            # projection roundoff (~1e-14).
            Sb_t = _voigt_to_tensor(Sb)
            Si_t = _voigt_to_tensor(S_inst)
            dmax = np.abs(Si_t - Sb_t).max()
            assert dmax <= 1e-12, \
                f"{bname} fresh-state stress |d| {dmax:.3e}"
    assert worst_tan < 1e-7, f"{bname} terms={len(terms)}: tangent FD {worst_tan:.3e}"


def test_hyper_visco_yeoh_base_refused():
    """Yeoh base: d1 = props[5] collides with the first Prony g1 slot, so the
    kernel refuses instead of producing a wrong value."""
    p = _hv_props(M.MAT_HYPERELASTIC_YEOH, 0.1, 0.02, 0.003,
                  ((0.3, 0.2),))
    _, _, _, er = _hv_call(p, np.zeros(64),
                           np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]), I3, 0.1)
    assert er == 1
