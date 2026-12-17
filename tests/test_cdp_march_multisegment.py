# Multi-segment CDP tables (task3 item 4): the march rewrite on a REAL
# concrete deck — compression 4-row hardening + tension 4-row softening,
# several rows, so the old fixed-start-slope return broke (yield error
# 0.9-108 %, tension error_flag=1 for every n).  The kernel must now agree
# with the reference prototype (a2_a7_repro/cdp_march.py, vendored below)
# to <= 1e-10, stay on the yield surface, and re-evaluate unchanged.
#
# Kink points are avoided in the drive increments (the kernel's central-
# difference tangent averages the two slopes at a kink; the return map
# itself is exact).
from __future__ import annotations

import math

import numpy as np
import pytest

import dispsolver.material3d.numba_materials as M

# --- reference prototype (vendored from .omc/handoffs/a2_a7_repro/cdp_march.py) ---

def _seg(t, x):
    """value, slope to the right of x, distance to the next row (constant beyond the last row)."""
    for (a, b), (c, d) in zip(t, t[1:]):
        if x < c:
            s = (d - b) / (c - a)
            return b + s * (x - a), s, c - x
    return t[-1][1], 0.0, np.inf


def _march(top, A, C, T, kc, kt, r, dl=0.0):
    """smallest dl > 0 with top - A dl - (1-r) sc - r st = 0, marching from the given dl."""
    for _ in range(len(C) + len(T) + 2):
        sc, Hc, lc = _seg(C, kc + (1 - r) * dl)
        st, Ht, lt = _seg(T, kt + r * dl)
        g = top - A * dl - (1 - r) * sc - r * st
        slope = A + (1 - r) ** 2 * Hc + r * r * Ht
        step = min(lc / (1 - r) if r < 1 else np.inf, lt / r if r > 0 else np.inf)
        if g <= 0:
            return dl
        if slope > 0 and g / slope <= step:
            return dl + g / slope
        if not np.isfinite(step):
            return None
        dl += step * (1 + 1e-15) + 1e-300
    return None


def _w(l):
    s = np.abs(l).sum()
    return (np.clip(l, 0, None).sum() / s) if s > 0 else 0.5


def _proto_update(e, ep, kc, kt, p):
    E, nu, tb, tp, C, T = p
    G = E / 2 / (1 + nu)
    K = E / 3 / (1 - 2 * nu)
    I = np.eye(3)
    el = e - ep
    s = 2 * G * (el - np.trace(el) / 3 * I)
    h = K * np.trace(el)
    q = np.sqrt(1.5 * (s * s).sum())
    l = np.linalg.eigvalsh(s)
    r = _w(l + h)
    if q + h * tb - (1 - r) * _seg(C, kc)[0] - r * _seg(T, kt)[0] <= 1e-12 * (q + abs(h) + 1):
        return s + h * I, ep, kc, kt, "elastic"
    A = 3 * G + K * tb * tp
    a, b = 0.0, 1.0

    def R(r):
        dl = _march(q + h * tb, A, C, T, kc, kt, r)
        return (dl, _w(l * (1 - 3 * G * dl / q) + h - K * tp * dl) - r) \
            if dl is not None and 3 * G * dl < q else (None, None)

    for _ in range(80):
        dl, y = R(r)
        if dl is None:
            break
        if abs(y) < 1e-13:
            return (s * (1 - 3 * G * dl / q) + (h - K * tp * dl) * I,
                    ep + dl * (1.5 * s / q + tp / 3 * I), kc + (1 - r) * dl, kt + r * dl, "cone")
        if y > 0:
            a = r
        else:
            b = r
        d = 1e-7 if r < 0.5 else -1e-7
        y2 = R(r + d)[1]
        n = r - y * d / (y2 - y) if y2 is not None and y2 != y else 0.5 * (a + b)
        r = n if a < n < b else 0.5 * (a + b)
    else:
        return None, ep, kc, kt, "no weight"
    d0 = q / (3 * G)
    if h * tb - K * tb * tp * d0 - _seg(T, kt + d0)[0] < -1e-9 * (q + abs(h)):
        return None, ep, kc, kt, "no apex"
    dl = _march(h * tb, K * tb * tp, C, T, kc, kt, 1.0, d0)
    if dl is None:
        return None, ep, kc, kt, "no apex"
    hn = h - K * tp * dl
    return hn * I, ep + (s / (2 * G)) + dl * tp / 3 * I, kc, kt + dl, "apex"

# --- the real deck ---

E, NU = 4000.0, 0.3
TB = math.tan(math.radians(20.0))
TP = math.tan(math.radians(10.0))
COMP = [(0.0, 40.0), (0.01, 60.0), (0.03, 70.0), (0.2, 75.0)]
TENS = [(0.0, 20.0), (0.005, 12.0), (0.02, 5.0), (0.2, 2.0)]
_PROTO = (E, NU, TB, TP, COMP, TENS)


def _props():
    flat = [E, NU, 20.0, 10.0]
    for tab in (COMP, TENS, ((0.0, 0.0),), ((0.0, 0.0),)):
        flat.append(float(len(tab)))
        for a, b in tab:
            flat += [float(a), float(b)]
    p = np.zeros(64)
    p[:len(flat)] = flat
    return p


def _tn(v):
    m = np.zeros((3, 3))
    m[0, 0], m[1, 1], m[2, 2] = v[0], v[1], v[2]
    m[0, 1] = m[1, 0] = v[3] / 2
    m[1, 2] = m[2, 1] = v[4] / 2
    m[0, 2] = m[2, 0] = v[5] / 2
    return m


def _voigt(m):
    return np.array([m[0, 0], m[1, 1], m[2, 2], 2 * m[0, 1], 2 * m[1, 2], 2 * m[2, 0]])


def _kern(p, sdv, e_voigt):
    S, _, sdv2, err = M.material_dispatch_3d(
        M.MAT_CONCRETE_DP, p, sdv.copy(), e_voigt.copy(), np.eye(3), 1.0, 1.0)
    return S, sdv2, err


CASES = (("shear", [0.0, 0.0, 0.0, 0.1, 0.0, 0.0]),
         ("tension", [0.02, -0.003, -0.003, 0.0, 0.0, 0.0]),
         ("compression", [-0.1, 0.04, 0.04, 0.0, 0.0, 0.0]))
NSTEPS = (1, 2, 5, 20, 100)


@pytest.mark.parametrize("nm, d", CASES)
@pytest.mark.parametrize("n", NSTEPS)
def test_multisegment_tables_match_prototype(nm, d, n):
    p = _props()
    dt = _tn(np.array(d))
    ep = np.zeros((3, 3))
    kc = kt = 0.0
    sdv = np.zeros(10)
    for k in range(1, n + 1):
        e = dt * k / n
        sig_p, ep_p, kc_p, kt_p, f_p = _proto_update(e, ep, kc, kt, _PROTO)
        assert sig_p is not None, f"{nm} n={n} k={k}: prototype failed ({f_p})"
        S, sdv, err = _kern(p, sdv, _voigt(e))
        assert err == 0, f"{nm} n={n} k={k}: kernel error_flag={err}"
        S_t = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
        assert np.abs(S_t - sig_p).max() <= 1e-10
        assert abs(sdv[6] - kc_p) <= 1e-10, "compression history kc"
        assert abs(sdv[7] - kt_p) <= 1e-10, "tension history kt"
        ep, kc, kt = ep_p, kc_p, kt_p


@pytest.mark.parametrize("nm, d", CASES)
@pytest.mark.parametrize("n", NSTEPS)
def test_multisegment_tables_stay_on_yield_surface(nm, d, n):
    """End state: the consistency residual q + h*tb - (1-r) sc(kc) - r st(kt)
    vanishes (r = tension weight of the returned stress)."""
    p = _props()
    dt = _tn(np.array(d))
    sdv = np.zeros(10)
    for k in range(1, n + 1):
        S, sdv, err = _kern(p, sdv, _voigt(dt * k / n))
        assert err == 0
    s_t = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
    h = np.trace(s_t) / 3.0
    q = np.sqrt(1.5 * ((s_t - h * np.eye(3)) ** 2).sum())
    r = _w(np.linalg.eigvalsh(s_t))
    kc, kt = float(sdv[6]), float(sdv[7])
    f = q + h * TB - (1 - r) * _seg(COMP, kc)[0] - r * _seg(TENS, kt)[0]
    assert abs(f) <= 1e-9 * (q + abs(h) + 1.0)


@pytest.mark.parametrize("nm, d", CASES)
@pytest.mark.parametrize("n", NSTEPS)
def test_multisegment_tables_reevaluate_unchanged(nm, d, n):
    p = _props()
    dt = _tn(np.array(d))
    sdv = np.zeros(10)
    for k in range(1, n + 1):
        S, sdv, err = _kern(p, sdv, _voigt(dt * k / n))
        assert err == 0
    S2, _, err2 = _kern(p, sdv.copy(), _voigt(dt))
    assert err2 == 0
    scale = max(np.abs(S).max(), 1.0)
    assert np.abs(S2 - S).max() <= 1e-10 * scale


def test_multisegment_tension_never_errors():
    """The headline defect: with a real softening table every tension
    increment returned error_flag=1. All n must converge now."""
    p = _props()
    dt = _tn(np.array([0.02, -0.003, -0.003, 0.0, 0.0, 0.0]))
    sdv = np.zeros(10)
    for n in (1, 2, 5, 20, 100, 2000):
        sdv = np.zeros(10)
        for k in range(1, n + 1):
            S, sdv, err = _kern(p, sdv, _voigt(dt * k / n))
            assert err == 0, f"tension n={n} k={k}: error_flag={err}"
