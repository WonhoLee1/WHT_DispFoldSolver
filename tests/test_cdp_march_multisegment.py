# Multi-segment CDP tables on a REAL concrete deck -- compression 4-row
# hardening + tension 4-row softening, several rows.  An older return broke
# here (yield error 0.9-108 %, tension error_flag=1 for every n).  Every
# increment must satisfy the backward-Euler equations of Abaqus CDP, checked
# on full tensors (no code shared with the kernel), and re-evaluate unchanged.
#
# Kink points are avoided in the drive increments (the kernel's central-
# difference tangent averages the two slopes at a kink; the return map
# itself is exact).
from __future__ import annotations

import math

import numpy as np
import pytest

import dispsolver.material3d.numba_materials as M

def _seg(t, x):
    """value, slope to the right of x, distance to the next row (constant beyond the last row)."""
    for (a, b), (c, d) in zip(t, t[1:]):
        if x < c:
            s = (d - b) / (c - a)
            return b + s * (x - a), s, c - x
    return t[-1][1], 0.0, np.inf


def _w(l):
    s = np.abs(l).sum()
    return (np.clip(l, 0, None).sum() / s) if s > 0 else 0.5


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


# Abaqus defaults: fb0/fc0 = 1.16, Kc = 2/3, flow potential eccentricity 0.1
ALPHA, GAMMA, ECC = 0.16 / 1.32, 3.0, 0.1


def _return_residuals(S, sdv, sdv_old, e_voigt):
    """Residuals of the backward-Euler equations (no damage in this deck: effective = nominal stress)."""
    I = np.eye(3)
    G, K = E / 2 / (1 + NU), E / 3 / (1 - 2 * NU)
    sig = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
    ep, dep = _tn(sdv[:6]), _tn(sdv[:6]) - _tn(sdv_old[:6])
    el = _tn(e_voigt) - ep
    elastic = sig - (K * np.trace(el) * I + 2 * G * (el - np.trace(el) / 3 * I))
    h = np.trace(sig) / 3
    s = sig - h * I
    q = np.sqrt(1.5 * (s * s).sum())
    lam = np.linalg.eigvalsh(sig)
    r = _w(lam)
    # flow: G = sqrt((ecc sigt0 tan psi)^2 + q^2) + h tan psi
    dl = np.trace(dep) / TP
    flow = dep - dl * (1.5 * s / np.hypot(ECC * TENS[0][1] * TP, q) + TP / 3 * I)
    # hardening: the weight r enters here only
    de = np.linalg.eigvalsh(dep)
    hard = np.array([sdv[6] - sdv_old[6] - (1 - r) * max(-de[0], 0.0),
                     sdv[7] - sdv_old[7] - r * max(de[-1], 0.0)])
    # yield (Lubliner / Lee-Fenves)
    sc, st = _seg(COMP, sdv[6])[0], _seg(TENS, sdv[7])[0]
    beta = sc / st * (1 - ALPHA) - (1 + ALPHA)
    F = (q + 3 * ALPHA * h + beta * max(lam[-1], 0.0) - GAMMA * max(-lam[-1], 0.0)) / (1 - ALPHA) - sc
    return elastic, flow, hard, F, dl, sc


@pytest.mark.parametrize("nm, d", CASES)
@pytest.mark.parametrize("n", NSTEPS)
def test_multisegment_tables_satisfy_the_return_equations(nm, d, n):
    p = _props()
    dt = _tn(np.array(d))
    sdv = np.zeros(10)
    flowed = 0.0
    for k in range(1, n + 1):
        e_v = _voigt(dt * k / n)
        S, sdv_new, err = _kern(p, sdv, e_v)
        assert err == 0, f"{nm} n={n} k={k}: kernel error_flag={err}"
        elastic, flow, hard, F, dl, sc = _return_residuals(S, sdv_new, sdv, e_v)
        assert np.abs(elastic).max() <= 1e-9 * (np.abs(S).max() + 1.0), "elastic law"
        assert dl >= -1e-12, "plastic multiplier"
        assert np.abs(flow).max() <= 1e-10, "flow rule"
        assert np.abs(hard).max() <= 1e-10, "hardening"
        assert F <= 1e-8 * sc, "outside the yield surface"
        if dl > 1e-10:
            assert abs(F) <= 1e-8 * sc, "plastic state off the yield surface"
        flowed += max(dl, 0.0)
        sdv = sdv_new
    assert flowed > 0.0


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
