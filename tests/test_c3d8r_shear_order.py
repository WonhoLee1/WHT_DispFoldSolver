"""RED (task: C3D8R kernel shear order -> standard [12, 23, 31]).

The C3D8R kernel's B0 shear rows are [gamma23, gamma31, gamma12] while
``material_dispatch_3d`` and every other dispatching 3D kernel use
[gamma12, gamma23, gamma31].  Isotropic materials are invariant under the
permutation (verified: J2/hyper rows of chk_rec3 pass); anisotropic materials
(custom elastic C44!=C55!=C66) read the wrong shear strain.

RED tests (direct kernel calls, no solver):
1. aniso-C pure-shear mean stress must equal C @ eps_std per component
   (kernel call: mean-P from fe via (1/V) sum f_a (x) x_a).
2. aniso-C combined affine field (all six components distinct): mean-P must
   equal C_true @ eps_std exactly.
3. J2 SDV slots: pure gamma12 field through a one-step solve must put the
   plastic shear in SDV slot 3 (=12), not slot 5.

Isotropic regression (must stay identical to roundoff after the fix) is
covered by the C3D8R rows of chk_rec3.py and tests/test_recovery3d_*.
"""
import numpy as np
import pytest

from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D
from dispsolver.material3d.numba_materials import (
    MAT_CUSTOM_ELASTIC,
    MAT_J2_PLASTICITY,
    material_dispatch_3d,
)
from dispsolver.element3d.c3d8r_numba import compute_c3d8r_element_numba

X = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
              [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])

# aniso C: normal 2308-ish, shears C44(12)=100, C55(23)=700, C66(31)=400
_LAM = 4000.0 * 0.3 / ((1.3) * (1 - 0.6))
_MU = 4000.0 / 2.6
C_ANISO = np.diag([_LAM + 2 * _MU, _LAM + 2 * _MU, _LAM + 2 * _MU,
                   100.0, 700.0, 400.0])

_PROPS = np.zeros(64)
_PROPS[:36] = C_ANISO.ravel()


def _mean_P(fe, x):
    """(1/V) sum_a f_a (x) x_a for the unit cube (V=1)."""
    f = fe.reshape(-1, 3)
    m = f.T @ x
    return m


def _hex8_B_std(dNdx):
    B = np.zeros((6, 24))
    for a in range(8):
        B[0, 3 * a + 0] = dNdx[0, a]
        B[1, 3 * a + 1] = dNdx[1, a]
        B[2, 3 * a + 2] = dNdx[2, a]
        B[3, 3 * a + 0] = dNdx[1, a]
        B[3, 3 * a + 1] = dNdx[0, a]
        B[4, 3 * a + 1] = dNdx[2, a]
        B[4, 3 * a + 2] = dNdx[1, a]
        B[5, 3 * a + 0] = dNdx[2, a]
        B[5, 3 * a + 2] = dNdx[0, a]
    return B


def _B0_of(coords):
    g = 1.0 / np.sqrt(3.0)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    dN = np.zeros((3, 8))
    for a in range(8):
        dN[0, a] = 0.125 * s[a, 0] * (1 + s[a, 1] * 0.0) * (1 + s[a, 2] * 0.0)
        dN[1, a] = 0.125 * s[a, 1] * (1 + s[a, 0] * 0.0) * (1 + s[a, 2] * 0.0)
        dN[2, a] = 0.125 * s[a, 2] * (1 + s[a, 0] * 0.0) * (1 + s[a, 1] * 0.0)
    # centroid derivatives need the actual Jacobian: use the hex8 centroid rule
    dN = np.zeros((3, 8))
    for a in range(8):
        dN[0, a] = 0.125 * s[a, 0]
        dN[1, a] = 0.125 * s[a, 1]
        dN[2, a] = 0.125 * s[a, 2]
    J = dN @ coords
    return np.linalg.inv(J) @ dN


def test_kernel_pure_shear12_aniso_mean_P():
    """pure gamma12: mean-P must be [0,0,0,C44*g,0,0]; the kernel's slot5 row
    makes it come out as C66*g on the wrong component before the fix."""
    g = 0.02
    u = np.zeros(24)
    u[0::3] = g * X[:, 1]
    Ke, fe, err = compute_c3d8r_element_numba(
        np.ascontiguousarray(X), u, MAT_CUSTOM_ELASTIC,
        np.ascontiguousarray(_PROPS), np.zeros((1, 8)), 0.1,
        np.zeros(8, dtype=np.float64))
    assert err == 0
    P = _mean_P(fe, X)
    # reference: true aniso response on the std-ordered strain
    B_std = _hex8_B_std(_B0_of(X))
    eps = B_std @ u
    S_true = C_ANISO @ eps
    P_true = np.array([[S_true[0], S_true[3], S_true[5]],
                       [S_true[3], S_true[1], S_true[4]],
                       [S_true[5], S_true[4], S_true[2]]])
    assert abs(P[0, 1] - P_true[0, 1]) / max(abs(P_true[0, 1]), 1e-30) < 1e-10, \
        f"S12 mean-P={P[0, 1]:.4f} want {P_true[0, 1]:.4f}"
    assert abs(P[0, 2]) < 1e-10 * max(1.0, abs(P_true[0, 1])), \
        f"S13 should be 0, got {P[0, 2]:.4f}"
    assert abs(P[1, 2]) < 1e-10 * max(1.0, abs(P_true[0, 1])), \
        f"S23 should be 0, got {P[1, 2]:.4f}"


def test_kernel_combined_affine_aniso_mean_P():
    """all six strain components distinct: mean-P == C_true @ eps_std exactly."""
    G = np.array([[1., .3, .7], [.1, -.3, .2], [.1, .3, -.4]])
    e = 0.01
    u = (X @ (e * G).T).reshape(-1)
    Ke, fe, err = compute_c3d8r_element_numba(
        np.ascontiguousarray(X), u, MAT_CUSTOM_ELASTIC,
        np.ascontiguousarray(_PROPS), np.zeros((1, 8)), 0.1,
        np.zeros(8, dtype=np.float64))
    assert err == 0
    P = _mean_P(fe, X)
    B_std = _hex8_B_std(_B0_of(X))
    eps = B_std @ u
    S_true = C_ANISO @ eps
    P_true = np.array([[S_true[0], S_true[3], S_true[5]],
                       [S_true[3], S_true[1], S_true[4]],
                       [S_true[5], S_true[4], S_true[2]]])
    assert np.allclose(P, P_true, rtol=1e-10, atol=1e-10), \
        f"mean-P={np.round(P, 5)} want {np.round(P_true, 5)}"


def test_sdv_slot_gamma12_is_slot3():
    """solver path: pure gamma12 beyond yield puts plastic shear in SDV slot 3."""
    mats = {"mat_type": MAT_J2_PLASTICITY, "E": 4000.0, "nu": 0.3,
            "yield_stress": 20.0, "hardening_modulus": 100.0}
    mesh = Mesh3D()
    for i, c in enumerate(X, 1):
        mesh.add_node(i, *c)
    mesh.add_element(1, list(range(1, 9)), "C3D8R", pid=1)
    solver = DynamicSolver3D(mesh, materials={1: mats}, nlgeom=False)
    g = 0.03
    c0 = X.mean(0)
    for a, nid in enumerate(range(1, 9)):
        solver.fix_dof(nid, 0, g * (X[a, 1] - c0[1]))
        solver.fix_dof(nid, 1, 0.0)
        solver.fix_dof(nid, 2, 0.0)
    conv, _ = solver.solve_step(dt=0.1)
    assert conv
    sdv = solver.elem_sdvs[0, 0]
    active = int(np.argmax(np.abs(sdv[3:6]))) + 3
    assert active == 3, \
        f"gamma12 must activate SDV slot 3 (=12), got slot {active} " \
        f"(slots 12/23/31 = {sdv[3]:.5f}/{sdv[4]:.5f}/{sdv[5]:.5f})"


def test_dispatch_aniso_order_unchanged():
    """the dispatcher itself must stay std order (guard against fixing the
    wrong side): eps slot3=0.03 -> S12 = C44*eps."""
    E = np.array([0.0, 0.0, 0.0, 0.03, 0.0, 0.0])
    S, _, _, err = material_dispatch_3d(
        MAT_CUSTOM_ELASTIC, np.ascontiguousarray(_PROPS), np.zeros(0),
        np.ascontiguousarray(E), np.ascontiguousarray(np.eye(3)), 1.0, 0.1)
    assert err == 0
    assert abs(S[3] - 100.0 * 0.03) < 1e-9, f"S12={S[3]} want {100.0 * 0.03}"
    assert abs(S[4]) < 1e-12 and abs(S[5]) < 1e-12
