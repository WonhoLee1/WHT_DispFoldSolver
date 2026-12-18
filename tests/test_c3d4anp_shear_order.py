"""A13-2 RED: C3D4_ANP kernel shear order -> std [12, 23, 31].

Direct kernel calls with anisotropic MAT_CUSTOM_ELASTIC (C44!=C55!=C66):
a pure gamma12 displacement field must produce mean-P S12 = C44*g, and a
combined affine field must produce mean-P == C @ eps_std exactly.
"""
import numpy as np
import pytest

from dispsolver.material3d.numba_materials import MAT_CUSTOM_ELASTIC
from dispsolver.element3d.c3d4_anp_numba import compute_c3d4_anp_element_numba

T = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])

_LAM = 4000.0 * 0.3 / (1.3 * 0.4)
_MU = 4000.0 / 2.6
C_ANISO = np.diag([_LAM + 2 * _MU, _LAM + 2 * _MU, _LAM + 2 * _MU,
                   100.0, 700.0, 400.0])
_PROPS = np.zeros(64)
_PROPS[:36] = C_ANISO.ravel()


def _tet4_B_std(coords):
    # constant gradient for the linear tet: dN/dx from the reference edges
    dN = np.zeros((3, 4))
    dN[:, 0] = [-1., -1., -1.]
    dN[:, 1] = [1., 0., 0.]
    dN[:, 2] = [0., 1., 0.]
    dN[:, 3] = [0., 0., 1.]
    Jinv = np.linalg.inv(dN @ coords)
    return Jinv @ dN


def _B_std(dNdx):
    B = np.zeros((6, 12))
    for a in range(4):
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


def _mean_P(fe, x):
    """(1/V) sum_a f_a (x) x_a; the reference tet has V = 1/6."""
    f = fe.reshape(-1, 3)
    return (f.T @ x) / (1.0 / 6.0)


def test_anp_pure_shear12_aniso():
    g = 0.02
    u = np.zeros(12)
    u[0::3] = g * T[:, 1]
    Ke, fe, err = compute_c3d4_anp_element_numba(
        np.ascontiguousarray(T), u, 1.0,                     # J_bar_e = 1 (homogeneous)
        mat_type=MAT_CUSTOM_ELASTIC,
        props=np.ascontiguousarray(_PROPS),
        sdvs=np.zeros((1, 10)), dt=0.1, elem_controls=np.zeros(0))
    assert err == 0
    P = _mean_P(fe, T)
    B_std = _B_std(_tet4_B_std(T))
    eps = B_std @ u
    S_true = C_ANISO @ eps
    P_true = np.array([[S_true[0], S_true[3], S_true[5]],
                       [S_true[3], S_true[1], S_true[4]],
                       [S_true[5], S_true[4], S_true[2]]])
    assert abs(P[0, 1] - P_true[0, 1]) / max(abs(P_true[0, 1]), 1e-30) < 1e-10, \
        f"S12 mean-P={P[0, 1]:.4f} want {P_true[0, 1]:.4f}"
    assert abs(P[0, 2]) < 1e-10, f"S13 should be 0, got {P[0, 2]:.4f}"
    assert abs(P[1, 2]) < 1e-10, f"S23 should be 0, got {P[1, 2]:.4f}"


def test_anp_combined_affine_aniso():
    G = np.array([[1., .3, .7], [.1, -.3, .2], [.1, .3, -.4]])
    e = 0.01
    u = (T @ (e * G).T).reshape(-1)
    # single element: the nodally-averaged J equals its own detF, so c_e = 1
    # (patch-test condition) and eps_bar == the plain affine strain.
    J_bar = float(np.linalg.det(np.eye(3) + e * G))
    u = (T @ (e * G).T).reshape(-1)
    Ke, fe, err = compute_c3d4_anp_element_numba(
        np.ascontiguousarray(T), u, J_bar,
        mat_type=MAT_CUSTOM_ELASTIC,
        props=np.ascontiguousarray(_PROPS),
        sdvs=np.zeros((1, 10)), dt=0.1, elem_controls=np.zeros(0))
    assert err == 0
    P = _mean_P(fe, T)
    B_std = _B_std(_tet4_B_std(T))
    eps = B_std @ u
    S_true = C_ANISO @ eps
    P_true = np.array([[S_true[0], S_true[3], S_true[5]],
                       [S_true[3], S_true[1], S_true[4]],
                       [S_true[5], S_true[4], S_true[2]]])
    assert np.allclose(P, P_true, rtol=1e-9, atol=1e-12), \
        f"mean-P={np.round(P, 5)} want {np.round(P_true, 5)}"
