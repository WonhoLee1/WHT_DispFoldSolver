"""C3D8_FBAR: the element stiffness is the derivative of its own internal force, also while yielding."""
import numpy as np
import pytest

from dispsolver.element3d.c3d8_fbar_tl_numba import _compute_c3d8_fbar_tl_element_umat_numba as element
from dispsolver.material3d.numba_materials import MAT_J2_PLASTICITY, MAT_LINEAR_ELASTIC

X = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
E, NU, SY, H = 4000.0, 0.3, 80.0, 400.0


def _displacement(e):
    x, y, z = X.T
    return np.column_stack([e * x * (2.0 * y - 0.5), -0.3 * e * y, e * z * x]).ravel()


@pytest.mark.parametrize("mat, props, n_sdv", [(MAT_LINEAR_ELASTIC, [E, NU], 0), (MAT_J2_PLASTICITY, [E, NU, SY, H], 20)])
@pytest.mark.parametrize("e", [0.03, 0.05])
def test_stiffness_is_the_derivative_of_the_force(mat, props, n_sdv, e):
    props = np.array(props + [0.0] * 8)
    start = np.zeros((8, n_sdv))

    def run(u):
        state = start.copy()
        K, f, err = element(X, u, mat, props, state, 0.0)[:3]
        assert err == 0
        return np.array(K), np.array(f), state

    u = _displacement(e)
    K, _, state = run(u)
    if n_sdv:
        assert state[:, 6].max() > 1e-3, "the element has to yield"
    K_fd, h = np.zeros((24, 24)), 1e-6
    for j in range(24):
        du = np.zeros(24)
        du[j] = h
        K_fd[:, j] = (run(u + du)[1] - run(u - du)[1]) / (2.0 * h)
    assert np.linalg.norm(K - K_fd) / np.linalg.norm(K_fd) < 1e-5


def test_force_is_the_f_bar_cauchy_stress_on_the_real_volume():
    """f_a = int sigma(F_bar) grad N_a dv: sigma = F_bar S F_bar^T / det F_bar, dv = det F dV
    (de Souza Neto et al. 1996). Independent NumPy evaluation, non-uniform volume change."""
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    u = np.array([[0, 0, 0], [0.08, 0.01, 0], [0.12, 0.09, -0.02], [-0.03, 0.15, 0.0],
                  [0.02, -0.01, 0.05], [0.1, 0.0, 0.12], [0.05, 0.08, 0.2], [0.0, 0.1, 0.07]], dtype=float)
    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)

    def grads(xi):
        dN = np.array([[s[k] * np.prod([1 + s[m] * xi[m] for m in range(3) if m != k]) / 8 for k in range(3)]
                       for s in signs])                    # (8, 3) d N / d xi
        J = X.T @ dN
        return dN @ np.linalg.inv(J), np.linalg.det(J)

    def deformation(xi):
        dNdX, detJ = grads(xi)
        return np.eye(3) + u.T @ dNdX, dNdX, detJ

    J0 = np.linalg.det(deformation(np.zeros(3))[0])
    f = np.zeros((8, 3))
    g = 1 / np.sqrt(3)
    for xi in signs * g:
        F, dNdX, detJ = deformation(xi)
        J = np.linalg.det(F)
        Fb = (J0 / J) ** (1 / 3) * F
        Eb = 0.5 * (Fb.T @ Fb - np.eye(3))
        S = lam * np.trace(Eb) * np.eye(3) + 2 * mu * Eb
        sigma = Fb @ S @ Fb.T / np.linalg.det(Fb)
        P = J * sigma @ np.linalg.inv(F).T
        f += dNdX @ P.T * detJ
    props = np.array([E, NU] + [0.0] * 8)
    f_el = np.array(element(X, u.ravel(), MAT_LINEAR_ELASTIC, props, np.zeros((8, 0)), 0.0)[1])
    assert abs(J0 - 1) > 0.05
    np.testing.assert_allclose(f_el, f.ravel(), rtol=0, atol=1e-9 * np.abs(f).max())
