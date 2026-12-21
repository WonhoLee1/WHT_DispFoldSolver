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
