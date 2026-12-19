"""2D co-rotational quads with an initial stress: the tangent is the derivative of the force, and the force turns
with the element."""
import numpy as np
import pytest

from dispsolver.element2d import cr_wrapper_2d as cr
from dispsolver.element2d.cpe4_cr_numba import compute_cpe4_cr_element_numba

X = np.array([[0.0, 0.0], [2.0, 0.2], [2.2, 1.3], [-0.1, 1.0]])
S0 = np.array([30.0, -12.0, 6.0, 9.0])  # 11 22 33 12
ELEMENTS = {"CPE4": compute_cpe4_cr_element_numba, "CPE4I": cr.compute_cpe4i_cr_element_numba,
            "CPE4H": cr.compute_cpe4h_cr_element_numba, "CPE4R": cr.compute_cpe4r_cr_element_numba,
            "CPE4IH": cr.compute_cpe4ih_cr_element_numba}


def call(element, u, s0=S0):
    props = np.zeros(64)
    props[:2] = 1000.0, 0.3
    controls = np.zeros(8)
    f, K, err = ELEMENTS[element](X, np.asarray(u, float), 0, props, np.zeros((4, 16)), 1.0, controls, s0)
    assert not err
    return f.copy(), K.copy()


def rotated(angle, dx=0.0):
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    return R, ((X + dx) @ R.T - X).ravel()


@pytest.mark.parametrize("element", ELEMENTS)
def test_tangent_is_the_derivative_of_the_force(element):
    _, u = rotated(0.7, 0.02 * np.random.default_rng(1).normal(size=X.shape))
    K = call(element, u)[1]
    h = 1e-6
    fd = np.array([(call(element, u + h * e)[0] - call(element, u - h * e)[0]) / (2 * h) for e in np.eye(8)]).T
    np.testing.assert_allclose(K, fd, atol=1e-6 * np.abs(K).max())


@pytest.mark.parametrize("element", ELEMENTS)
def test_force_of_the_initial_stress_turns_with_the_element(element):
    f0 = call(element, np.zeros(8))[0]
    grad = np.zeros((4, 2))  # int dN/dX dV0 at 2 x 2 points, independent of the element code
    for a in (-1, 1):
        for b in (-1, 1):
            xi, eta = a / 3 ** 0.5, b / 3 ** 0.5
            dN = 0.25 * np.array([[-(1 - eta), -(1 - xi)], [1 - eta, -(1 + xi)], [1 + eta, 1 + xi], [-(1 + eta), 1 - xi]])
            J = X.T @ dN
            grad += dN @ np.linalg.inv(J) * np.linalg.det(J)
    exact = grad @ np.array([[S0[0], S0[3]], [S0[3], S0[1]]])
    np.testing.assert_allclose(f0.reshape(4, 2), exact, atol=1e-10)
    R, u = rotated(1.1)
    np.testing.assert_allclose(call(element, u)[0].reshape(4, 2), exact @ R.T, atol=1e-9)


@pytest.mark.parametrize("element", ["CPE4R", "CPS4R"])
@pytest.mark.parametrize("hourglass", [0.0, 1.0], ids=["ENHANCED", "STIFFNESS"])
def test_hourglass_tangent_of_the_reduced_quads_at_large_deformation(element, hourglass):
    from dispsolver.element2d.cpe4r_numba import compute_cpe4r_element_numba
    from dispsolver.element2d.cps4r_numba import compute_cps4r_element_numba
    compute = {"CPE4R": compute_cpe4r_element_numba, "CPS4R": compute_cps4r_element_numba}[element]
    props, controls = np.zeros(64), np.zeros(8)
    props[:2], controls[5] = (1000.0, 0.3), hourglass

    def run(u):
        f, K, err = compute(X, u, 0, props, np.zeros((4, 16)), 1.0, controls)
        assert not err
        return f.copy(), K.copy()

    _, u = rotated(0.5, 0.15 * np.random.default_rng(2).normal(size=X.shape))
    K, h = run(u)[1], 1e-6
    fd = np.array([(run(u + h * e)[0] - run(u - h * e)[0]) / (2 * h) for e in np.eye(8)]).T
    np.testing.assert_allclose(K, fd, atol=1e-6 * np.abs(K).max())
