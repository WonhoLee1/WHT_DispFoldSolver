"""Element-internal equilibrium of the incompatible-mode elements (CPE4I, CPE4IH, C3D8I, C3D8IH).

Their internal parameters are solved inside the element from zero. Without a line search that iteration overshoots
once the material has yielded and Kaa turns singular. The state below (one 2 x 1 element, J2, about 2-4 % strain,
virgin history) is one where it did.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from dispsolver.element2d import cpe4i_numba, cpe4ih_numba
from dispsolver.element3d import c3d8_eas_tl_numba, c3d8ih_numba
from dispsolver.material3d.numba_materials import MAT_J2_PLASTICITY
from dispsolver.output import recovery3d

X2 = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
U2 = np.array([0.00675, 0.00135, -0.00675, 0.00135, 0.02025, -0.00135, -0.02025, -0.00135])
X3 = np.array([[x, y, z] for z in (0.0, 1.0) for x, y in X2])
U3 = np.array([[ux, uy, 0.0] for _ in (0, 1) for ux, uy in U2.reshape(4, 2)]).ravel()
DT = 0.05

# name: (module, function, coordinates, displacement, gauss points, returns K first)
KERNELS = {
    "CPE4I": (cpe4i_numba, "compute_cpe4i_element_numba", X2, U2, 4, False),
    "CPE4IH": (cpe4ih_numba, "compute_cpe4ih_element_numba", X2, U2, 4, False),
    "C3D8I": (c3d8_eas_tl_numba, "_compute_c3d8_eas_tl_element_umat_numba", X3, U3, 8, True),
    "C3D8IH": (c3d8ih_numba, "compute_c3d8ih_element_numba", X3, U3, 8, False),
}


def _props():
    p = np.zeros(64)
    p[:4] = 4000.0, 0.3, 40.0, 400.0          # E, nu, yield stress, hardening modulus
    return p


def _evaluate(name, u, function=None):
    module, fname, x, _, ngp, k_first = KERNELS[name]
    fn = function or getattr(module, fname)
    out = fn(np.ascontiguousarray(x), np.ascontiguousarray(u), MAT_J2_PLASTICITY, _props(),
             np.zeros((ngp, 13)), DT)
    f, K = (out[1], out[0]) if k_first else (out[0], out[1])
    return np.array(f), np.array(K), out[2]


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("name", list(KERNELS))
def test_plastic_state_converges_with_a_consistent_tangent(name, scale):
    """The condensed tangent is the derivative of the force only at the converged internal parameters."""
    u = scale * KERNELS[name][3]
    f, K, err = _evaluate(name, u)
    assert err == 0
    h = 1e-7
    fd = np.zeros_like(K)
    for i in range(u.size):
        d = np.zeros(u.size)
        d[i] = h
        fd[:, i] = (_evaluate(name, u + d)[0] - _evaluate(name, u - d)[0]) / (2.0 * h)
    assert np.abs(K - fd).max() <= 1e-6 * np.abs(K).max()


@pytest.mark.parametrize("name", ["CPE4I", "C3D8I"])
def test_missing_equilibrium_is_reported(name, monkeypatch):
    """A stress that no internal parameters can balance must raise the error flag, not pass as a result."""
    module, fname, _, u, ngp, _ = KERNELS[name]
    size = 3 if name == "CPE4I" else 6
    calls = [0]

    def unbalanced(mat_type, props, sdv, *args):
        stress = np.zeros(size)
        if calls[0] % ngp == 0:                 # the first Gauss point only, whatever the strain
            stress[0] = 100.0
        calls[0] += 1
        return stress, np.eye(size) * 1000.0, sdv, 0

    monkeypatch.setattr(module, "material_dispatch_2d" if name == "CPE4I" else "material_dispatch_3d", unbalanced)
    _, _, err = _evaluate(name, u, function=getattr(module, fname).py_func)
    assert err != 0


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_c3d8ih_stress_recovery_agrees_with_the_element(scale, monkeypatch):
    """The recovery solves the internal parameters again, so it needs the same line search as the element."""
    real = c3d8ih_numba.material_dispatch_3d
    seen = []

    def record(*args):
        out = real(*args)
        seen.append(np.array(out[0]))
        return out

    monkeypatch.setattr(c3d8ih_numba, "material_dispatch_3d", record)
    monkeypatch.setattr(c3d8ih_numba, "compute_c3d8ih_nonlinear_numba",
                        c3d8ih_numba.compute_c3d8ih_nonlinear_numba.py_func)
    _, _, err = _evaluate("C3D8IH", scale * U3, function=c3d8ih_numba.compute_c3d8ih_element_numba.py_func)
    assert err == 0
    element = np.mean(seen[-8:], axis=0)[:3]                    # the converged Gauss points (equal volumes)

    el = SimpleNamespace(node_ids=list(range(8)))
    mesh = SimpleNamespace(nodes={i: SimpleNamespace(x=x, y=y, z=z) for i, (x, y, z) in enumerate(X3)})
    stress = recovery3d._recover_ih3d(el, 0, scale * U3, mesh, {i: i for i in range(8)},
                                      np.array([MAT_J2_PLASTICITY]), _props()[None, :], np.zeros((1, 8, 13)),
                                      19, False, None)[0]
    assert stress is not None
    normal = np.asarray(stress)[:3]
    np.testing.assert_allclose(normal - normal.mean(), element - element.mean(), rtol=1e-8)
