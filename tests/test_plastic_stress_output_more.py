"""3D/2D solid elements: stress output vs nodal-force mean after load-unload.

One element under a homogeneous deformation loaded past yield and then partly
removed, so the stress depends on the plastic history.  For a uniform stress,
sigma = (1/V) sum f_a x_a follows from the nodal forces alone.

Extension of test_plastic_stress_output_3d.py to more elements:
  3D: C3D8I, C3D8R, C3D8H, C3D8IH, C3D6
  2D: CPE4, CPE4I, CPE4R, CPE4H, CPE3, CPE6, CPE6M, CPE8, CPE8R, CPS4 (thickness 1)
Each: NLGEOM=NO and YES.
"""
import numpy as np
import pytest

from dispsolver.output.recovery2d import recover_2d_fields
from dispsolver.output.recovery3d import recover_3d_fields
from tests.test_element_material_guards import (
    HEX, HEX20, TET, TET10, WEDGE, QUAD, TRI, TRI6, QUAD8, model_of,
)

H = 0.02 * np.array([[1.0, 0.3, 0.7], [0.1, -0.3, 0.2], [0.1, 0.3, -0.4]])
H2 = H[:2, :2]


def hardening(mat):
    mat.Elastic(E=4000.0, nu=0.3)
    mat.Plastic(table=[(40.0, 0.0), (60.0, 0.1)])


def polygon_area(X):
    x = X[:, 0]
    y = X[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ref_volume(X, dim):
    if dim == 3:
        n = len(X)
        if n in (4, 10):
            return 1.0 / 6.0
        if n == 6:  # wedge: unit right prism over unit right triangle
            return 0.5
        return float(np.ptp(X, axis=0).prod())
    return polygon_area(X[:3] if len(X) in (3, 6) else X[:4])  # corner nodes, thickness 1


# NLGEOM=NO runs a finite-strain kernel for these (the solver warns): their force balances on the deformed shape
NO_SMALL_STRAIN_KERNEL = ("C3D8I", "C3D8R")
COMP3 = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
COMP2 = ((0, 0), (1, 1), (0, 1))      # in-plane nodal forces say nothing about S33


@pytest.mark.parametrize("nlgeom", [False, True])
@pytest.mark.parametrize(
    "element, X, dim",
    [
        # 3D solids
        ("C3D8I", HEX, 3),
        ("C3D8R", HEX, 3),
        ("C3D8H", HEX, 3),
        ("C3D8IH", HEX, 3),
        ("C3D6", WEDGE, 3),
        # 2D plane strain (thickness 1)
        ("CPE4", QUAD, 2),
        ("CPE4I", QUAD, 2),
        ("CPE4R", QUAD, 2),
        ("CPE4H", QUAD, 2),
        ("CPE3", TRI, 2),
        ("CPE6", TRI6, 2),
        ("CPE6M", TRI6, 2),
        ("CPE8", QUAD8, 2),
        ("CPE8R", QUAD8, 2),
        ("CPS4", QUAD, 2),
    ],
)
def test_the_output_is_the_stress_of_the_nodal_forces_after_unloading(
    element, X, dim, nlgeom
):
    try:
        solver, _system, _step = model_of(element, X, hardening, nlgeom)
    except NotImplementedError as exc:
        pytest.skip(
            f"{element} NLGEOM={'YES' if nlgeom else 'NO'}: "
            f"rejected by kernel ({exc})"
        )

    angle = 0.6 if nlgeom else 0.0
    c, s = np.cos(angle), np.sin(angle)
    R = np.eye(3)
    R[:2, :2] = [[c, -s], [s, c]]
    for load in (0.5, 1.0, 0.8):
        F3 = R @ (np.eye(3) + load * H)
        Fd = F3[:dim, :dim]
        for i, x in enumerate(X):
            for d in range(dim):
                solver.fix_dof(i + 1, d, float((Fd @ x - x)[d]))
        converged, _ = solver.solve_step(dt=1.0)
        assert converged, f"{element} NLGEOM={'YES' if nlgeom else 'NO'} load={load} did not converge"

    deformed = nlgeom or element in NO_SMALL_STRAIN_KERNEL
    detF = float(np.linalg.det(F3[:dim, :dim])) if deformed else 1.0
    vol = ref_volume(X, dim) * detF
    X_def = X @ Fd.T if deformed else X
    force = solver.assemble_system(solver.u, dt=1.0)[1].reshape(-1, dim)
    stress = force.T @ X_def / vol

    if dim == 3:
        S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)[0]
        comps = COMP3
    else:
        S = np.asarray(recover_2d_fields(solver, ["S"])["S"].data)[0][[0, 1, 3]]
        comps = COMP2
    assert np.abs(S).max() > 10.0
    np.testing.assert_allclose(
        S,
        [stress[ij] for ij in comps],
        atol=(3e-2 if nlgeom else 1e-6) * np.abs(stress).max(),
    )
