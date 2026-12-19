"""The stress output of the quadratic and tetrahedral solids uses the plastic history of the integration points.

Every node follows a uniform deformation that is loaded past yield and then partly removed, so the stress depends on the
history.  For a uniform stress, sigma = (sum of f_n x_n) / V follows from the nodal forces alone."""
import numpy as np
import pytest

from dispsolver.output.recovery3d import recover_3d_fields
from tests.test_element_material_guards import HEX, HEX20, TET, TET10, model_of

H = 0.02 * np.array([[1.0, 0.3, 0.7], [0.1, -0.3, 0.2], [0.1, 0.3, -0.4]])


def hardening(mat):
    mat.Elastic(E=4000.0, nu=0.3)
    mat.Plastic(table=[(40.0, 0.0), (60.0, 0.1)])


@pytest.mark.parametrize("nlgeom", [False, True])
@pytest.mark.parametrize("element, X", [("C3D8", HEX), ("C3D4", TET), ("C3D10", TET10), ("C3D10M", TET10), ("C3D20", HEX20),
                                        ("C3D20R", HEX20)])
def test_the_output_is_the_stress_of_the_nodal_forces_after_unloading(element, X, nlgeom):
    solver, _system, _step = model_of(element, X, hardening, nlgeom)
    angle = 0.6 if nlgeom else 0.0
    R = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    for load in (0.5, 1.0, 0.8):
        F = R @ (np.eye(3) + load * H)
        for i, x in enumerate(X):
            for d in range(3):
                solver.fix_dof(i + 1, d, float((F @ x - x)[d]))
        converged, _ = solver.solve_step(dt=1.0)
        assert converged
    force = solver.assemble_system(solver.u, dt=1.0)[1].reshape(-1, 3)
    volume = (1 / 6 if len(X) in (4, 10) else np.ptp(X, axis=0).prod()) * (np.linalg.det(F) if nlgeom else 1.0)
    stress = force.T @ (X @ F.T if nlgeom else X) / volume
    S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)[0]
    assert np.abs(S).max() > 10.0
    np.testing.assert_allclose(S, [stress[ij] for ij in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))],
                               atol=(3e-2 if nlgeom else 1e-6) * np.abs(stress).max())
