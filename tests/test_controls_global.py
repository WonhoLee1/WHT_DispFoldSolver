"""*CONTROLS ahead of the first *STEP: the starting values of every step, 2D and 3D."""
import pytest

from dispsolver.model.control import SolutionControl
from tests.test_step_controls import _model, _solver

FIELD = "*CONTROLS, PARAMETERS=FIELD"
TIME = "*CONTROLS, PARAMETERS=TIME INCREMENTATION"
AUG = ", , , , , , , , , , , , %d"


@pytest.mark.parametrize("dim", [2, 3])
def test_global_field_controls_reach_every_step(tmp_path, dim):
    model = _model(tmp_path, dim, [("", [], 0.01), ("", [], 0.02)], head=[FIELD, "0.5, 1.0"])
    solver, run = _solver(model, dim)
    for name in ("S1", "S2"):
        run(name)
        assert solver.solution_controls.field.R_n == 0.5


@pytest.mark.parametrize("dim", [2, 3])
def test_step_controls_start_from_the_global_ones(tmp_path, dim):
    model = _model(tmp_path, dim, [("", [TIME, AUG % 9], 0.01), ("", [], 0.02), ("", ["*CONTROLS, RESET"], 0.03)],
                   head=[TIME, AUG % 7, FIELD, "0.5, 1.0"])
    solver, run = _solver(model, dim)
    for name, expected in (("S1", (9, 0.5)), ("S2", (9, 0.5)), ("S3", (50, 0.005))):
        run(name)
        assert (solver._max_augmentations, solver.solution_controls.field.R_n) == expected


@pytest.mark.parametrize("dim", [2, 3])
def test_controls_set_from_python_are_kept(tmp_path, dim):
    model = _model(tmp_path, dim, [("", [], 0.01)], head=[FIELD, "0.5, 1.0"])
    solver, run = _solver(model, dim)
    solver.solution_controls = SolutionControl()
    solver.solution_controls.setValues(R_n=0.03)
    run("S1")
    assert solver.solution_controls.field.R_n == 0.03
