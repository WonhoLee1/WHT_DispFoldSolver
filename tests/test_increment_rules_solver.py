"""The increment rules in the 2D and 3D step drivers."""
import contextlib
import io
import warnings

import numpy as np
import pytest

import dispsolver.solver2d.dynamic2d as dynamic2d
import dispsolver.solver3d.dynamic3d as dynamic3d
from tests.test_p2_1_extrapolation import _parse_source
from tests.test_step_controls import NODES

NEWTON = {2: "_solve_step_newton", 3: "_solve_step_with_hooks_newton"}


def _build(tmp_path, dim, controls=()):
    fixed, moved = ((1, 2), (3, 4)) if dim == 2 else ((1, 2, 5, 6), (3, 4, 7, 8))
    lines = ["*PART, NAME=P", "*NODE", *NODES[dim], "*ELEMENT, TYPE=%s, ELSET=E" % ("CPE4" if dim == 2 else "C3D8"),
             "1, " + ", ".join(str(i + 1) for i in range(len(NODES[dim]))), "*SOLID SECTION, ELSET=E, MATERIAL=M",
             "1.0," if dim == 2 else ",", "*END PART", "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=I, PART=P", "*END INSTANCE",
             "*NSET, NSET=FIX, INSTANCE=I", ", ".join(map(str, fixed)), "*NSET, NSET=TOP, INSTANCE=I",
             ", ".join(map(str, moved)), "*END ASSEMBLY", "*MATERIAL, NAME=M", "*ELASTIC", "1000., 0.3",
             "*BOUNDARY", "FIX, 1, %d" % dim, "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "0.1, 1.0, 1e-5, 1.0",
             *controls, "*BOUNDARY", "TOP, 1, 1, 0.01", "*END STEP"]
    path = tmp_path / "deck.inp"
    path.write_text("\n".join(lines) + "\n")
    model = _parse_source(str(path), dim=dim, strict=True)[1]
    solver, system = getattr(model, "create_solver%dd" % dim)(step_name="S1")

    def run():
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solver.solve(step=model.steps["S1"], sys=system)
    return solver, run


def _spy(solver, dim, fail):
    """Record the increment of every Newton call; ``fail(k)`` makes call k report divergence."""
    real = getattr(solver, NEWTON[dim])
    tried = []

    def newton(*args, **kwargs):
        tried.append(float(kwargs["dt"] if "dt" in kwargs else args[0]))
        if fail(len(tried) - 1):
            solver._fail_reason = "diverged"
            return False, 1
        return real(*args, **kwargs)
    setattr(solver, NEWTON[dim], newton)
    return tried


@pytest.mark.parametrize("dim", [2, 3])
def test_quick_increments_grow_by_one_and_a_half(tmp_path, dim):
    solver, run = _build(tmp_path, dim)
    tried = _spy(solver, dim, lambda k: False)
    assert run()
    assert tried == pytest.approx([0.1, 0.1, 0.15, 0.225, 0.3375, 0.0875])


@pytest.mark.parametrize("dim", [2, 3])
def test_a_diverging_increment_is_quartered(tmp_path, dim):
    solver, run = _build(tmp_path, dim)
    tried = _spy(solver, dim, lambda k: k == 0)
    assert run()
    assert tried[:3] == pytest.approx([0.1, 0.025, 0.025])


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("controls, attempts",
                         [((), 5), (("*CONTROLS, PARAMETERS=TIME INCREMENTATION", ", , , , , , , 2"), 2)])
def test_the_step_stops_after_i_a_attempts(tmp_path, dim, controls, attempts):
    solver, run = _build(tmp_path, dim, controls)
    tried = _spy(solver, dim, lambda k: True)
    assert not run()
    assert len(tried) == attempts


@pytest.mark.parametrize("dim, module", [(2, dynamic2d), (3, dynamic3d)])
def test_solve_step_alone_has_no_increment_checks(tmp_path, monkeypatch, dim, module):
    def forbidden(rules):
        raise AssertionError("solve_step has no time increment to manage")
    monkeypatch.setattr(module, "IterationMonitor", forbidden)
    solver, _ = _build(tmp_path, dim)
    with contextlib.redirect_stdout(io.StringIO()):
        assert solver.solve_step(dt=0.1)[0]
