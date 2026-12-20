"""*STEP, EXTRAPOLATION= and *CONTROLS over several steps, in the 2D and the 3D solver."""
import contextlib
import io
import warnings

import numpy as np
import pytest

from tests.test_p2_1_extrapolation import _parse_source

NODES = {2: ["1, 0., 0.", "2, 1., 0.", "3, 1., 1.", "4, 0., 1."],
         3: ["1, 0., 0., 0.", "2, 1., 0., 0.", "3, 1., 1., 0.", "4, 0., 1., 0.",
             "5, 0., 0., 1.", "6, 1., 0., 1.", "7, 1., 1., 1.", "8, 0., 1., 1."]}


def _model(tmp_path, dim, steps, static="*STATIC", head=()):
    """steps: (STEP parameters, *CONTROLS lines, shear displacement of the top)"""
    fixed, moved = ((1, 2), (3, 4)) if dim == 2 else ((1, 2, 5, 6), (3, 4, 7, 8))
    lines = ["*PART, NAME=P", "*NODE", *NODES[dim], "*ELEMENT, TYPE=%s, ELSET=E" % ("CPE4" if dim == 2 else "C3D8"),
             "1, " + ", ".join(str(i + 1) for i in range(len(NODES[dim]))), "*SOLID SECTION, ELSET=E, MATERIAL=M",
             "1.0," if dim == 2 else ",", "*END PART", "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=I, PART=P", "*END INSTANCE",
             "*NSET, NSET=FIX, INSTANCE=I", ", ".join(map(str, fixed)), "*NSET, NSET=TOP, INSTANCE=I",
             ", ".join(map(str, moved)), "*END ASSEMBLY", "*MATERIAL, NAME=M", "*ELASTIC", "1000., 0.3",
             "*BOUNDARY", "FIX, 1, %d" % dim]
    lines += list(head)                                 # ahead of the first *STEP
    for i, (params, controls, shear) in enumerate(steps, 1):
        lines += ["*STEP, NAME=S%d, NLGEOM=YES%s" % (i, params), static, "0.1, 1.0, 1e-6, 0.1", *controls,
                  "*BOUNDARY", "TOP, 1, 1, %g" % shear, "*END STEP"]
    path = tmp_path / "deck.inp"
    path.write_text("\n".join(lines) + "\n")
    return _parse_source(str(path), dim=dim, strict=True)[1]


def _solver(model, dim):
    solver, system = getattr(model, "create_solver%dd" % dim)(step_name="S1")
    solver.line_search_iters = None                     # whatever the environment variable of A/B runs says

    def run(name):
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert solver.solve(step=model.steps[name], sys=system)
    return solver, run


LS = "*CONTROLS, PARAMETERS=LINE SEARCH"


@pytest.mark.parametrize("later, expected", [([], 0), ([LS, "3,"], 3), (["*CONTROLS, RESET"], None),
                                             (["*CONTROLS, PARAMETERS=FIELD", "0.01,"], 0)])
def test_controls_stay_in_effect_until_changed_or_reset(tmp_path, later, expected):
    model = _model(tmp_path, 2, [("", [LS, "0,"], 0.1), ("", later, 0.2)])
    solver, run = _solver(model, 2)
    run("S1")
    assert solver.line_search_iters == 0
    run("S2")
    assert solver.line_search_iters == expected


@pytest.mark.parametrize("dim", [2, 3])
def test_field_tolerance_of_a_later_step_is_used(tmp_path, dim):
    model = _model(tmp_path, dim, [("", [], 0.1), ("", ["*CONTROLS, PARAMETERS=FIELD", "0.02,"], 0.2), ("", [], 0.3)])
    solver, run = _solver(model, dim)
    seen = []
    for name in ("S1", "S2", "S3"):
        run(name)
        seen.append(solver.solution_controls.field.R_n)
    assert seen == [0.005, 0.02, 0.02]


@pytest.mark.parametrize("dim", [2, 3])
def test_extrapolation_belongs_to_its_step_and_python_fills_the_gap(tmp_path, dim):
    model = _model(tmp_path, dim, [(", EXTRAPOLATION=NO", [], 0.1), ("", [], 0.2)])
    solver, run = _solver(model, dim)
    solver.extrapolation = "PARABOLIC"
    run("S1")
    assert solver.extrapolation == "NO"
    run("S2")
    assert solver.extrapolation == "PARABOLIC"


def test_3d_solver_extrapolates(tmp_path):
    def final(mode, controls=()):
        model = _model(tmp_path, 3, [(", EXTRAPOLATION=%s" % mode, controls, 0.5)])
        solver, run = _solver(model, 3)
        run("S1")
        return solver.u.copy(), solver.last_solve_stats["iterations"]
    exact, _ = final("NO", ["*CONTROLS, PARAMETERS=FIELD", "1e-9, 1e-9, , , 1e-9, 1e-9"])
    u, iterations = final("NO")
    error = np.abs(u - exact).max()
    for mode in ("LINEAR", "PARABOLIC"):
        u, n = final(mode)
        assert np.abs(u - exact).max() < 0.5 * error and n < iterations


def test_3d_line_search_follows_the_deck(tmp_path):
    """N^ls = 0 takes the Newton step with one residual evaluation, N^ls = n tries at most n lengths."""
    trials = {}
    for n_ls in (0, 3):
        model = _model(tmp_path, 3, [("", [LS, f"{n_ls},"], 0.1)])
        solver, run = _solver(model, 3)
        solver._begin_step_controls(model.steps["S1"])
        free = np.ones(solver.num_dofs, dtype=bool)
        diag = []
        rng = np.random.default_rng(1)
        solver._line_search(solver.u.copy(), 1e-3 * rng.standard_normal(solver.num_dofs), np.zeros(solver.num_dofs),
                            free, 0.0, 0.0, 1.0, n_trials=8, prescribed_at_partial_step="target", diag=diag)
        trials[n_ls] = [s for s, _ in diag]
    assert trials == {0: [1.0], 3: [1.0, 0.5, 0.25]}


@pytest.mark.parametrize("dim", [2, 3])
def test_viscous_force_is_that_of_the_whole_increment(tmp_path, dim):
    """*STATIC, STABILIZE: c M (u - u_n) / dt, with u_n the converged state and not the extrapolated estimate."""
    tight = ["*CONTROLS, PARAMETERS=FIELD", "1e-9, 1e-9, , , 1e-9, 1e-9"]
    final = {}
    for mode, static in (("NO", "*STATIC"), ("NO", "*STATIC, STABILIZE, FACTOR=1.e9"), ("LINEAR", "*STATIC, STABILIZE, FACTOR=1.e9")):
        model = _model(tmp_path, dim, [(", EXTRAPOLATION=%s" % mode, tight, 0.3)], static)
        solver, run = _solver(model, dim)
        run("S1")
        final[mode, static] = solver.u.copy()
    plain, reference, extrapolated = final.values()
    viscous = np.abs(reference - plain).max()
    assert viscous > 1e-4
    assert np.abs(extrapolated - reference).max() < 1e-3 * viscous
