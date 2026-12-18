"""Tests for refusing unsupported analysis procedures and procedure-changing options (A2).

Reading (.inp -> Model via read_inp / _parse_source) MUST still succeed so corpus
statistics continue to work. Refusal happens when creating a solver or lowering a
step via a single validation gate, raising NotImplementedError with the procedure
name, step name, and deck line number.
"""

from __future__ import annotations

import warnings
import pytest

from dispsolver.io.abaqus_reader import (
    _parse_source,
    execute_inp,
    execute_inp_smoke,
    read_inp,
)
from dispsolver.model.model import Model
from dispsolver.model.step import Step
from dispsolver.model.step_plan import lower_step
from dispsolver.solver.step_executor import MultiStepExecutor


_DECK_2D = """*NODE, NSET=ALL
1, 0., 0.
2, 1., 0.
3, 1., 1.
4, 0., 1.
*NSET, NSET=BOT
1, 2
*NSET, NSET=TOP
3, 4
*ELEMENT, TYPE=CPE4, ELSET=E1
1, 1, 2, 3, 4
*SOLID SECTION, ELSET=E1, MATERIAL=M
1.0
*MATERIAL, NAME=M
*ELASTIC
4000., 0.3
*DENSITY
1.0e-9
*STEP, NAME=Step-1
{proc_block}
*BOUNDARY
BOT, 2, 2
ALL, 1, 1
TOP, 2, 2, 0.0001
*END STEP
"""

_DECK_3D = """*NODE, NSET=ALL
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*NSET, NSET=BOT
1, 2, 3, 4
*NSET, NSET=TOP
5, 6, 7, 8
*ELEMENT, TYPE=C3D8, ELSET=E1
1, 1, 2, 3, 4, 5, 6, 7, 8
*SOLID SECTION, ELSET=E1, MATERIAL=M
*MATERIAL, NAME=M
*ELASTIC
4000., 0.3
*DENSITY
1.0e-9
*STEP, NAME=Step-1
{proc_block}
*BOUNDARY
BOT, 1, 3, 0.0
TOP, 3, 3, 0.0001
*END STEP
"""


def _read_quiet(deck: str, dim: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _parse_source(deck, dim=dim, strict=True)


def _deck_line(deck: str, token: str) -> int:
    for idx, line in enumerate(deck.splitlines(), start=1):
        if token in line:
            return idx
    raise AssertionError(f"{token!r} not found in deck")


UNSUPPORTED_PROCS = [
    ("BUCKLE", "*BUCKLE\n1", "BUCKLE"),
    ("HEAT_TRANSFER", "*HEAT TRANSFER\n0.1, 1.0", "HEAT TRANSFER"),
    ("VISCO", "*VISCO, CETOL=1e-3\n0.1, 1.0", "VISCO"),
    ("FREQUENCY", "*FREQUENCY\n5", "FREQUENCY"),
    ("STEADY_STATE_DYNAMICS", "*STEADY STATE DYNAMICS\n10., 100.", "STEADY STATE DYNAMICS"),
    ("COUPLED_TEMP_DISP", "*COUPLED TEMPERATURE-DISPLACEMENT\n0.1, 1.0", "COUPLED TEMPERATURE"),
    ("GEOSTATIC", "*GEOSTATIC", "GEOSTATIC"),
    ("SOILS", "*SOILS\n0.1, 1.0", "SOILS"),
    ("MODAL_DYNAMIC", "*MODAL DYNAMIC\n0.1, 1.0", "MODAL DYNAMIC"),
    ("RANDOM_RESPONSE", "*RANDOM RESPONSE\n10., 100.", "RANDOM RESPONSE"),
    ("RESPONSE_SPECTRUM", "*RESPONSE SPECTRUM", "RESPONSE SPECTRUM"),
    ("COMPLEX_FREQUENCY", "*COMPLEX FREQUENCY\n5", "COMPLEX FREQUENCY"),
    ("MASS_DIFFUSION", "*MASS DIFFUSION\n0.1, 1.0", "MASS DIFFUSION"),
    ("DIRECT_CYCLIC", "*DIRECT CYCLIC\n0.1, 1.0", "DIRECT CYCLIC"),
    ("ANNEAL", "*ANNEAL", "ANNEAL"),
]

UNSUPPORTED_PROC_PARAMS = [
    ("STATIC_RIKS", "*STATIC, RIKS\n0.1, 1.0", "RIKS"),
    ("STATIC_ADIABATIC", "*STATIC, ADIABATIC\n0.1, 1.0", "ADIABATIC"),
    ("STATIC_LONG_TERM", "*STATIC, LONG TERM\n0.1, 1.0", "LONG TERM"),
    ("DYNAMIC_EXPLICIT", "*DYNAMIC, EXPLICIT\n0.1, 1.0", "EXPLICIT"),
    ("DYNAMIC_SUBSPACE", "*DYNAMIC, SUBSPACE\n0.1, 1.0", "SUBSPACE"),
    ("DYNAMIC_QUASI_STATIC", "*DYNAMIC, APPLICATION=QUASI-STATIC\n0.1, 1.0", "QUASI-STATIC"),
    ("DYNAMIC_BWE", "*DYNAMIC, TIME INTEGRATOR=BWE\n0.1, 1.0", "BWE"),
]


# ── 1. Reading still succeeds ────────────────────────────────────────────────

@pytest.mark.parametrize("case_id,proc_block,needle", UNSUPPORTED_PROCS + UNSUPPORTED_PROC_PARAMS)
def test_reading_unsupported_procedures_still_succeeds(case_id, proc_block, needle):
    deck = _DECK_2D.format(proc_block=proc_block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_inp(deck, dim=2)
    assert "Step-1" in model.steps


def test_reading_step_without_procedure_still_succeeds():
    deck = _DECK_2D.format(proc_block="")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_inp(deck, dim=2)
    assert "Step-1" in model.steps


# ── 2. Refusal on all solver creation and lowering paths ─────────────────────

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("case_id,proc_block,needle", UNSUPPORTED_PROCS + UNSUPPORTED_PROC_PARAMS)
def test_create_solver_refuses_unsupported_procedures_and_params(dim, case_id, proc_block, needle):
    template = _DECK_2D if dim == 2 else _DECK_3D
    deck = template.format(proc_block=proc_block)
    expected_line = _deck_line(deck, proc_block.splitlines()[0])
    _, model = _read_quiet(deck, dim=dim)

    for call in (
        lambda: model.create_solver("Step-1", dim=dim),
        lambda: model.create_solver(dim=dim),
        lambda: model.create_solver2d("Step-1") if dim == 2 else model.create_solver3d("Step-1"),
    ):
        with pytest.raises(NotImplementedError) as exc:
            call()
        msg = str(exc.value)
        assert "Step-1" in msg
        assert needle in msg.upper()
        assert str(expected_line) in msg


@pytest.mark.parametrize("dim", [2, 3])
def test_step_perturbation_refused_with_step_name_and_line(dim):
    template = _DECK_2D if dim == 2 else _DECK_3D
    deck = template.format(proc_block="*STATIC\n0.1, 1.0").replace("*STEP, NAME=Step-1", "*STEP, NAME=Step-1, PERTURBATION")
    expected_line = _deck_line(deck, "PERTURBATION")
    _, model = _read_quiet(deck, dim=dim)

    with pytest.raises(NotImplementedError) as exc:
        model.create_solver("Step-1", dim=dim)
    msg = str(exc.value)
    assert "Step-1" in msg
    assert "PERTURBATION" in msg.upper()
    assert str(expected_line) in msg


@pytest.mark.parametrize("dim", [2, 3])
def test_step_without_procedure_refused_with_step_name_and_line(dim):
    template = _DECK_2D if dim == 2 else _DECK_3D
    deck = template.format(proc_block="")
    expected_line = _deck_line(deck, "*STEP, NAME=Step-1")
    _, model = _read_quiet(deck, dim=dim)

    with pytest.raises(NotImplementedError) as exc:
        model.create_solver("Step-1", dim=dim)
    msg = str(exc.value)
    assert "Step-1" in msg
    assert str(expected_line) in msg


# ── 3. Multi-step, lower_step, execute_inp, execute_inp_smoke, direct solve ──

def test_multistep_valid_first_step_bad_second_step():
    deck = _DECK_2D.format(proc_block="*STATIC\n1.0, 1.0") + """
*STEP, NAME=Step-2
*BUCKLE
1
*END STEP
"""
    expected_line = _deck_line(deck, "*BUCKLE")
    _, model = _read_quiet(deck, dim=2)

    # Step-1 itself is valid when explicitly targeted
    sol, sy = model.create_solver2d("Step-1")
    assert sol.solve(model.steps["Step-1"], sys=sy, verbose=False)

    # Whole-model create_solver() or targeting Step-2 refuses Step-2
    for fn in (
        lambda: model.create_solver(dim=2),
        lambda: model.create_solver2d("Step-2"),
        lambda: lower_step(model.steps["Step-2"], sy, sol.mesh, 2, True),
    ):
        with pytest.raises(NotImplementedError) as exc:
            fn()
        msg = str(exc.value)
        assert "Step-2" in msg
        assert "BUCKLE" in msg.upper()
        assert str(expected_line) in msg

    # MultiStepExecutor refuses before/during Step-2
    exe = MultiStepExecutor(model, verbose=False, dim=2)
    with pytest.raises(NotImplementedError) as exc:
        exe.initialize_solver()
    assert "Step-2" in str(exc.value)

    # Even if solver was built from Step-1, execute_step on Step-2 refuses via lower_step
    exe2 = MultiStepExecutor(model, verbose=False, dim=2)
    exe2.initialize_solver(solver_factory=lambda: model.create_solver2d("Step-1"))
    assert exe2.execute_step(model.steps["Step-1"]) is True
    with pytest.raises(NotImplementedError) as exc2:
        exe2.execute_step(model.steps["Step-2"])
    assert "Step-2" in str(exc2.value)
    assert "BUCKLE" in str(exc2.value).upper()
    assert str(expected_line) in str(exc2.value)


@pytest.mark.parametrize("runner", ["execute_inp", "execute_inp_smoke"])
def test_execute_inp_runners_refuse_non_strict_unsupported_procedure(runner):
    deck = _DECK_2D.format(proc_block="*STATIC, RIKS\n0.1, 1.0")
    fn = execute_inp if runner == "execute_inp" else execute_inp_smoke
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError) as exc:
            fn(deck, dim=2, verbose=False, strict=False)
    assert "Step-1" in str(exc.value)
    assert "RIKS" in str(exc.value).upper()


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("bad_proc", ["BUCKLE", ""])
def test_direct_solver_solve_and_solve_with_odb_refuse_bad_python_step(dim, bad_proc):
    template = _DECK_2D if dim == 2 else _DECK_3D
    deck = template.format(proc_block="*STATIC\n1.0, 1.0")
    _, model = _read_quiet(deck, dim=dim)
    solver, sysm = model.create_solver("Step-1", dim=dim)
    bad_step = Step(name="BadPyStep", procedure=bad_proc, time_period=1.0, dt_init=1.0, dt_max=1.0)
    with pytest.raises(NotImplementedError) as exc:
        solver.solve(step=bad_step, sys=sysm, verbose=False)
    assert "BadPyStep" in str(exc.value)
    with pytest.raises(NotImplementedError) as exc2:
        solver.solve_with_odb(step=bad_step, sys=sysm, verbose=False)
    assert "BadPyStep" in str(exc2.value)


# ── 4. Valid procedures and non-result-changing controls still work ──────────

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    "step_hdr,proc_block",
    [
        ("*STEP, NAME=Step-1", "*STATIC\n0.5, 1.0"),
        ("*STEP, NAME=Step-1", "*STATIC, STABILIZE\n0.5, 1.0"),
        ("*STEP, NAME=Step-1, INC=50, UNSYMM=YES, EXTRAPOLATION=LINEAR, CONVERT SDI=YES", "*STATIC, DIRECT\n0.5, 1.0"),
        ("*STEP, NAME=Step-1", "*DYNAMIC\n0.5, 1.0"),
        ("*STEP, NAME=Step-1", "*DYNAMIC, HAFTOL=0.1, NOHAF, IMPACT=NO\n0.5, 1.0"),
    ],
)
def test_supported_procedures_and_control_params_solve_cleanly(dim, step_hdr, proc_block):
    template = _DECK_2D if dim == 2 else _DECK_3D
    deck = template.format(proc_block=proc_block).replace("*STEP, NAME=Step-1", step_hdr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = execute_inp(deck, dim=dim, verbose=False, strict=True)
    assert res["converged"] is True
    assert res["increments"] >= 1


def test_python_api_step_defaults_to_static_and_solves():
    m = Model("PyStatic", dim=2)
    p = m.Part("P", dim=2)
    for nid, xy in enumerate([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], start=1):
        p.add_node(nid, xy)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    p.create_set("ALL", elements=[1])
    p.SectionAssignment(region="ALL", sectionName="S")
    m.Material("M").Elastic(E=1000.0, nu=0.3)
    m.SolidSection("S", material="M", thickness=1.0)
    p.create_set("BOT", nodes=[1, 2])
    p.create_set("TOP", nodes=[3, 4])
    m.root_assembly.Instance("I", p)
    st = m.Step("S1", time_period=1.0, dt_init=1.0, dt_max=1.0)
    m.DisplacementBC("fix", createStepName="S1", region="I.BOT", u1=0.0, u2=0.0)
    m.DisplacementBC("pull", createStepName="S1", region="I.TOP", u2=0.01)
    sol, sy = m.create_solver2d("S1")
    assert sol.solve(st, sys=sy, verbose=False) is True
