"""*STEP, AMPLITUDE=STEP|RAMP: the variation of loads and BCs that have no amplitude of their own.

Without the parameter Abaqus ramps them over a *STATIC step and applies them at once in a *DYNAMIC
step; the parameter selects either variation for any procedure. Expected values are the linear-elastic
response at half the step (half for RAMP, full for STEP) and the rigid-body motion under a constant or
a linearly growing force.
"""
import warnings

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import read_inp
from dispsolver.model import Model

SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def deck(dim, step, procedure, history, density=1.0e-9):
    pts = SQUARE if dim == 2 else [p + (z,) for z in (0.0, 1.0) for p in SQUARE]
    nodes = "\n".join(f"{i}, " + ", ".join(map(str, p)) for i, p in enumerate(pts, 1))
    et = "CPE4" if dim == 2 else "C3D8"
    left = [i for i, p in enumerate(pts, 1) if p[0] == 0.0]
    right = [i for i, p in enumerate(pts, 1) if p[0] == 1.0]
    return f"""*NODE
{nodes}
*ELEMENT, TYPE={et}, ELSET=E
1, {", ".join(str(i) for i in range(1, len(pts) + 1))}
*NSET, NSET=L
{", ".join(map(str, left))}
*NSET, NSET=R
{", ".join(map(str, right))}
*NSET, NSET=ALLN
{", ".join(str(i) for i in range(1, len(pts) + 1))}
*SOLID SECTION, ELSET=E, MATERIAL=M
1.,
*MATERIAL, NAME=M
*ELASTIC
1000., 0.
*DENSITY
{density},
*AMPLITUDE, NAME=FLAT
0., 1., 1., 1.
*STEP, NAME=S1, NLGEOM=NO{step}
*{procedure}
0.25, 1., 1E-6, 0.25
{history}
*OUTPUT, FIELD, FREQUENCY=1
*NODE OUTPUT
U, RF
*END STEP
"""


def history_of(text, dim, name="S1"):
    """[(time, mean u1 of the right face, sum RF1 on the left face)] of a step."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_inp(text)
    solver, system = getattr(model, f"create_solver{dim}d")(name)
    odb = solver.solve_with_odb(step=model.steps[name], sys=system, verbose=False)
    pts = SQUARE * (1 if dim == 2 else 2)
    right = [i for i, p in enumerate(pts) if p[0] == 1.0]
    out = []
    for frame in odb.steps[name].frames:
        u = np.asarray(frame.fieldOutputs["U"].data)
        out.append((float(frame.frameValue), float(u[right, 0].mean())))
    return out


def at(rows, time):
    return next(v for t, v in rows if abs(t - time) < 1e-9)


def prescribed(dim):
    return f"*BOUNDARY\nL, 1, {dim}\nR, 1, 1, 0.01"


FORCE = {2: 0.5, 3: 0.25}   # per node: total force 1 on a unit area


def cload(dim, option=""):
    return f"*BOUNDARY\nL, 1, {dim}\n*CLOAD{option}\nR, 1, {FORCE[dim]}"


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("option, half", [("", 0.5), (", AMPLITUDE=RAMP", 0.5), (", AMPLITUDE=STEP", 1.0)])
@pytest.mark.parametrize("kind", ["boundary", "cload", "pressure"])
def test_static_step(dim, option, half, kind):
    body = {"boundary": prescribed(dim), "cload": cload(dim),
            "pressure": f"*BOUNDARY\nL, 1, {dim}\n*DLOAD\nE, P{2 if dim == 2 else 4}, -1."}[kind]
    full = 0.01 if kind == "boundary" else 1.0e-3      # F / (E A), nu = 0
    rows = history_of(deck(dim, option, "STATIC", body), dim)
    assert at(rows, 0.5) == pytest.approx(half * full, rel=1e-6)
    assert at(rows, 1.0) == pytest.approx(full, rel=1e-6)


def test_an_amplitude_of_the_load_itself_wins():
    rows = history_of(deck(2, ", AMPLITUDE=RAMP", "STATIC", cload(2, ", AMPLITUDE=FLAT")), 2)
    assert at(rows, 0.5) == pytest.approx(1.0e-3, rel=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("option, travel", [("", 1 / 2), (", AMPLITUDE=STEP", 1 / 2), (", AMPLITUDE=RAMP", 1 / 6)])
def test_dynamic_step_moves_a_free_body(dim, option, travel):
    """Unit mass, unit total force at t = 1: u = t^2/2 for a constant force, t^3/6 for a ramped one."""
    n = 4 if dim == 2 else 8
    text = deck(dim, option, "DYNAMIC", f"*CLOAD\nALLN, 1, {1.0 / n}", density=1.0)
    text = text.replace("0.25, 1., 1E-6, 0.25", "0.02, 1., 1E-6, 0.02")
    assert at(history_of(text, dim), 1.0) == pytest.approx(travel, rel=0.01)


def test_second_static_step_applies_the_change_at_once():
    text = deck(2, "", "STATIC", prescribed(2)) + """*STEP, NAME=S2, NLGEOM=NO, AMPLITUDE=STEP
*STATIC
0.25, 1., 1E-6, 0.25
*BOUNDARY
R, 1, 1, 0.03
*OUTPUT, FIELD, FREQUENCY=1
*NODE OUTPUT
U
*END STEP
"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_inp(text)
    assert (model.steps["S1"].amplitude, model.steps["S2"].amplitude) == (None, "STEP")
    assert at(history_of(text, 2, "S2"), 0.5) == pytest.approx(0.03, rel=1e-6)


def test_python_api():
    model = Model("T", dim=2)
    assert model.StaticStep("A", amplitude="step").amplitude == "STEP"
    assert model.StaticStep("B", previous="A").amplitude is None
    with pytest.raises(ValueError, match="amplitude"):
        model.StaticStep("C", previous="B", amplitude="SMOOTH")
