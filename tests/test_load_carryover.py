"""Loads without an amplitude start a static step from the value they had at the end of the previous one.

Abaqus ramps such a load from its value at the end of the previous step to the magnitude of the new
step: an unchanged load stays constant, a redefined one goes from the old to the new magnitude and a
removed one goes to zero.  Expected values are the linear response u = F(t) / (E A) of a unit cube
(nu = 0) and, for a follower pressure, the continuity of the external force across the step boundary.
"""
import warnings

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import read_inp
from tests.test_step_amplitude import FORCE, at, deck, history_of

UNIT = 1.0e-3          # u1 under a total force 1


def second(body, option="", procedure="STATIC"):
    return f"""*STEP, NAME=S2, NLGEOM=NO{option}
*{procedure}
0.25, 1., 1E-6, 0.25
{body}
*OUTPUT, FIELD, FREQUENCY=1
*NODE OUTPUT
U
*END STEP
"""


def load(kind, dim, size, option=""):
    if kind == "cload":
        return f"*CLOAD{option}\nR, 1, {size * FORCE[dim]}"
    if kind == "pressure":
        return f"*DLOAD{option}\nE, P{2 if dim == 2 else 4}, {-size}"
    return f"*DLOAD{option}\nE, BX, {2.0 * size}"          # uniform body force 2: u(end) = f L^2 / (2 E)


def first(kind, dim, option="", extra=""):
    text = deck(dim, "", "STATIC", f"*BOUNDARY\nL, 1, {dim}\n" + load(kind, dim, 1.0, option))
    return text.replace("*STEP, NAME=S1", extra + "*STEP, NAME=S1")


CASES = pytest.mark.parametrize("kind, dim", [("cload", 2), ("cload", 3), ("pressure", 2), ("pressure", 3), ("body", 3)])  # no 2D body force


def check(text, dim, quarter, full):
    rows = history_of(text, dim, "S2")
    assert at(rows, 0.25) == pytest.approx(quarter * UNIT, rel=1e-6, abs=1e-12)
    assert at(rows, 1.0) == pytest.approx(full * UNIT, rel=1e-6, abs=1e-12)


@CASES
def test_an_unchanged_load_stays(kind, dim):
    check(first(kind, dim) + second(""), dim, 1.0, 1.0)


@CASES
def test_a_redefined_load_goes_from_the_old_to_the_new_magnitude(kind, dim):
    check(first(kind, dim) + second(load(kind, dim, 3.0)), dim, 1.5, 3.0)


@CASES
def test_a_removed_load_ramps_to_zero(kind, dim):
    word = "CLOAD" if kind == "cload" else "DLOAD"
    check(first(kind, dim) + second(f"*{word}, OP=NEW"), dim, 0.75, 0.0)


def test_step_variation_applies_the_change_at_once():
    check(first("cload", 2) + second(load("cload", 2, 3.0), ", AMPLITUDE=STEP"), 2, 3.0, 3.0)
    check(first("cload", 2) + second("*CLOAD, OP=NEW", ", AMPLITUDE=STEP"), 2, 0.0, 0.0)


def test_an_amplitude_in_the_new_step_is_not_mixed_with_the_old_load():
    check(first("cload", 2) + second(load("cload", 2, 3.0, ", AMPLITUDE=FLAT")), 2, 3.0, 3.0)


def test_the_start_value_is_where_the_amplitude_of_the_previous_step_ended():
    half = "*AMPLITUDE, NAME=HALF\n0., 0., 1., 0.5\n"
    check(first("cload", 2, ", AMPLITUDE=HALF", half) + second(load("cload", 2, 1.0)), 2, 0.625, 1.0)


HALF = "*AMPLITUDE, NAME=HALF\n0., 0., 1., 0.5\n"


@CASES
def test_a_load_with_an_amplitude_stays_at_its_end_value_when_not_redefined(kind, dim):
    """Abaqus, Amplitude curves: with step time, "loads remain constant at the magnitude associated
    with the end of the previous step" -- the curve does not start again."""
    text = first(kind, dim, ", AMPLITUDE=HALF", HALF) + second("") + second("").replace("NAME=S2", "NAME=S3")
    check(text, dim, 0.5, 0.5)
    assert at(history_of(text, dim, "S3"), 0.25) == pytest.approx(0.5 * UNIT, rel=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_boundary_condition_with_an_amplitude_stays_at_its_end_value(dim):
    text = deck(dim, "", "STATIC", f"*BOUNDARY\nL, 1, {dim}\n*BOUNDARY, AMPLITUDE=HALF\nR, 1, 1, {UNIT}")
    text = text.replace("*STEP, NAME=S1", HALF + "*STEP, NAME=S1")
    check(text + second(""), dim, 0.5, 0.5)


def test_a_load_held_by_its_amplitude_ramps_from_there_when_redefined_later():
    text = first("cload", 2, ", AMPLITUDE=HALF", HALF) + second("") + second(load("cload", 2, 1.0)).replace("NAME=S2", "NAME=S3")
    assert at(history_of(text, 2, "S3"), 0.25) == pytest.approx(0.625 * UNIT, rel=1e-6)


def test_a_third_step_starts_from_the_second():
    text = first("cload", 2) + second(load("cload", 2, 3.0)) + second("").replace("NAME=S2", "NAME=S3")
    assert at(history_of(text, 2, "S3"), 0.25) == pytest.approx(3.0 * UNIT, rel=1e-6)


@CASES
def test_the_external_force_is_continuous_across_the_steps_on_a_deformed_body(kind, dim):
    """With NLGEOM=YES a pressure follows the surface, and so must the part carried over."""
    text = (first(kind, dim) + second(load(kind, dim, 3.0))).replace("NLGEOM=NO", "NLGEOM=YES")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_inp(text)
    plans = {}
    for name in ("S1", "S2"):
        solver, system = getattr(model, f"create_solver{dim}d")(name)
        plans[name] = solver._lower_step(model.steps[name], system)
    u = 0.1 * np.random.default_rng(0).normal(size=plans["S1"].num_dofs)
    end, start = plans["S1"].f_ext(1.0, u), plans["S2"].f_ext(0.0, u)
    assert np.abs(end).max() > 0.1
    np.testing.assert_allclose(start, end, atol=1e-12)
    np.testing.assert_allclose(plans["S2"].f_ext(1.0, u), 3.0 * end, atol=1e-12)
