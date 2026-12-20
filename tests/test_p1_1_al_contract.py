"""P1-1 T1 (seam S1): acceptance contract of 3D augmented-Lagrangian contact.

An increment is accepted only when equilibrium holds AND the multipliers have
settled to the penetration tolerance.  The tolerance follows Abaqus *CONTACT
CONTROLS: RELATIVE PENETRATION TOLERANCE (ratio to the characteristic contact
face dimension, default 0.1%, 5% for finite-sliding surface-to-surface) or
ABSOLUTE PENETRATION TOLERANCE (length); the two are mutually exclusive.

Expected penetrations are the tolerances themselves; the two-cube fixture has
10 x 10 master faces, so the default tolerance is 0.001 * 10 = 0.01.
"""
from __future__ import annotations

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source, read_inp
from dispsolver.model.interaction import ContactControl, ContactPair
from dispsolver.model.model import Model
from tests.test_deformable_soft_nonlinear_contact import (
    _build_two_cube_deformable_contact,
    _top_face_z_dofs,
)

FACE = 10.0


def _pressed(control=None):
    solver, contact, _ = _build_two_cube_deformable_contact(
        "HARD", "LINEAR", "AUGMENTED_LAGRANGE", contact_controls=control)
    for dof in _top_face_z_dofs(solver):
        solver.fixed_dofs[dof] = -0.55
    return solver, contact


def _control(**kw):
    return ContactControl(name="CC", stabilize=None, **kw)


def _penetration(solver, contact):
    return contact.assemble(solver.u)[2]["max_penetration"]


@pytest.mark.parametrize("tol", [1e-3, 1e-5, 1e-8])
def test_absolute_tolerance_bounds_the_accepted_penetration(tol):
    solver, contact = _pressed(_control(absolutePenetrationTolerance=tol))
    solver._max_augmentations = 100      # I_A^c: 1e-8 takes 66 updates with this soft penalty, the default is 50
    converged, _ = solver.solve_step(dt=1.0, max_iters=120)
    assert converged
    assert 0.0 < _penetration(solver, contact) <= tol


def test_relative_tolerance_is_a_ratio_of_the_face_dimension():
    solver, contact = _pressed(_control(relativePenetrationTolerance=1e-4))
    converged, _ = solver.solve_step(dt=1.0, max_iters=120)
    assert converged
    assert 0.0 < _penetration(solver, contact) <= 1e-4 * FACE


def test_default_is_abaqus_point_one_percent_of_the_face():
    solver, contact = _pressed()
    converged, _ = solver.solve_step(dt=1.0, max_iters=120)
    assert converged
    assert 0.0 < _penetration(solver, contact) <= 1e-3 * FACE


def test_default_is_five_percent_for_finite_sliding_surface_to_surface():
    from dispsolver.constraint3d.augmentation import resolve_augmentation_tolerance
    assert resolve_augmentation_tolerance(
        FACE, surface_to_surface=True, finite_sliding=True) == pytest.approx(0.05 * FACE)
    for s2s, finite in ((True, False), (False, True), (False, False)):
        assert resolve_augmentation_tolerance(
            FACE, surface_to_surface=s2s, finite_sliding=finite) == pytest.approx(1e-3 * FACE)


def test_giving_both_tolerances_is_an_error():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _control(absolutePenetrationTolerance=1e-3, relativePenetrationTolerance=1e-3)


@pytest.mark.parametrize("bad", [0.0, -1e-3, float("nan")])
def test_non_positive_tolerance_is_an_error(bad):
    with pytest.raises(ValueError, match="positive"):
        _control(absolutePenetrationTolerance=bad)


def test_unsettled_multipliers_are_reported_as_not_converged():
    solver, _ = _pressed(_control(absolutePenetrationTolerance=1e-8))
    converged, _ = solver.solve_step(dt=1.0, max_iters=30)
    assert not converged


def test_both_newton_loops_honor_the_tolerance():
    """solve() runs a separate Newton loop from solve_step(); both must gate."""
    tol = 1e-5
    plain, c_plain = _pressed(_control(absolutePenetrationTolerance=tol))
    hooks, c_hooks = _pressed(_control(absolutePenetrationTolerance=tol))
    ok_plain, _ = plain.solve_step(dt=1.0, max_iters=120)
    ok_hooks, _ = hooks._solve_step_with_hooks(1.0, 1.0, None, None, [], max_iters=120)
    assert ok_plain and ok_hooks
    assert _penetration(plain, c_plain) <= tol
    assert _penetration(hooks, c_hooks) <= tol
    np.testing.assert_allclose(hooks.u, plain.u, atol=2 * tol)


_DECK = """*HEADING
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
*STEP
*STATIC
1., 1.
*CONTACT CONTROLS{params}
*END STEP
"""


@pytest.mark.parametrize("params, absolute, relative", [
    (", ABSOLUTE PENETRATION TOLERANCE=2e-4", 2e-4, None),
    (", RELATIVE PENETRATION TOLERANCE=2e-3", None, 2e-3),
])
def test_deck_tolerances_are_kept_apart_and_reach_the_pair(tmp_path, params, absolute, relative):
    deck = tmp_path / "cc.inp"
    deck.write_text(_DECK.format(params=params), encoding="utf-8")
    model = read_inp(str(deck))
    (ctrl,) = model.contact_controls.values()
    assert ctrl.absolute_penetration_tolerance == absolute
    assert ctrl.relative_penetration_tolerance == relative
    assert ctrl.penetration_tolerance is None  # soft-law length, a different quantity

    _, contact, _ = _build_two_cube_deformable_contact(
        "HARD", "LINEAR", "AUGMENTED_LAGRANGE", model=model)
    expected = absolute if absolute is not None else relative * FACE
    assert contact.augmentation_tolerance == pytest.approx(expected)


def test_deck_with_both_tolerances_is_rejected(tmp_path):
    deck = tmp_path / "cc.inp"
    deck.write_text(_DECK.format(
        params=", ABSOLUTE PENETRATION TOLERANCE=1e-4, RELATIVE PENETRATION TOLERANCE=1e-3"),
        encoding="utf-8")
    reader, model = _parse_source(str(deck))
    errors = [d.message for d in reader.diagnostics.of("error")]  # error level blocks the run
    assert len(errors) == 1 and "mutually exclusive" in errors[0]
    assert not model.contact_controls


def test_deck_naming_only_one_surface_is_rejected(tmp_path):
    """MASTER and SLAVE identify the pair together; one alone must not widen to every pair."""
    deck = tmp_path / "cc.inp"
    deck.write_text(_DECK.format(params=", MASTER=M1, ABSOLUTE PENETRATION TOLERANCE=1e-4"), encoding="utf-8")
    reader, model = _parse_source(str(deck))
    errors = [d.message for d in reader.diagnostics.of("error")]
    assert len(errors) == 1 and "MASTER and SLAVE" in errors[0]
    assert model.default_contact_control is None


def test_deck_cpset_tolerance_is_diagnosed_as_not_applied(tmp_path):
    deck = tmp_path / "cc.inp"
    deck.write_text(_DECK.format(params=", CPSET=C1, ABSOLUTE PENETRATION TOLERANCE=1e-4"), encoding="utf-8")
    reader, model = _parse_source(str(deck))
    assert any("CPSET" in d.message and "not applied" in d.message for d in reader.diagnostics.of("gap"))
    assert model.default_contact_control is None


def test_pair_specific_control_wins_over_the_unscoped_one(tmp_path):
    """*CONTACT CONTROLS, MASTER=, SLAVE= governs that pair only."""
    deck = tmp_path / "cc.inp"
    deck.write_text(_DECK.format(
        params=", NAME=ALL, ABSOLUTE PENETRATION TOLERANCE=1e-2\n"
               "*CONTACT CONTROLS, NAME=ONE, MASTER=m1, SLAVE=s1, ABSOLUTE PENETRATION TOLERANCE=1e-5"),
        encoding="utf-8")
    model = read_inp(str(deck))

    def tolerance(main, secondary):
        return ContactPair(name="P", main=main, secondary=secondary)._augmentation_tolerances(model)[0]

    assert tolerance("M1", "S1") == 1e-5
    assert tolerance("M2", "S1") == 1e-2


def test_python_api_control_by_name_reaches_the_pair():
    model = Model("M")
    model.ContactControl(name="CC", stabilize=None, absolutePenetrationTolerance=3e-4)
    _, contact, _ = _build_two_cube_deformable_contact(
        "HARD", "LINEAR", "AUGMENTED_LAGRANGE", contact_controls="CC", model=model)
    assert contact.augmentation_tolerance == pytest.approx(3e-4)
