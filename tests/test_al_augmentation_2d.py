"""Augmented-Lagrange contact in 2D deck (.inp) steps: the same contract as test_al_augmentation_history.py.

Abaqus order: the increment converges with the multipliers held, they are updated if the penetration
tolerance is violated, and the SAME increment is iterated again. History is committed once, and an
increment still violating after I_A^c updates is cut back with its multipliers.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from dispsolver.constraint.finite_sliding_mortar2d import FiniteSlidingMortar2D
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor

TIGHT = "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1.0e-9"
PRESS = 0.02


def _quad(name, x0, y0, x1, y1):
    return [f"*PART, NAME={name}", "*NODE", f"1, {x0}, {y0}", f"2, {x1}, {y0}", f"3, {x1}, {y1}", f"4, {x0}, {y1}",
            f"*ELEMENT, TYPE=CPE4, ELSET=E_{name}", "1, 1, 2, 3, 4",
            "*NSET, NSET=BOT", "1, 2", "*NSET, NSET=TOP", "3, 4",
            f"*SURFACE, NAME={name}_BOT, TYPE=ELEMENT", "1, S1", f"*SURFACE, NAME={name}_TOP, TYPE=ELEMENT", "1, S3",
            f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", "1.0,"]


def _ve_block_deck(path, *, contact, extra=()):
    """One viscoelastic CPE4 pressed by its top edge: on a rigid base through frictionless AL contact,
    or (contact=False) with its bottom edge held directly -- the exact answer."""
    soft = _quad("SOFT", 0.0, 0.0, 1.0, 1.0) + ["*NSET, NSET=X0", "1, 4"]
    base = _quad("BASE", -1.0, -1.0, 2.0, 0.0) + ["*NODE, NSET=RP", "900, 0.0, -1.0"]
    pair = ["*SURFACE INTERACTION, NAME=INT", "*SURFACE BEHAVIOR, AUGMENTED LAGRANGE",
            "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN"]
    bcs = ["*BOUNDARY", "S1.X0, 1, 1", f"S1.TOP, 2, 2, {-PRESS}"]
    if not contact:
        bcs.append("S1.BOT, 2, 2, 0.0")
    lines = ["*HEADING", "viscoelastic block", *soft, "*END PART", *base, "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE",
             "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", "1000.0, 0.3", "*VISCOELASTIC, TIME=PRONY", "0.5, 0.0, 0.5",
             "*RIGID BODY, REF NODE=B1.RP, ELSET=B1.E_BASE",
             *(pair if contact else []), *extra,
             "*BOUNDARY", "B1.RP, 1, 2", "B1.RP, 6, 6",
             "*STEP, NAME=HOLD, NLGEOM=NO", "*STATIC", "0.25, 1.0, 1e-3, 0.25", *bcs, "*END STEP"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _run(path, monkeypatch=None):
    """Solve the deck; returns (executor, last step ok, number of multiplier updates)."""
    updates = []
    if monkeypatch is not None:
        real = FiniteSlidingMortar2D.update_augmented_multipliers
        monkeypatch.setattr(FiniteSlidingMortar2D, "update_augmented_multipliers",
                            lambda self, u, omega=1.0: (updates.append(1), real(self, u, omega))[1])
    _, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    ok = True
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            ok = ex.execute_step(step, from_parent_checkpoint=True)
            if not ok:
                break
    return ex, ok, len(updates)


def _dofs(ex, nset, label):
    return [ex.sys.dof_map.global_dof(int(n), label) for n in ex.sys.global_nsets[nset]]


@pytest.mark.parametrize("extra", [(), (TIGHT,)], ids=["no-augmentation", "augmented"])
def test_viscoelastic_relaxation_does_not_depend_on_augmentations(tmp_path, monkeypatch, extra):
    ref, ok_ref, _ = _run(_ve_block_deck(tmp_path / "ref.inp", contact=False))
    got, ok, updates = _run(_ve_block_deck(tmp_path / "al.inp", contact=True, extra=extra), monkeypatch)
    assert ok_ref and ok
    increments = got.solver.last_solve_stats["increments"]
    assert increments == ref.solver.last_solve_stats["increments"] == 4
    assert updates >= increments if extra else updates == 0
    bottom = max(abs(got.solver.u.ravel()[d]) for d in _dofs(got, "S1.BOT", 2))
    assert bottom <= 1e-9 if extra else bottom > 1e-5
    rel = 1e-4 if extra else 3e-3
    force = lambda ex: sum(ex.solver.assemble_system(ex.solver.u, dt=1e30)[1][d] for d in _dofs(ex, "S1.TOP", 2))
    np.testing.assert_allclose(got.solver.elem_sdvs, ref.solver.elem_sdvs,
                               atol=rel * np.abs(ref.solver.elem_sdvs).max())
    assert force(got) == pytest.approx(force(ref), rel=rel)


def test_a_cut_back_increment_restores_the_multipliers(tmp_path, monkeypatch):
    """I_A^c = 3 and a tolerance nothing meets: every attempt fails, the multipliers are those of the
    increment start (zero), and no increment was accepted."""
    ex, ok, updates = _run(_ve_block_deck(tmp_path / "cut.inp", contact=True, extra=(
        "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1.0e-30",
        "*CONTROLS, PARAMETERS=TIME INCREMENTATION", ",,,,,,,,,,,,3")), monkeypatch)
    assert not ok
    assert updates > 0 and updates % 3 == 0
    contact = next(c for c in ex.solver.constraints if isinstance(c, FiniteSlidingMortar2D))
    assert max(abs(v) for v in contact.capture_state()["_lam"].values()) == 0.0


def test_every_augmentation_repeat_starts_from_the_converged_state(tmp_path, monkeypatch):
    """With extrapolation the solver holds the estimate in `u` and the converged state apart from it. The
    increment displacement the correction is compared with must use the converged state in every repeat."""
    from dispsolver.solver2d.dynamic2d import DynamicSolver2D
    seen = []
    take = DynamicSolver2D._take_increment_base

    def spy(self, u_k):
        extrapolated = bool(self.history_u) and not np.array_equal(u_k, self.history_u[-1])
        base = take(self, u_k)
        if extrapolated and len(self.history_u) > 1:
            seen.append((len(self.history_u), np.array_equal(base, self.history_u[-1])))
        return base

    monkeypatch.setattr(DynamicSolver2D, "_take_increment_base", spy)
    _, ok, updates = _run(_ve_block_deck(tmp_path / "al.inp", contact=True, extra=(TIGHT,)), monkeypatch)
    assert ok and updates > 0
    assert len(seen) > len({n for n, _ in seen}), "no increment was repeated after an augmentation"
    assert all(same for _, same in seen), seen


def test_node_to_surface_contact_without_a_tolerance_uses_the_abaqus_default():
    """RELATIVE PENETRATION TOLERANCE defaults to 1e-3 of the characteristic face dimension."""
    from dispsolver.constraint3d.augmentation import max_violation
    from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
    from dispsolver.constraint.surface_contact2d_deformable import DeformableSurfaceContactConstraint2D

    coords = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [0.5, 0.001], [1.0, 0.001], [1.5, 0.001]])
    index = {n: n for n in range(6)}
    plane = SurfaceContactConstraint2D([3, 4, 5], np.zeros(2), np.array([0.0, 1.0]), index, coords,
                                       penalty_stiffness=100.0, augmented_lagrange=True)
    faces = DeformableSurfaceContactConstraint2D([3, 4, 5], [(0, 1), (1, 2)], index, coords,
                                                 penalty_stiffness=100.0, augmented_lagrange=True)
    assert plane.augmentation_tolerance == pytest.approx(0.5e-3)   # slave node spacing 0.5
    assert faces.augmentation_tolerance == pytest.approx(2.0e-3)   # main segment length 2
    u = np.zeros(12)
    u[[7, 9, 11]] = -0.002                                         # every slave node 0.001 deep
    assert max_violation([plane], u) == pytest.approx(2.0)
    assert max_violation([faces], u) == pytest.approx(0.5)
