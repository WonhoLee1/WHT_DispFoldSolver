"""Augmented-Lagrange contact in deck (.inp) steps: an augmentation is part of the increment.

History (SDVs, friction anchors, the increment start of *STATIC, STABILIZE / *DYNAMIC) is
committed once per increment, however many times the multipliers are updated, and an increment
that still violates the penetration tolerance after I_A^c augmentations is cut back.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from benchmark_element.benchmark_3d_friction import _box, _ironing_deck
from dispsolver.constraint.dual_mortar_contact import DualMortarContactConstraint2D
from dispsolver.constraint.finite_sliding_mortar2d import FiniteSlidingMortar2D
from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
from dispsolver.constraint.surface_contact2d_deformable import DeformableSurfaceContactConstraint2D
from dispsolver.constraint3d.dual_mortar_clipping3d import DualMortarClippedContactConstraint3D
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
from dispsolver.constraint3d.surface_contact3d_deformable import DeformableSurfaceContactConstraint3D
from dispsolver.constraint3d.surface_contact3d_s2s import SurfaceToSurfaceContactConstraint3D
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

TIGHT = "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1.0e-9"
PRESS = 0.02


def _ve_block_deck(path, *, contact, extra=()):
    """One viscoelastic C3D8 pressed by its top face: on a rigid base through frictionless AL
    contact, or (contact=False) with its bottom face held directly -- the exact answer."""
    soft, _, _ = _box("SOFT", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1, 1, 1))
    base, _, _ = _box("BASE", (-1.0, -1.0, -1.0), (2.0, 2.0, 0.0), (1, 1, 1))
    soft += ["*NSET, NSET=X0", "1, 3, 5, 7", "*NSET, NSET=Y0", "1, 2, 5, 6"]
    base += ["*NODE, NSET=RP", "900, 0.0, 0.0, -1.0"]
    pair = ["*SURFACE INTERACTION, NAME=INT", "*SURFACE BEHAVIOR, AUGMENTED LAGRANGE",
            "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN"]
    bcs = ["*BOUNDARY", "S1.X0, 1, 1", "S1.Y0, 2, 2", f"S1.TOP, 3, 3, {-PRESS}"]
    if not contact:
        bcs.append("S1.BOT, 3, 3, 0.0")
    lines = ["*HEADING", "viscoelastic block", *soft, "*END PART", *base, "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE",
             "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", "1000.0, 0.3", "*VISCOELASTIC, TIME=PRONY", "0.5, 0.0, 0.5",
             "*RIGID BODY, REF NODE=B1.RP, ELSET=B1.E_BASE",
             *(pair if contact else []), *extra,
             "*BOUNDARY", "B1.RP, 1, 6",
             "*STEP, NAME=HOLD, NLGEOM=NO", "*STATIC", "0.25, 1.0, 1e-3, 0.25", *bcs, "*END STEP"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _run(path, monkeypatch=None):
    """Solve the deck; returns (executor, last step ok, number of multiplier updates)."""
    updates = []
    if monkeypatch is not None:
        real = FiniteSlidingDualMortar3D.update_augmented_multipliers
        monkeypatch.setattr(FiniteSlidingDualMortar3D, "update_augmented_multipliers",
                            lambda self, u, omega=1.0: (updates.append(1), real(self, u, omega))[1])
    _, model = _parse_source(path, dim=3, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=3)
    ok = True
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            ok = ex.execute_step(step, from_parent_checkpoint=True)
            if not ok:
                break
    return ex, ok, len(updates)


def _top_force(ex):
    sys = ex.sys
    return sum(ex.solver.f_int[sys.dof_map.global_dof(int(n), 3)] for n in sys.global_nsets["S1.TOP"])


@pytest.mark.parametrize("extra", [(), (TIGHT,)], ids=["no-augmentation", "augmented"])
def test_viscoelastic_relaxation_does_not_depend_on_augmentations(tmp_path, monkeypatch, extra):
    ref, ok_ref, _ = _run(_ve_block_deck(tmp_path / "ref.inp", contact=False))
    got, ok, updates = _run(_ve_block_deck(tmp_path / "al.inp", contact=True, extra=extra), monkeypatch)
    assert ok_ref and ok
    increments = got.solver.last_solve_stats["increments"]
    assert increments == ref.solver.last_solve_stats["increments"] == 4
    if extra:
        assert updates >= increments          # the multipliers were updated in every increment
    else:
        assert updates == 0
    # The penalty penetration without augmentation is 1.3e-3 of PRESS. With augmentation it is below
    # the tolerance, and what is left is the accuracy of the default Newton criterion (about 3e-5 here).
    bottom = max(abs(got.solver.u.ravel()[got.sys.dof_map.global_dof(int(n), 3)]) for n in got.sys.global_nsets["S1.BOT"])
    assert bottom <= 1e-9 if extra else bottom > 1e-5
    rel = 1e-4 if extra else 3e-3
    assert _top_force(got) == pytest.approx(_top_force(ref), rel=rel)
    np.testing.assert_allclose(got.solver.elem_sdvs, ref.solver.elem_sdvs,
                               atol=rel * np.abs(ref.solver.elem_sdvs).max())


def test_friction_answer_does_not_depend_on_augmentations(tmp_path, monkeypatch):
    out = {}
    for name, tol in (("loose", None), ("tight", TIGHT)):
        folder = tmp_path / name
        folder.mkdir()
        path = _ironing_deck(folder, behavior="AUGMENTED LAGRANGE", n_soft=(1, 1, 1), drag=0.3, increment=0.3)
        if tol:
            text = open(path, encoding="utf-8").read().replace("*STEP, NAME=PRESS", tol + "\n*STEP, NAME=PRESS")
            open(path, "w", encoding="utf-8").write(text)
        ex, ok, updates = _run(path, monkeypatch if tol else None)
        assert ok
        rp = int(ex.sys.global_nsets["B1.RP"][0])
        force = np.array([ex.solver.f_int[ex.sys.dof_map.global_dof(rp, k)] for k in (1, 3)])
        out[name] = (force, ex.solver.u.copy(), updates)
    assert out["tight"][2] > 0
    np.testing.assert_allclose(out["tight"][0], out["loose"][0], rtol=3e-3)
    np.testing.assert_allclose(out["tight"][1], out["loose"][1], atol=2e-3)


def test_augmentation_limit_cuts_the_increment_back(tmp_path, monkeypatch):
    """I_A^c is the 13th item of *CONTROLS, PARAMETERS=TIME INCREMENTATION (default 50). With a
    tolerance no iterate can meet, the increment is refused after I_A^c updates, never accepted."""
    extra = ("*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1.0e-30",
             "*CONTROLS, PARAMETERS=TIME INCREMENTATION", ",,,,,,,,,,,,3")
    ex, ok, updates = _run(_ve_block_deck(tmp_path / "al.inp", contact=True, extra=extra), monkeypatch)
    assert not ok
    log = ex.solver.increment_log
    assert log and not any(e["converged"] for e in log)
    assert updates == 3 * len(log)


# ---- a cut back increment takes the multipliers of the augmentations with it ----------------------


def test_a_cut_back_increment_restores_the_multipliers(tmp_path, monkeypatch):
    """Augmentations of an increment that then fails must not survive into the retry."""
    augmented = []
    original = DynamicSolver3D._augment

    def spy(self, u):
        original(self, u)
        augmented.append(max(max(c._lam.values()) for c in self.constraints
                             if isinstance(c, FiniteSlidingDualMortar3D)))

    monkeypatch.setattr(DynamicSolver3D, "_augment", spy)
    solver = _run(_ve_block_deck(tmp_path / "cut.inp", contact=True, extra=(
        "*CONTACT CONTROLS, ABSOLUTE PENETRATION TOLERANCE=1.0e-30",
        "*CONTROLS, PARAMETERS=TIME INCREMENTATION", ",,,,,,,,,,,,3")))[0].solver
    assert augmented and max(augmented) > 0.0, "no multiplier was augmented: the deck tests nothing"
    contact = next(c for c in solver.constraints if isinstance(c, FiniteSlidingDualMortar3D))
    assert max(contact._lam.values()) == 0.0, "multipliers of the failed attempts were kept"


@pytest.mark.parametrize("cls", [FiniteSlidingDualMortar3D, DualMortarClippedContactConstraint3D,
                                 SurfaceToSurfaceContactConstraint3D, SurfaceContactConstraint3D,
                                 DeformableSurfaceContactConstraint3D, DualMortarContactConstraint2D,
                                 FiniteSlidingMortar2D, SurfaceContactConstraint2D,
                                 DeformableSurfaceContactConstraint2D],
                         ids=lambda c: c.__name__)
def test_every_contact_class_with_multipliers_can_roll_them_back(cls):
    assert hasattr(cls, "capture_state") and hasattr(cls, "restore_state")


def test_surface_to_surface_multipliers_round_trip():
    coords = np.array([[x, y, z] for z in (0.0, 0.0) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
    contact = SurfaceToSurfaceContactConstraint3D(
        slave_faces=[(1, 2, 3, 4)], master_faces=[(5, 8, 7, 6)], nid_to_idx={n: n - 1 for n in range(1, 9)},
        coords=coords, penalty_stiffness=1.0e3, augmented_lagrange=True)
    contact._lam = {nid: float(nid) for nid in contact._lam}
    state = contact.capture_state()
    contact._lam = dict.fromkeys(contact._lam, 0.0)
    contact.restore_state(state)
    assert contact._lam == {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}
