"""P1-2 T3 (seam S3, solver level): Coulomb friction of 2D finite-sliding surface-to-surface contact.

A soft unit block (secondary) is pressed on a wide flat fixed block and dragged along it. The main surface
stays flat, so in full slip the tangential reaction is exactly mu times the normal one.
"""
from __future__ import annotations

import contextlib
import io
import pickle
import warnings

import numpy as np
import pytest

from dispsolver.constraint.finite_sliding_mortar2d import FiniteSlidingMortar2D
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.output.contact_fields import recover_contact_fields
from dispsolver.solver import restart
from dispsolver.solver.step_executor import MultiStepExecutor
from dispsolver.solver2d.dynamic2d import DynamicSolver2D

MU, E = 0.3, 1.0e3


def _box(name, lo, hi, n):
    """Plane strain part with node sets ALL and TOP and surfaces <name>_BOT and <name>_TOP."""
    xs, ys = (np.linspace(a, b, k + 1).tolist() for a, b, k in zip(lo, hi, n))
    nx, ny = n
    node = lambda i, j: 1 + i + (nx + 1) * j
    lines = [f"*PART, NAME={name}", "*NODE, NSET=ALL"]
    lines += [f"{node(i, j)}, {x!r}, {y!r}" for j, y in enumerate(ys) for i, x in enumerate(xs)]
    lines += [f"*ELEMENT, TYPE=CPE4, ELSET=E_{name}"]
    lines += [f"{1 + i + nx * j}, {node(i, j)}, {node(i + 1, j)}, {node(i + 1, j + 1)}, {node(i, j + 1)}"
              for j in range(ny) for i in range(nx)]
    lines += ["*NSET, NSET=TOP"] + [str(node(i, ny)) for i in range(nx + 1)]
    for key, row, face in (("BOT", 0, "S1"), ("TOP", ny - 1, "S3")):
        lines += [f"*SURFACE, NAME={name}_{key}, TYPE=ELEMENT"] + [f"{1 + i + nx * row}, {face}" for i in range(nx)]
    return lines + [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", "1.0,"]


def _deck(tmp_path, *, behavior="AUGMENTED LAGRANGE", friction=("*FRICTION", f"{MU}"), drag=0.7, increment=0.25,
          pair=""):
    lines = ["*HEADING", "dragged block", *_box("SOFT", (0.0, 0.0), (1.0, 1.0), (4, 4)), "*END PART",
             *_box("BASE", (-1.0, -1.0), (3.0, 0.0), (7, 1)), "*END PART", "*ASSEMBLY, NAME=A",
             "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE", "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E}, 0.3",
             "*SURFACE INTERACTION, NAME=INT", f"*SURFACE BEHAVIOR, {behavior}", *friction,
             f"*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE{pair}", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.ALL, 1, 2",
             "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.5, 1.0, 1e-5, 0.5",
             "*BOUNDARY", "S1.TOP, 1, 1", "S1.TOP, 2, 2, -0.02", "*END STEP",
             "*STEP, NAME=DRAG, NLGEOM=YES, INC=200", "*STATIC", f"{increment}, 1.0, 1e-5, {increment}",
             "*BOUNDARY", f"S1.TOP, 1, 1, {drag}", "S1.TOP, 2, 2, -0.02", "*END STEP"]
    path = tmp_path / "drag2d.inp"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _run(path, restart_write=None, record=None):
    """Runs both steps. restart_write: request for the step DRAG; record: restart record DRAG continues from."""
    _, model = _parse_source(path, dim=2, strict=True)
    executor = MultiStepExecutor(model, verbose=False, dim=2)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for name, step in model.steps.items():
            step.restart_write = restart_write if name == "DRAG" else None
            assert executor.execute_step(step, from_parent_checkpoint=True, restart=record if name == "DRAG" else None)
    return executor


def _contact(solver):
    found, = [c for c in solver.constraints if hasattr(c, "get_active_set")]
    assert isinstance(found, FiniteSlidingMortar2D)
    return found


def _reaction(executor):
    """Force on the base: the sum of its nodal reactions."""
    base = executor.sys.global_nsets["B1.ALL"]
    return np.array([sum(executor.solver.f_int[executor.sys.dof_map.global_dof(int(n), k)] for n in base) for k in (1, 2)])


@pytest.mark.parametrize("behavior", ["AUGMENTED LAGRANGE", "PRESSURE-OVERCLOSURE=HARD"])
def test_dragged_block_slides_at_mu_times_the_normal_force(tmp_path, behavior):
    executor = _run(_deck(tmp_path, behavior=behavior))
    contact = _contact(executor.solver)
    assert contact.mu == MU
    assert contact.augmented_lagrange == (behavior == "AUGMENTED LAGRANGE")
    assert contact.elastic_slip == pytest.approx(0.005 * 0.25)  # Abaqus default fraction of the facet size
    fx, fy = _reaction(executor)
    assert abs(fy) > 1.0
    assert abs(fx) == pytest.approx(MU * abs(fy), rel=1e-3)


def test_result_after_sliding_does_not_depend_on_the_increment(tmp_path):
    coarse, fine = (_reaction(_run(_deck(tmp_path, increment=inc))) for inc in (0.5, 0.05))
    np.testing.assert_allclose(coarse, fine, rtol=1e-3)


def test_small_drag_sticks(tmp_path):
    """Below the limit the reaction depends on the elastic slip only through its tolerance."""
    forces = [_reaction(_run(_deck(tmp_path, drag=1e-3, friction=(f"*FRICTION, SLIP TOLERANCE={tol}", "0.9"))))[0]
              for tol in (1e-4, 1e-5)]
    slipping = _reaction(_run(_deck(tmp_path, drag=1e-3, friction=("*FRICTION", "0.0"))))[0]
    assert forces[0] == pytest.approx(forces[1], rel=2e-2)
    assert abs(forces[1]) > 0.1 and abs(slipping) < 1e-6 * abs(forces[1])


def test_contact_fields_balance_the_reactions(tmp_path):
    executor = _run(_deck(tmp_path))
    solver = executor.solver
    out = _contact(solver).nodal_output(solver.dof_map.gather_translational(solver.u))
    fields = recover_contact_fields(solver, ["CPRESS", "CSHEAR", "CSTATUS", "CSLIP"], 2)
    row = solver.mesh.node_id_to_index()
    at = [row[int(n)] for n in out.node_ids]
    x = np.asarray(solver.mesh.nodes_array())[at, 0] + solver.dof_map.gather_translational(solver.u).reshape(-1, 2)[at, 0]
    length = np.zeros(len(at))  # tributary lengths of the sorted chain
    order = np.argsort(x)
    length[order[:-1]] += 0.5 * np.diff(x[order])
    length[order[1:]] += 0.5 * np.diff(x[order])
    fx, fy = _reaction(executor)
    assert fields["CPRESS"].data[at] @ length == pytest.approx(abs(fy), rel=1e-2)
    assert abs(fields["CSHEAR"].data[at] @ length) == pytest.approx(abs(fx), rel=1e-2)
    closed = fields["CPRESS"].data[at] > 0.0
    assert closed.sum() >= 3 and set(fields["CSTATUS"].data[at][closed]) == {2.0}
    slip = fields["CSLIP"].data[at][closed]  # the 2D output tangent of a normal +y is -x
    assert np.all((slip < -0.6) & (slip > -0.72))


def test_small_sliding_friction_is_refused(tmp_path):
    _, model = _parse_source(_deck(tmp_path, pair=", SMALL SLIDING"), dim=2, strict=True)
    with pytest.raises(NotImplementedError):
        model.create_solver(dim=2)


def test_cutback_returns_the_friction_history(tmp_path, monkeypatch):
    """An increment that fails after it changed the contact state is repeated from the old state."""
    reference = _run(_deck(tmp_path))
    solve_step, before, failed = DynamicSolver2D.solve_step, [], []

    def failing(self, *args, **kwargs):
        contact = _contact(self)
        before.append(pickle.dumps(contact.capture_state()))
        converged, iterations = solve_step(self, *args, **kwargs)
        if not failed and np.abs(contact.nodal_output(self.u).slip).max() > 0.3:
            failed.append((len(before), pickle.dumps(contact.capture_state())))  # solved, committed, then refused
            return False, iterations
        return converged, iterations

    monkeypatch.setattr(DynamicSolver2D, "solve_step", failing)
    executor = _run(_deck(tmp_path))
    (call, after), = failed
    assert before[call] == before[call - 1] != after
    u, u_ref = (e.solver.dof_map.gather_translational(e.solver.u) for e in (executor, reference))
    np.testing.assert_allclose(_contact(executor.solver).nodal_output(u).slip,
                               _contact(reference.solver).nodal_output(u_ref).slip, rtol=1e-3)
    np.testing.assert_allclose(_reaction(executor), _reaction(reference), rtol=1e-3)


def test_restart_in_the_middle_of_sliding_gives_the_same_answer(tmp_path):
    reference = _run(_deck(tmp_path), restart_write={"frequency": 2, "path": str(tmp_path / "job"), "overlay": False})
    record = tmp_path / "job_DRAG_0002.rst"
    assert record.exists()
    resumed = _run(_deck(tmp_path), record=restart.load(str(record)))
    ran = [e.solver.last_solve_stats["increments"] for e in (resumed, reference)]
    assert ran[0] == ran[1] - 2 > 0  # only the remaining increments
    np.testing.assert_allclose(resumed.solver.u, reference.solver.u, rtol=0, atol=1e-12)
    out, expected = (_contact(e.solver).nodal_output(e.solver.dof_map.gather_translational(e.solver.u))
                     for e in (resumed, reference))
    np.testing.assert_allclose(out.slip, expected.slip, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.shear, expected.shear, rtol=1e-9)
