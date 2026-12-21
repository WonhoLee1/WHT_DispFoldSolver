"""P2-1 Stage B T7 RED tests: R7 extrapolation + line-search N^ls (PRD 9.2, seam S7/S8).

S7 oracles:
- A linear problem converges in ONE Newton iteration per increment with the
  LINEAR extrapolation, and the NO / LINEAR / PARABOLIC runs end at the same
  solution.
- Prescribed DOFs always carry their target value in the estimate.
- The estimate is recomputed for a changed dt (cutback) - unit-level formula
  check with unequal increments.
- An extrapolated state that inverts an element falls back to no extrapolation.
- Deck wiring: *STEP, EXTRAPOLATION= and *CONTROLS, PARAMETERS=LINE SEARCH
  reach the solver.

S8 oracle: the teardrop 2D-Opt1 reaches 90 deg through solve()'s automatic
incrementation with NO script-side rigid-rotation estimate - the solver's own
full-step + LINEAR extrapolation does it (t12: 90 deg, total ~207 iters,
M = 2.6398 N mm at 90 deg, symmetric, min_J > 0).
"""
from __future__ import annotations

import math
import os
import types
from typing import Tuple

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig


# ---------------------------------------------------------------------------
# S7 helpers: a linear elastic block under a ramped prescribed displacement
# ---------------------------------------------------------------------------

def _linear_block_mesh() -> Tuple[DynamicSolver2D, object]:
    config = UnifiedFoldModelConfig(preset="teardrop", dim="2D", elem_case="2D-Opt1")
    config.geometry.width_z = 1.0
    config.mesh.nz_elements = 1
    mesh, meta = GmshMeshGenerator(config).build()
    materials = {1: {"E": 4000.0, "nu": 0.30}, 2: {"E": 4000.0, "nu": 0.30}, 4: {"E": 4000.0, "nu": 0.30}, 3: {"E": 70000.0, "nu": 0.22}}
    solver = DynamicSolver2D(mesh, materials=materials, nlgeom=False)
    solver.max_du_limit = 1.0
    solver._t7_half_gap = float(config.geometry.hinge_half_gap)
    return solver, meta


class _RampPlan:
    """Plan stub with the plate-node rotation BCs evaluated from step time."""

    def __init__(self, mesh, meta, theta_final: float):
        self.mesh = mesh
        self.meta = meta
        self.theta_final = theta_final
        self._cache: Tuple[float, np.ndarray, np.ndarray] | None = None

    def _targets(self, t: float):
        if self._cache is not None and self._cache[0] == t:
            return self._cache[1], self._cache[2]
        nid_map = self.mesh.node_id_to_index()
        dofs, vals = [], []
        theta = self.theta_final * t
        for pivot_key, nodes, sign in (
            ("left_pivot", self.meta["plate_left_nodes"] + self.meta["disp_bottom_left_nids"], -1.0),
            ("right_pivot", self.meta["plate_right_nodes"] + self.meta["disp_bottom_right_nids"], +1.0),
        ):
            piv = np.asarray(self.meta[pivot_key][:2], dtype=np.float64)
            c, s = math.cos(sign * theta), math.sin(sign * theta)
            for nid in nodes:
                nd = self.mesh.nodes[nid]
                dx0, dy0 = nd.x - piv[0], nd.y - piv[1]
                idx = nid_map[nid]
                dofs += [2 * idx + 0, 2 * idx + 1]
                vals += [piv[0] + c * dx0 - s * dy0 - nd.x,
                         piv[1] + s * dx0 + c * dy0 - nd.y]
        self._cache = (t, np.array(dofs, dtype=np.int64), np.array(vals, dtype=np.float64))
        return self._cache[1], self._cache[2]

    def prescribed(self, t: float, u_step_start=None) -> Tuple[np.ndarray, np.ndarray]:
        return self._targets(float(np.clip(t, 0.0, 1.0)))

    def f_ext(self, t: float, u=None) -> np.ndarray:
        return np.zeros(self.mesh.num_nodes * 2, dtype=np.float64)


class _StretchPlan:
    """Plan stub for a linear-in-t uniaxial stretch: left edge clamped, right
    edge pulled by amp*t (the free response is exactly linear in step time)."""

    def __init__(self, mesh, meta, amp: float, half_gap: float):
        nid_map = mesh.node_id_to_index()
        self.mesh = mesh
        self.left_dofs, self.right_dofs = [], []
        for nid, nd in mesh.nodes.items():
            idx = nid_map[nid]
            if nd.x <= -half_gap + 1e-9 and nd.y >= 0.0:
                self.left_dofs += [2 * idx, 2 * idx + 1]
            elif nd.x >= half_gap - 1e-9 and nd.y >= 0.0:
                self.right_dofs += [2 * idx, 2 * idx + 1]
        assert self.left_dofs and self.right_dofs, "stretch plan found no edge nodes"
        self.amp = float(amp)

    def prescribed(self, t: float, u_step_start=None) -> Tuple[np.ndarray, np.ndarray]:
        dofs = np.array(self.left_dofs + self.right_dofs, dtype=np.int64)
        vals = np.zeros(len(dofs), dtype=np.float64)
        vals[len(self.left_dofs):len(self.left_dofs) + len(self.right_dofs):2] = self.amp * t
        return dofs, vals

    def f_ext(self, t: float, u=None) -> np.ndarray:
        return np.zeros(self.mesh.num_nodes * 2, dtype=np.float64)


class _FakeStep:
    """Minimal *STATIC step stub for DynamicSolver2D.solve()."""

    def __init__(self, plan, time_period: float = 1.0, extrapolation: str | None = None,
                 nlgeom: bool = True):
        self.name = "FAKE_STEP"
        self.procedure = "STATIC"
        self.time_period = time_period
        self.nlgeom = nlgeom
        self.dt_init = 0.05
        self.dt_min = 1e-8
        self.dt_max = 0.2
        self.extrapolation = extrapolation
        self.control = None
        self.interactions = types.SimpleNamespace(items=lambda: [])
        self.contact_interferences = []
        self.restart_write = None
        self._test_plan = plan


def _run_fake_step(solver: DynamicSolver2D, plan, time_period: float = 1.0,
                   extrapolation: str | None = None, max_inc: int = 400, nlgeom: bool = True):
    """Drive solver.solve() with a custom plan (the deck-style automatic
    incrementation: the solver picks dt, extrapolates, cuts back)."""
    solver._lower_step = lambda step, sys, total_time: plan  # type: ignore[method-assign]
    step = _FakeStep(plan, time_period=time_period, extrapolation=extrapolation, nlgeom=nlgeom)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ok = solver.solve(step=step, sys=None, output_mgr=None, verbose=False)
    return ok


# ---------------------------------------------------------------------------
# S7: linear problem, one iteration per increment; NO == LINEAR == PARABOLIC
# ---------------------------------------------------------------------------

def _plate_rotation_plan(solver, meta, theta_final: float) -> _RampPlan:
    return _RampPlan(solver.mesh, meta, theta_final)


@pytest.mark.parametrize("extrapolation", ["LINEAR", "PARABOLIC"])
def test_s7_estimate_exact_on_linear_problem(extrapolation):
    """A linear small-strain problem with a linear-in-t BC: the extrapolated
    estimate IS the exact solution, so the FIRST Newton assembly of every
    increment after the first already has a machine-zero free-DOF residual."""
    solver, meta = _linear_block_mesh()
    plan = _StretchPlan(solver.mesh, meta, amp=0.02, half_gap=solver._t7_half_gap)
    solver.extrapolation = extrapolation
    first_res = []
    orig_asm = solver.assemble_system
    orig_extrap = solver._apply_extrapolated_estimate
    state = {"n": 0}

    def spy_extrap(t_next, dt):
        state["n"] = 0
        orig_extrap(t_next, dt)

    def spy_asm(u, dt=1.0, **kw):
        K, f = orig_asm(u, dt=dt, **kw)
        state["n"] += 1
        if state["n"] == 1:  # first assembly of this increment attempt
            dofs, _ = plan.prescribed(0.0)
            mask = np.ones(len(u), dtype=bool)
            mask[dofs] = False
            first_res.append(float(np.linalg.norm(-np.asarray(f)[mask])))
        return K, f

    solver.assemble_system = spy_asm  # type: ignore[method-assign]
    solver._apply_extrapolated_estimate = spy_extrap  # type: ignore[method-assign]
    with contextlib_redirect_stdout():
        ok = _run_fake_step(solver, plan, extrapolation=extrapolation, nlgeom=False)
    assert ok
    assert len(first_res) >= 3
    for i, rn in enumerate(first_res[1:], start=2):  # increments after the first
        assert rn < 1e-9, f"inc {i}: first-assembly residual {rn:.3e} not machine zero"


def contextlib_redirect_stdout():
    import contextlib, io
    return contextlib.redirect_stdout(io.StringIO())


def test_s7_no_mode_estimate_equals_converged_state():
    """With NO extrapolation the increment starts from the converged state
    (estimate == history[-1]); with LINEAR it moves by the extrapolated
    increment. This is the discriminator between the two modes."""
    for mode, expect_move in (("NO", False), ("LINEAR", True)):
        solver, meta = _linear_block_mesh()
        plan = _StretchPlan(solver.mesh, meta, amp=0.02, half_gap=solver._t7_half_gap)
        moves = []
        orig_extrap = solver._apply_extrapolated_estimate

        def spy_extrap(t_next, dt, _orig=orig_extrap, _m=moves):
            hist = solver.history_u[-1].copy()
            _orig(t_next, dt)
            _m.append(float(np.linalg.norm(solver._initial_estimate - hist)))

        solver._apply_extrapolated_estimate = spy_extrap  # type: ignore[method-assign]
        with contextlib_redirect_stdout():
            ok = _run_fake_step(solver, plan, extrapolation=mode, nlgeom=False)
        assert ok
        assert len(moves) >= 3
        if expect_move:
            assert all(v > 0.0 for v in moves[1:]), f"{mode}: estimate did not move"
        else:
            assert all(v == 0.0 for v in moves), f"{mode}: estimate moved without extrapolation"


def test_s7_extrapolation_active_after_first_increment():
    """After the first increment the estimate differs from the converged state
    (the extrapolation actually ran) and respects the new prescribed targets."""
    solver, meta = _linear_block_mesh()
    plan = _plate_rotation_plan(solver, meta, math.radians(10.0))
    captured = {}
    original = solver._apply_extrapolated_estimate

    def spy(t_next, dt):
        before = solver.u.copy()
        original(t_next, dt)
        captured.setdefault("runs", []).append((t_next, before, solver._initial_estimate.copy()))

    solver._apply_extrapolated_estimate = spy  # type: ignore[method-assign]
    assert _run_fake_step(solver, plan, extrapolation="LINEAR")
    runs = captured["runs"]
    assert len(runs) >= 2
    # first increment: no estimate (u unchanged); second: extrapolated
    np.testing.assert_allclose(runs[0][2], runs[0][1], atol=0.0)
    assert np.linalg.norm(runs[1][2] - runs[1][1]) > 0.0


def test_s7_no_equals_linear_solution():
    """NO and LINEAR extrapolation end at the same converged solution."""
    sols = {}
    for mode in ("NO", "LINEAR"):
        solver, meta = _linear_block_mesh()
        plan = _StretchPlan(solver.mesh, meta, amp=0.02, half_gap=solver._t7_half_gap)
        assert _run_fake_step(solver, plan, extrapolation=mode, nlgeom=False)
        sols[mode] = solver.u.copy()
    np.testing.assert_allclose(sols["NO"], sols["LINEAR"], rtol=0.0, atol=1e-10)


def test_s7_prescribed_dofs_carry_target_in_estimate():
    """The initial estimate (test-visible via _initial_estimate) satisfies the
    plan's prescribed DOF targets exactly."""
    solver, meta = _linear_block_mesh()
    plan = _plate_rotation_plan(solver, meta, math.radians(10.0))
    captured = {}
    original = solver._apply_extrapolated_estimate

    def spy(t_next, dt):
        original(t_next, dt)
        captured.setdefault("est", []).append(solver._initial_estimate.copy())
        captured.setdefault("t", []).append(t_next)

    solver._apply_extrapolated_estimate = spy  # type: ignore[method-assign]
    assert _run_fake_step(solver, plan, extrapolation="LINEAR")
    dofs, vals = plan._targets(1.0)
    est = captured["est"][-1]
    np.testing.assert_allclose(est[dofs], vals, rtol=0.0, atol=1e-12)


def test_s7_unequal_dt_formula():
    """LINEAR uses the dt ratio; PARABOLIC is the exact quadratic through the
    last three states for unequal increments (unit-level)."""
    u0 = np.zeros(8)
    u1 = np.array([1.0, 0.1, -0.2, 0.3, 0.4, -0.1, 0.2, 0.0])
    u2 = np.array([1.5, 0.2, -0.1, 0.5, 0.7, -0.2, 0.3, 0.1])
    solver, _ = _linear_block_mesh()
    solver.extrapolation = "LINEAR"
    solver.history_u = [u0.copy(), u1.copy(), u2.copy()]
    solver.history_t = [0.0, 0.4, 1.0]
    # LINEAR: dt=0.6 after dt_prev=0.6 -> 1:1
    est = solver._extrapolate_initial_estimate(1.6, 0.6)
    np.testing.assert_allclose(est, 2 * u2 - u1, rtol=1e-14)
    # LINEAR with a halved dt: half the previous increment
    est = solver._extrapolate_initial_estimate(1.3, 0.3)
    np.testing.assert_allclose(est, u2 + 0.5 * (u2 - u1), rtol=1e-14)
    # PARABOLIC through t=(0, .4, 1.0) evaluated at 1.6: exact quadratic
    solver.extrapolation = "PARABOLIC"
    t_m, t_p, t_n, t_x = 0.0, 0.4, 1.0, 1.6
    l_n = (t_x - t_m) * (t_x - t_p) / ((t_n - t_m) * (t_n - t_p))
    l_p = (t_x - t_m) * (t_x - t_n) / ((t_p - t_m) * (t_p - t_n))
    l_m = (t_x - t_p) * (t_x - t_n) / ((t_m - t_p) * (t_m - t_n))
    est = solver._extrapolate_initial_estimate(1.6, 0.6)
    np.testing.assert_allclose(est, u2 * l_n + u1 * l_p + u0 * l_m, rtol=1e-14)


def test_s7_first_increment_has_no_estimate():
    solver, meta = _linear_block_mesh()
    plan = _plate_rotation_plan(solver, meta, math.radians(10.0))
    seen = {}
    original = solver._apply_extrapolated_estimate

    def spy(t_next, dt):
        original(t_next, dt)
        seen.setdefault("est", []).append(solver._initial_estimate.copy())

    solver._apply_extrapolated_estimate = spy  # type: ignore[method-assign]
    assert _run_fake_step(solver, plan, extrapolation="LINEAR")
    # first increment: estimate == the converged state at t=0 (all zeros)
    np.testing.assert_allclose(seen["est"][0], np.zeros_like(seen["est"][0]), atol=0.0)


# ---------------------------------------------------------------------------
# S7: deck wiring
# ---------------------------------------------------------------------------

def _deck(extrapolation: str | None, controls: str | None) -> str:
    lines = [
        "*HEADING", "T7 extrapolation wiring", "*PART, NAME=B", "*NODE",
        "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
        "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
        "*NSET, NSET=TOP", "2, 3",
        "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
        "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=I1, PART=B", "*END INSTANCE",
        "*END ASSEMBLY",
        "*MATERIAL, NAME=M", "*ELASTIC", "1000.0, 0.3",
    ]
    step_line = "*STEP, NAME=S1, NLGEOM=NO"
    if extrapolation:
        step_line = f"*STEP, NAME=S1, NLGEOM=NO, EXTRAPOLATION={extrapolation}"
    lines.append(step_line)
    if controls:
        # *CONTROLS inside the step context: a step picks up ITS control record
        lines.append(controls)
    lines += ["*STATIC", "0.1, 1.0, 1e-6, 0.2",
              "*BOUNDARY", "I1.TOP, 1, 2, 0.01", "*END STEP"]
    return "\n".join(lines) + "\n"


def test_s7_deck_step_extrapolation_reaches_solver(tmp_path):
    """*STEP, EXTRAPOLATION=NO / LINEAR lands on step.extrapolation and the
    solver's attribute; omitted -> the Abaqus default LINEAR applies."""
    import contextlib, io
    for deck_extrap, expected in (("NO", "NO"), ("LINEAR", "LINEAR"), (None, "LINEAR")):
        path = tmp_path / f"deck_{deck_extrap}.inp"
        path.write_text(_deck(deck_extrap, None))
        _, model = _parse_source(str(path), dim=2, strict=True)
        step = model.steps["S1"]
        assert step.extrapolation == deck_extrap, f"deck value not stored for {deck_extrap}"
        solver, sys2 = model.create_solver2d(step_name="S1")
        with contextlib.redirect_stdout(io.StringIO()):
            solver.solve(step=step, sys=sys2)
        assert solver.extrapolation == expected


def test_s7_deck_line_search_nls_reaches_solver(tmp_path):
    """*CONTROLS, PARAMETERS=LINE SEARCH N^ls wires into line_search_iters;
    a deck without the record leaves N^ls not given (0). (The env-pinned
    A/B default is overridden explicitly here so the test is env-independent.)"""
    import contextlib, io
    path = tmp_path / "deck_ls.inp"
    path.write_text(_deck(None, "*CONTROLS, PARAMETERS=LINE SEARCH\n0,,,"))
    _, model = _parse_source(str(path), dim=2, strict=True)
    step = model.steps["S1"]
    solver, sys2 = model.create_solver2d(step_name="S1")
    solver.line_search_iters = None  # not given, whatever the env pinned
    with contextlib.redirect_stdout(io.StringIO()):
        solver.solve(step=step, sys=sys2)
    assert solver.line_search_iters == 0, "deck N^ls=0 did not reach the solver"

    path2 = tmp_path / "deck_ls2.inp"
    path2.write_text(_deck(None, None))
    _, model2 = _parse_source(str(path2), dim=2, strict=True)
    solver2, sys2b = model2.create_solver2d(step_name="S1")
    solver2.line_search_iters = None
    with contextlib.redirect_stdout(io.StringIO()):
        solver2.solve(step=model2.steps["S1"], sys=sys2b)
    assert solver2.line_search_iters is None, "a deck without the record must leave N^ls not given"


# ---------------------------------------------------------------------------
# S7: inversion fallback
# ---------------------------------------------------------------------------

def test_s7_inversion_falls_back_to_no_extrapolation():
    """An extrapolated state that inverts an element is rejected: the increment
    starts from the CONVERGED state (with the prescribed targets applied) and
    the flag is raised. The inverted estimate is forced deterministically; the
    restored state is a genuinely converged 1-deg increment."""
    config = UnifiedFoldModelConfig(preset="teardrop", dim="2D", elem_case="2D-Opt1")
    config.geometry.width_z = 1.0
    config.mesh.nz_elements = 1
    mesh, meta = GmshMeshGenerator(config).build()
    materials = {
        1: {"E": 4000.0, "nu": 0.30},
        2: {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499},
        3: {"E": 70000.0, "nu": 0.22},
        4: {"E": 200000.0, "nu": 0.30},
    }
    solver = DynamicSolver2D(mesh, materials=materials, nlgeom=True)
    solver.max_du_limit = 1.0
    solver.line_search_iters = 0
    plan1 = _plate_rotation_plan(solver, meta, math.radians(1.0))
    solver._lower_step = lambda step, sys, total_time: plan1  # type: ignore[method-assign]

    # one REAL converged 1-deg increment via the automatic incrementation
    # (full step + LINEAR extrapolation; the first increment pays the cutback
    # cost of the missing predictor, then the extrapolation keeps it going)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ok = solver.solve(step=_FakeStep(plan1, time_period=1.0 / 90.0, extrapolation="LINEAR"),
                          sys=None, output_mgr=None, verbose=False)
    assert ok, "the 1-deg mini fold did not complete"
    u1 = solver.u.copy()
    solver.assemble_system(u1, dt=1.0 / 90.0)
    assert solver.last_assembly_error == 0, "the converged 1-deg state must assemble cleanly"
    u0 = np.zeros(solver.num_dofs, dtype=np.float64)
    t1 = 1.0 / 90.0

    # crafted history; the extrapolation is forced to return an inverted state
    solver.history_u = [u0.copy(), u1.copy()]
    solver.history_t = [0.0, t1]
    t2 = 2.0 * t1
    plan2 = _plate_rotation_plan(solver, meta, math.radians(2.0))
    dofs2, vals2 = plan2._targets(t2)
    solver.fixed_dofs.clear()
    for d, v in zip(dofs2.tolist(), vals2.tolist()):
        solver.fixed_dofs[d] = v

    calls = {"n": 0}
    orig_asm = solver.assemble_system

    def errored_once(u, dt=1.0, **kw):
        # the physical inversion route (element kernel error on the extrapolated
        # state) is exercised in production by the S8 first-increment cutbacks;
        # here the branch is forced deterministically: the FIRST assembly (the
        # one of the estimate itself) reports an element error
        calls["n"] += 1
        if calls["n"] == 1:
            solver.last_assembly_error = 1
            return None, None
        return orig_asm(u, dt=dt, **kw)

    solver.assemble_system = errored_once  # type: ignore[method-assign]
    solver._apply_extrapolated_estimate(t2, t1)
    solver.assemble_system = orig_asm  # type: ignore[method-assign]
    assert getattr(solver, "_extrap_skipped_inversion", False), (
        "the errored estimate was not rejected")
    # the increment starts from the converged state with the targets applied
    np.testing.assert_allclose(solver.u[dofs2], vals2, rtol=0.0, atol=1e-12)
    free = np.ones(len(solver.u), dtype=bool)
    free[dofs2] = False
    np.testing.assert_allclose(solver.u[free], u1[free], rtol=0.0, atol=0.0)
    solver.assemble_system(solver.u, dt=t1)
    assert solver.last_assembly_error == 0, "the restored state must assemble cleanly"


# ---------------------------------------------------------------------------
# S8: teardrop 90 deg through the automatic incrementation (no script estimate)
# ---------------------------------------------------------------------------

def test_s8_teardrop_90deg_deck_style_automatic_increments():
    """solve() + automatic increments + the solver's own full-step/LINEAR
    extrapolation take the teardrop to 90 deg without the script's rigid
    rotation estimate. Oracle (t12): M(90) ~ 2.6398 N mm, symmetric, min_J > 0."""
    config = UnifiedFoldModelConfig(preset="teardrop", dim="2D", elem_case="2D-Opt1")
    config.geometry.width_z = 1.0
    config.mesh.nz_elements = 1
    mesh, meta = GmshMeshGenerator(config).build()
    materials = {
        1: {"E": 4000.0, "nu": 0.30},
        2: {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499},
        3: {"E": 70000.0, "nu": 0.22},
        4: {"E": 200000.0, "nu": 0.30},
    }
    solver = DynamicSolver2D(mesh, materials=materials, nlgeom=True)
    solver.max_du_limit = 1.0
    solver.line_search_iters = 0  # full Newton step (the default is the user's call)
    plan = _plate_rotation_plan(solver, meta, math.radians(90.0))
    ok = _run_fake_step(solver, plan, time_period=1.0, extrapolation="LINEAR")
    assert ok, "the teardrop must reach 90 deg through the automatic incrementation"

    theta = 90.0 * (solver.history_t[-1] / 1.0)
    assert abs(theta - 90.0) < 1e-9, f"reached only {theta:.2f} deg"

    nid_map = mesh.node_id_to_index()
    x = mesh.nodes_array() + solver.u.reshape(-1, 2)
    _, f_int = solver.assemble_system(solver.u, dt=1.0)
    moments = []
    for pivot_key, nodes, sign in (
        ("left_pivot", meta["plate_left_nodes"] + meta["disp_bottom_left_nids"], -1.0),
        ("right_pivot", meta["plate_right_nodes"] + meta["disp_bottom_right_nids"], +1.0),
    ):
        piv = np.asarray(meta[pivot_key][:2], dtype=np.float64)
        m = 0.0
        for nid in set(nodes):
            idx = nid_map[nid]
            dx, dy = x[idx] - piv
            m += dx * f_int[2 * idx + 1] - dy * f_int[2 * idx + 0]
        moments.append(sign * m)
    assert abs(moments[0] - moments[1]) < 1e-6, f"asymmetric: {moments}"
    assert abs(moments[0] - 2.6398) < 0.05, f"M(90) = {moments[0]:.4f}, t12 reference 2.6398"

    # no inverted element at the end (corner Jacobian ratio over the PSA pid 2)
    worst = 1e9
    for el in mesh.elements.values():
        if el.pid != 2:
            continue
        c4 = np.array([[mesh.nodes[n].x, mesh.nodes[n].y] for n in el.node_ids])
        u8 = np.array([solver.u[2 * nid_map[n] + k] for n in el.node_ids for k in (0, 1)])
        xx = c4 + u8.reshape(4, 2)
        for xi, eta in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            dN = np.array([
                [-0.25 * (1 - eta), 0.25 * (1 - eta), 0.25 * (1 + eta), -0.25 * (1 + eta)],
                [-0.25 * (1 - xi), -0.25 * (1 + xi), 0.25 * (1 + xi), 0.25 * (1 - xi)]])
            det0 = float(np.linalg.det(dN @ c4))
            worst = min(worst, float(np.linalg.det(dN @ xx)) / det0)
    assert worst > 0.0, f"PSA inverted: min corner J ratio {worst:.4f}"
