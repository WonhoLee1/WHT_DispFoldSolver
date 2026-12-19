"""A19: 2D body forces (BX/BY/GRAV) in DynamicSolver2D via step_plan.

Acceptance:
- Total force == t * rho * g * A (1e-12); BX/BY likewise t * b * A.
- Gravity column: sigma_yy = rho*g*(H-y) in the confined column, top
  displacement matches the closed-form integral.
- Distorted mesh patch: total force and first moment match the exact integrals.
- CAX4 gravity: ring volume 2*pi*int r dA (analytic rectangle).
- GRAV without *DENSITY raises like 3D; BZ refused in 2D; CENTRIF refused at parse.
- OP=NEW replaces previous DLOADs; amplitude scales the same vector.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor

E_MOD, NU, RHO, GACC = 1000.0, 0.3, 2.0, 10.0
LAM = E_MOD * NU / ((1 + NU) * (1 - 2 * NU))
MU = E_MOD / (2 * (1 + NU))


def _write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _run(path):
    _m, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for name, step in model.steps.items():
            assert ex.execute_step(step, from_parent_checkpoint=True), name
    return ex


def _column_deck(tmp_path, thick=1.0, ny=8, density=RHO, op_new_second=None, amplitude=None):
    W, H = 1.0, 8.0
    nx = 1
    ny_total = ny
    node = lambda i, j: 1 + i + (nx + 1) * j
    lines = ["*HEADING", "gravity column", "*PART, NAME=P1", "*NODE"]
    for j in range(ny_total + 1):
        for i in range(nx + 1):
            lines.append(f"{node(i, j)}, {i * W!r}, {j * H / ny_total!r}")
    lines += ["*ELEMENT, TYPE=CPE4, ELSET=E1"]
    for j in range(ny_total):
        for i in range(nx):
            e = 1 + i + nx * j
            lines.append(f"{e}, {node(i, j)}, {node(i + 1, j)}, {node(i + 1, j + 1)}, {node(i, j + 1)}")
    bot = [node(i, 0) for i in range(nx + 1)]
    top = [node(i, ny_total) for i in range(nx + 1)]
    alln = [node(i, j) for j in range(ny_total + 1) for i in range(nx + 1)]
    lines += ["*NSET, NSET=BOT", ", ".join(map(str, bot)),
              "*NSET, NSET=TOP", ", ".join(map(str, top)),
              "*NSET, NSET=ALL", ", ".join(map(str, alln)),
              "*SOLID SECTION, ELSET=E1, MATERIAL=M", f"{thick},", "*END PART",
              "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
              "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}"]
    if density is not None:
        lines += ["*DENSITY", f"{density}"]
    grav_line = f"E1, GRAV, {GACC}, 0.0, -1.0, 0.0"
    amp_kw = f", AMPLITUDE={amplitude}" if amplitude else ""
    if amplitude:
        lines += [f"*AMPLITUDE, NAME={amplitude}, TIME=TOTAL TIME", "0.0, 0.0, 1.0, 2.0"]
    lines += ["*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
              "*BOUNDARY", "S1.ALL, 1, 1, 0.0", "S1.BOT, 2, 2, 0.0",
              f"*DLOAD{amp_kw}", grav_line, "*END STEP"]
    if op_new_second is not None:
        lines += ["*STEP, NAME=S2, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
                  "*BOUNDARY", "S1.ALL, 1, 1, 0.0", "S1.BOT, 2, 2, 0.0",
                  "*DLOAD, OP=NEW", f"E1, GRAV, {op_new_second}, 0.0, -1.0, 0.0", "*END STEP"]
    path = _write(tmp_path, f"column_{thick}.inp", lines)
    return path, bot, top, float(W * H)


@pytest.mark.parametrize("thick", [1.0, 2.0])
def test_gravity_column_reaction_and_top_displacement(tmp_path, thick):
    path, bot, top, area = _column_deck(tmp_path, thick=thick)
    ex = _run(path)
    s, sys = ex.solver, ex.sys
    # Support reaction counts the body force applied directly at the fixed nodes too:
    # R = f_int - f_ext at uy-fixed DOFs.
    plan = s._lower_step(ex.model.steps["S1"], sys)
    fe = plan.f_ext(1.0, s.u.copy())
    r_bot = sum(float(s.f_int[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]
                      - fe[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in bot)
    assert abs(r_bot) == pytest.approx(thick * RHO * GACC * area, rel=1e-12)
    H = 8.0
    u_top = max(float(s.u[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in top)
    u_exact = -RHO * GACC * H * H / (2.0 * (LAM + 2 * MU))
    assert u_top == pytest.approx(u_exact, rel=1e-9)


def test_gravity_no_density_raises(tmp_path):
    path, _b, _t, _a = _column_deck(tmp_path, density=None)
    _m, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no \\*DENSITY"):
            for _name, step in model.steps.items():
                ex.execute_step(step, from_parent_checkpoint=True)


@pytest.mark.parametrize("label,value,comp", [("BX", 3.0, 1), ("BY", -2.0, 2)])
def test_bx_by_total_force(tmp_path, label, value, comp):
    thick = 1.5
    lines = ["*HEADING", "body", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*NSET, NSET=BOT", "1, 2",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", f"{thick},", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.BOT, 2, 2, 0.0", "S1.BOT, 1, 1, 0.0",
             "*DLOAD", f"E1, {label}, {value}", "*END STEP"]
    ex = _run(_write(tmp_path, f"body_{label}.inp", lines))
    s, sys = ex.solver, ex.sys
    # plan-level exactness: lower again and sum f_ext
    plan = s._lower_step(ex.model.steps["S1"], sys)
    f = plan.f_ext(1.0, np.zeros(s.num_dofs))
    total = sum(float(f[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), comp)]) for g in (1, 2, 3, 4))
    assert total == pytest.approx(value * thick * 1.0, rel=1e-12)


def test_bz_refused_in_2d(tmp_path):
    lines = ["*HEADING", "bz", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*NSET, NSET=ALL", "1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.ALL, 1, 2, 0.0",
             "*DLOAD", "E1, BZ, 1.0", "*END STEP"]
    path = _write(tmp_path, "bz.inp", lines)
    _m, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        with pytest.raises(NotImplementedError):
            for _name, step in model.steps.items():
                ex.execute_step(step, from_parent_checkpoint=True)


def test_centrif_refused_at_parse(tmp_path):
    lines = ["*HEADING", "cent", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*DLOAD", "E1, CENTRIF, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0", "*END STEP"]
    path = _write(tmp_path, "cent.inp", lines)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _r, model = _parse_source(path, dim=2, strict=True)
    assert any("CENTRIF" in str(w.message) for w in caught)
    applied = [ld for ld in model.steps["S1"].loads.values()
               if type(ld).__name__ in ("BodyForce", "Gravity")]
    assert applied == []


def test_distorted_patch_first_moment(tmp_path):
    # Trapezoid element; BY body force: sum Fy == by*t*A and sum fy*x == by*t*int x dA (exact).
    thick, by = 1.5, -2.0
    # trapezoid (0,0),(2,0),(1.5,1),(0.5,1): area = (2+1)/2*1 = 1.5; int x dA = xbar*A, xbar=1 by symmetry
    lines = ["*HEADING", "trap", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 2.0, 0.0", "3, 1.5, 1.0", "4, 0.5, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", f"{thick},", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}", "*DENSITY", f"{RHO}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.P1, 1, 2, 0.0",
             "*DLOAD", f"E1, BY, {by}", "*END STEP"]
    lines = [l.replace("S1.P1, 1, 2, 0.0", "S1.BOT, 1, 2, 0.0") for l in lines]
    lines.insert(lines.index("*SOLID SECTION, ELSET=E1, MATERIAL=M"), "*NSET, NSET=BOT\n1, 2")
    path = _write(tmp_path, "trap.inp", lines)
    _m, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    ex.initialize_solver()
    s, sys = ex.solver, ex.sys
    plan = s._lower_step(model.steps["S1"], sys)
    f = plan.f_ext(1.0, np.zeros(s.num_dofs))
    xs = {1: 0.0, 2: 2.0, 3: 1.5, 4: 0.5}
    fy = {g: float(f[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in (1, 2, 3, 4)}
    area = 1.5
    assert sum(fy.values()) == pytest.approx(by * thick * area, rel=1e-12)
    assert sum(fy[g] * xs[g] for g in fy) == pytest.approx(by * thick * area * 1.0, rel=1e-12)


def test_cax_gravity_ring_volume(tmp_path):
    lines = ["*HEADING", "cax", "*PART, NAME=P1", "*NODE",
             "1, 1.0, 0.0", "2, 2.0, 0.0", "3, 2.0, 1.0", "4, 1.0, 1.0",
             "*ELEMENT, TYPE=CAX4, ELSET=E1", "1, 1, 2, 3, 4",
             "*NSET, NSET=BOT", "1, 2",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}", "*DENSITY", f"{RHO}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.BOT, 2, 2, 0.0", "S1.BOT, 1, 1, 0.0",
             "*DLOAD", f"E1, GRAV, {GACC}, 0.0, -1.0, 0.0", "*END STEP"]
    # Plan-level check: the executor builds the solver with the default
    # NLGEOM=True, under which CAX kernels refuse at construction (pre-existing);
    # create_solver2d(step_name=...) takes NLGEOM from the step instead.
    path = _write(tmp_path, "cax.inp", lines)
    _m, model = _parse_source(path, dim=2, strict=True)
    solver, sys = model.create_solver2d(step_name="S1")
    plan = solver._lower_step(model.steps["S1"], sys)
    f = plan.f_ext(1.0, np.zeros(solver.num_dofs))
    fy_total = sum(float(f[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in (1, 2, 3, 4))
    expected = RHO * GACC * 2 * np.pi * 1.5  # ring volume = 2*pi * rbar * A, A=1, rbar=1.5
    assert fy_total == pytest.approx(-expected, rel=1e-12)


def test_amplitude_scales_gravity_vector(tmp_path):
    lines = ["*HEADING", "amp", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 8.0", "4, 0.0, 8.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*NSET, NSET=ALL", "1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*AMPLITUDE, NAME=AMP", "0.0, 0.0, 1.0, 2.0",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}", "*DENSITY", f"{RHO}",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.ALL, 1, 2, 0.0",
             "*DLOAD, AMPLITUDE=AMP", f"E1, GRAV, {GACC}, 0.0, -1.0, 0.0", "*END STEP"]
    path = _write(tmp_path, "amp.inp", lines)
    _m, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    ex.initialize_solver()
    model.steps["S1"].parent_model = model
    s, sys = ex.solver, ex.sys
    plan = s._lower_step(model.steps["S1"], sys)
    total_w = RHO * GACC * 8.0  # rho*g*A, A=8
    for t, amp in ((0.0, 0.0), (0.5, 1.0), (1.0, 2.0)):
        f = plan.f_ext(t, np.zeros(s.num_dofs))
        assert float(f[1::2].sum()) == pytest.approx(-amp * total_w, rel=1e-12)


def test_op_new_replaces_gravity(tmp_path):
    path, bot, _top, area = _column_deck(tmp_path, op_new_second=5.0)
    ex = _run(path)
    s, sys = ex.solver, ex.sys
    plan = s._lower_step(ex.model.steps["S2"], sys)
    fe = plan.f_ext(1.0, s.u.copy())
    r_bot = sum(float(s.f_int[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]
                      - fe[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in bot)
    assert abs(r_bot) == pytest.approx(RHO * 5.0 * area, rel=1e-9)


@pytest.mark.parametrize("direction, ok", [("0., -1.", True), ("0., -1., 0.", True), ("", False), ("0., 0.", False)])
def test_gravity_direction_with_omitted_components(direction, ok):
    """Omitted trailing components are zero, so a 2D deck may give two; no direction at all is an error."""
    from dispsolver.io.abaqus_reader import _parse_source
    text = "\n".join(["*NODE", "1, 0., 0.", "2, 1., 0.", "3, 1., 1.", "4, 0., 1.", "*ELEMENT, TYPE=CPE4, ELSET=E",
                      "1, 1, 2, 3, 4", "*SOLID SECTION, ELSET=E, MATERIAL=M", "1.,", "*MATERIAL, NAME=M", "*DENSITY", "2.,",
                      "*ELASTIC", "1000., 0.3", "*STEP, NAME=S", "*STATIC", "1., 1.", "*DLOAD", f"E, GRAV, 10., {direction}",
                      "*END STEP"]) + "\n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, model = _parse_source(text, dim=2)
    loads = list(model.steps["S"].loads.values())
    assert len(loads) == (1 if ok else 0)
    if ok:
        assert (loads[0].entity.comp1, loads[0].entity.comp2, loads[0].entity.comp3) == (0.0, -10.0, 0.0)
