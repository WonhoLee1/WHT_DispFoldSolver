"""A14: 2D solid elements must honour *SOLID SECTION out-of-plane thickness.

Acceptance (task sheet):
- Unit element, prescribed top displacement: reaction ratio R(t)/R(1) == t (1e-12)
  for CPE3/4/4R/4I/4H/6/6M/8/8R.
- Face pressure (also follower, NLGEOM): displacement independent of t (load and
  stiffness share the same t), reaction scales with t.
- Two stacked parts with different thicknesses (0.5 / 2.0, series): reaction and
  interface displacement match the series solution.
- Contact (hard, automatic stiffness): displacement and CPRESS independent of t,
  total force scales with t.
- Tangent: K(t) == t * K(1); FD error at t=2 stays at the t=1 level.
"""
from __future__ import annotations

import contextlib
import io
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor

E_MOD = 1000.0

# Node layouts on the unit square. Returns (nodes, conn, bottom_ids, top_ids, fix_ux_id)
_LAYOUTS = {
    "CPE4": ([(0, 0), (1, 0), (1, 1), (0, 1)], [1, 2, 3, 4]),
    "CPE4I": ([(0, 0), (1, 0), (1, 1), (0, 1)], [1, 2, 3, 4]),
    "CPE4R": ([(0, 0), (1, 0), (1, 1), (0, 1)], [1, 2, 3, 4]),
    "CPE4H": ([(0, 0), (1, 0), (1, 1), (0, 1)], [1, 2, 3, 4]),
    "CPE3": ([(0, 0), (1, 0), (1, 1)], [1, 2, 3]),
    "CPE6": ([(0, 0), (1, 0), (1, 1), (0.5, 0), (1, 0.5), (0.5, 0.5)], [1, 2, 3, 4, 5, 6]),
    "CPE6M": ([(0, 0), (1, 0), (1, 1), (0.5, 0), (1, 0.5), (0.5, 0.5)], [1, 2, 3, 4, 5, 6]),
    "CPE8": ([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)],
             [1, 2, 3, 4, 5, 6, 7, 8]),
    "CPE8R": ([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)],
              [1, 2, 3, 4, 5, 6, 7, 8]),
}


def _unit_deck(tmp_path, etype, thickness, mode="disp"):
    coords, conn = _LAYOUTS[etype]
    bot = [i + 1 for i, (x, y) in enumerate(coords) if y == 0.0]
    top = [i + 1 for i, (x, y) in enumerate(coords) if y == 1.0]
    lines = ["*HEADING", f"unit {etype}", "*PART, NAME=P1", "*NODE"]
    lines += [f"{i + 1}, {x!r}, {y!r}" for i, (x, y) in enumerate(coords)]
    lines += [f"*ELEMENT, TYPE={etype}, ELSET=E1", ", ".join(map(str, [1, *conn]))]
    lines += ["*NSET, NSET=BOT", ", ".join(map(str, bot)),
              "*NSET, NSET=TOP", ", ".join(map(str, top)),
              "*SOLID SECTION, ELSET=E1, MATERIAL=M", f"{thickness},", "*END PART",
              "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
              "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3"]
    if mode == "disp":
        lines += ["*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
                  "*BOUNDARY", "S1.BOT, 2, 2, 0.0", "S1.BOT, 1, 1, 0.0",
                  "S1.TOP, 1, 2, 0.0", "S1.TOP, 2, 2, 0.001", "*END STEP"]
    elif mode in ("press", "press_nl"):
        nl = "YES" if mode == "press_nl" else "NO"
        lines += [f"*STEP, NAME=S1, NLGEOM={nl}", "*STATIC", "0.5, 1.0, 1e-5, 0.5",
                  "*BOUNDARY", "S1.BOT, 1, 2, 0.0",
                  "*DLOAD", "E1, P3, -1.0", "*END STEP"]
    else:
        raise ValueError(mode)
    path = tmp_path / f"unit_{etype}_{mode}_{thickness}.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path), bot, top


def _run(path):
    _, model = _parse_source(path, dim=2, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=2)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for name, step in model.steps.items():
            assert ex.execute_step(step, from_parent_checkpoint=True), name
    return ex


def _top_reaction(ex, top_ids):
    s, sys = ex.solver, ex.sys
    return sum(float(s.f_int[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)]) for g in top_ids)


def _top_disp(ex, top_ids):
    s, sys = ex.solver, ex.sys
    return max(abs(float(s.u[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2)])) for g in top_ids)


@pytest.mark.parametrize("etype", ["CPE4", "CPE4I", "CPE4R", "CPE4H", "CPE3", "CPE6", "CPE6M", "CPE8", "CPE8R"])
@pytest.mark.parametrize("thickness", [0.5, 2.0])
def test_reaction_scales_with_thickness(tmp_path, etype, thickness):
    path1, _bot, top = _unit_deck(tmp_path, etype, 1.0)
    r1 = _top_reaction(_run(path1), top)
    patht, _b, _t = _unit_deck(tmp_path, etype, thickness)
    rt = _top_reaction(_run(patht), top)
    assert rt == pytest.approx(r1 * thickness, rel=1e-12)


@pytest.mark.parametrize("mode", ["press", "press_nl"])
@pytest.mark.parametrize("thickness", [0.5, 2.0])
def test_pressure_displacement_thickness_independent(tmp_path, mode, thickness):
    path1, _bot, top = _unit_deck(tmp_path, "CPE4", 1.0, mode=mode)
    ex1 = _run(path1)
    u1, r1 = _top_disp(ex1, top), _top_reaction(ex1, top)
    patht, _b, _t = _unit_deck(tmp_path, "CPE4", thickness, mode=mode)
    ext = _run(patht)
    ut, rt = _top_disp(ext, top), _top_reaction(ext, top)
    assert ut == pytest.approx(u1, rel=1e-12)          # load and stiffness share t
    assert rt == pytest.approx(r1 * thickness, rel=1e-12)


def _series_deck(tmp_path, t_bottom, t_top):
    # Two unit CPE4 stacked in y: bottom y in [0,1], top y in [1,2]; shared nodes 3,4.
    lines = ["*HEADING", "series stack", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "5, 1.0, 2.0", "6, 0.0, 2.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E_LO", "1, 1, 2, 3, 4",
             "*ELEMENT, TYPE=CPE4, ELSET=E_HI", "2, 4, 3, 5, 6",
             "*NSET, NSET=BOT", "1, 2", "*NSET, NSET=MID", "3, 4", "*NSET, NSET=TOP", "5, 6",
             "*SOLID SECTION, ELSET=E_LO, MATERIAL=M", f"{t_bottom},",
             "*SOLID SECTION, ELSET=E_HI, MATERIAL=M", f"{t_top},",
             "*END PART", "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1",
             "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.BOT, 2, 2, 0.0", "S1.BOT, 1, 1, 0.0",
             "S1.MID, 1, 1, 0.0", "S1.TOP, 1, 2, 0.0",
             "S1.TOP, 2, 2, 0.002", "*END STEP"]
    path = tmp_path / "series.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_series_two_thicknesses(tmp_path):
    # Reference stiffness k1 (t=1) from the unit test deck.
    p1, _b, top1 = _unit_deck(tmp_path, "CPE4", 1.0)
    k1 = _top_reaction(_run(p1), top1) / 0.001
    ex = _run(_series_deck(tmp_path, 0.5, 2.0))
    s, sys = ex.solver, ex.sys
    r_top = _top_reaction(ex, [5, 6])
    u_mid = float(s.u[sys.dof_map.global_dof(int(sys.nid_to_idx[3]), 2)])
    k_lo, k_hi = k1 * 0.5, k1 * 2.0
    k_series = 1.0 / (1.0 / k_lo + 1.0 / k_hi)
    assert r_top == pytest.approx(k_series * 0.002, rel=1e-9)
    # interface fraction: u_mid / U = (1/k_lo) / (1/k_lo + 1/k_hi)
    frac = (1.0 / k_lo) / (1.0 / k_lo + 1.0 / k_hi)
    assert u_mid == pytest.approx(0.002 * frac, rel=1e-9)


def test_tangent_scales_with_thickness(tmp_path):
    p1, _b, _t = _unit_deck(tmp_path, "CPE4", 1.0)
    p2, _b2, _t2 = _unit_deck(tmp_path, "CPE4", 2.0)
    ex1, ex2 = _run(p1), _run(p2)
    K1, _f1 = ex1.solver.assemble_system(ex1.solver.u.copy())
    K2, _f2 = ex2.solver.assemble_system(ex2.solver.u.copy())
    np.testing.assert_allclose((K2 - 2.0 * K1).toarray(), 0.0, atol=1e-9)
    # FD check: the t=2 tangent error must be at the t=1 level (acceptance wording).
    def _fd_relerr(ex, K):
        u = ex.solver.u.copy()
        rng = np.random.default_rng(0)
        v = rng.standard_normal(len(u))
        v /= np.linalg.norm(v)
        eps = 1e-6
        _K, f0 = ex.solver.assemble_system(u)
        _K, f1 = ex.solver.assemble_system(u + eps * v)
        fd = (np.asarray(f1) - np.asarray(f0)) / eps
        kv = np.asarray(K @ v).ravel()
        free = np.ones(len(u), dtype=bool)
        if ex.solver.fixed_dofs:
            free[list(ex.solver.fixed_dofs.keys())] = False
        return float(np.linalg.norm((kv - fd)[free]) / max(np.linalg.norm(fd[free]), 1e-300))

    rel1 = _fd_relerr(ex1, K1)
    rel2 = _fd_relerr(ex2, K2)
    assert rel2 < max(3.0 * rel1, rel1 + 1e-6)


def _box_part(name, lo, hi, n, thick):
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
    return lines + [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", f"{thick},"]


def _contact_deck(tmp_path, thickness):
    lines = ["*HEADING", "contact thickness", *_box_part("SOFT", (0, 0), (1, 1), (2, 2), thickness), "*END PART",
             *_box_part("BASE", (-1, -1), (2, 0), (3, 1), thickness), "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE",
             "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3",
             "*SURFACE INTERACTION, NAME=INT", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD",
             "*FRICTION", "0.0",
             "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.ALL, 1, 2",
             "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.5, 1.0, 1e-5, 0.5",
             "*BOUNDARY", "S1.TOP, 1, 1", "S1.TOP, 2, 2, -0.02", "*END STEP"]
    path = tmp_path / f"contact_{thickness}.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("thickness", [0.5, 2.0])
def test_contact_force_scales_cpress_invariant(tmp_path, thickness):
    from dispsolver.output.contact_fields import recover_contact_fields

    def measure(t):
        ex = _run(_contact_deck(tmp_path, t))
        s, sys = ex.solver, ex.sys
        base = sys.global_nsets["B1.ALL"]
        fy = sum(float(s.f_int[sys.dof_map.global_dof(int(n), 2)]) for n in base)
        cp = recover_contact_fields(s, ["CPRESS"], dim=2)["CPRESS"].data
        return fy, float(np.nanmax(cp))

    fy1, cp1 = measure(1.0)
    fyt, cpt = measure(thickness)
    assert fyt == pytest.approx(fy1 * thickness, rel=1e-9)
    assert cpt == pytest.approx(cp1, rel=1e-9)


def test_gravity_runs_in_2d():
    # A19 supersedes the former refusal: 2D body/gravity loads now run through
    # step_plan (see tests/test_a19_body_force_2d.py for the full acceptance set).
    lines = ["*HEADING", "grav", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*NSET, NSET=ALL", "1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3", "*DENSITY", "1.0",
             "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0",
             "*BOUNDARY", "S1.ALL, 1, 2, 0.0",
             "*DLOAD", "E1, GRAV, 9.81, 0.0, -1.0, 0.0", "*END STEP"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "g.inp"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _m, model = _parse_source(str(p), dim=2, strict=True)
        ex = MultiStepExecutor(model, verbose=False, dim=2)
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            for _name, step in model.steps.items():
                assert ex.execute_step(step, from_parent_checkpoint=True)
        # rho=1, g=9.81, unit area, t=1: applied Fy sums to -9.81.
        plan = ex.solver._lower_step(model.steps["S1"], ex.sys)
        import numpy as _np
        f = plan.f_ext(1.0, _np.zeros(ex.solver.num_dofs))
        assert float(f[1::2].sum()) == pytest.approx(-9.81, rel=1e-12)


@pytest.mark.parametrize("thickness", [0.5, 2.0])
def test_thermal_force_scales_with_thickness(tmp_path, thickness):
    lines = ["*HEADING", "th", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 1.0", "4, 0.0, 1.0",
             "*ELEMENT, TYPE=CPE4, ELSET=E1", "1, 1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "{thickness},", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3", "*EXPANSION", "0.01"]

    def fth(t):
        path = tmp_path / f"th_{t}.inp"
        path.write_text("\n".join(lines).replace("{thickness}", str(t)) + "\n", encoding="utf-8")
        _m, model = _parse_source(str(path), dim=2, strict=True)
        solver, _sys = model.create_solver2d()
        solver.set_temperature(100.0, ref_temp=0.0)
        return float(np.linalg.norm(solver.compute_thermal_load_vector()))

    assert fth(thickness) == pytest.approx(fth(1.0) * thickness, rel=1e-12)


def test_coh2d4_deck_thickness_reaches_props9(tmp_path):
    lines = ["*HEADING", "coh", "*PART, NAME=P1", "*NODE",
             "1, 0.0, 0.0", "2, 1.0, 0.0", "3, 1.0, 0.1", "4, 0.0, 0.1",
             "*ELEMENT, TYPE=COH2D4, ELSET=E1", "1, 1, 2, 3, 4",
             "*SOLID SECTION, ELSET=E1, MATERIAL=M", "2.0,", "*END PART",
             "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, 0.3"]
    path = tmp_path / "coh.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _m, model = _parse_source(str(path), dim=2, strict=True)
    solver, _sys = model.create_solver2d()
    assert solver.elem_props[0, 9] == pytest.approx(2.0, rel=1e-12)
    # kernel output is NOT scaled on top of props[9]
    assert solver._elem_thickness[0] == 1.0


def test_legacy_solver_adopts_mesh_thickness_map():
    from dispsolver.material.plastic import J2Plasticity
    from dispsolver.mesh.mesh import Mesh
    from dispsolver.solver.dynamic import DynamicSolver

    m = Mesh()
    m.add_node(0, 0.0, 0.0); m.add_node(1, 1.0, 0.0); m.add_node(2, 1.0, 1.0); m.add_node(3, 0.0, 1.0)
    m.add_element(0, [0, 1, 2, 3], "QUAD4", pid=0)
    m.thickness_by_pid = {0: 2.0}
    mat = J2Plasticity(E=4000.0, nu=0.3, sigma_y0=80.0, H=620.0)
    s = DynamicSolver(m, {0: mat}, rho=1000.0, material_params={}, constraints=[],
                      element_type="Q4", mode="quasistatic")
    assert s._elem_thickness[0] == pytest.approx(2.0)
    s2 = DynamicSolver(m, {0: mat}, rho=1000.0, material_params={}, constraints=[],
                       element_type="Q4", mode="quasistatic", section_thickness=0.5)
    assert s2._elem_thickness[0] == pytest.approx(0.5)
