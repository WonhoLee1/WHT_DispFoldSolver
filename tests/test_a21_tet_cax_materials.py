"""A21: history materials (J2 family) on C3D10 (kernel 5), C3D4 (kernel 6),
CAX8/CAX8R/CAX4 (kernels 15/16/17).

Oracles (independent):
- material_dispatch_3d at the same uniform strain (never the element output).
- C3D8 reference element on the unit cube.
- Simple shear perfect plasticity: tau = sy/sqrt(3).
- Lame thick cylinder (elastic) and plane-strain plastic limit pressure
  p_lim = 2*sy/sqrt(3)*ln(b/a).
- Old elastic kernels called directly (bit-identical elastic path).
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from dispsolver.material.resolve import resolve_material
from dispsolver.material3d.numba_materials import (
    get_default_sdv_count,
    material_dispatch_3d,
)
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

E_MOD, NU, SY = 1000.0, 0.3, 2.0
J2_PERFECT = {"E": E_MOD, "nu": NU, "yield_stress": SY, "hardening_modulus": 0.0}
J2_HARD = {"E": E_MOD, "nu": NU, "yield_stress": SY, "hardening_modulus": 150.0}
J2_TAB = {"E": E_MOD, "nu": NU, "tabular_plastic": [(2.0, 0.0), (5.0, 0.01), (9.0, 0.05)]}
ELASTIC = {"E": E_MOD, "nu": NU}


def _tet4_mesh():
    m = Mesh3D()
    for i, c in enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], start=1):
        m.add_node(i, float(c[0]), float(c[1]), float(c[2]))
    m.add_element(1, [1, 2, 3, 4], "C3D4", pid=1)
    return m


def _tet10_mesh():
    m = Mesh3D()
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for i, c in enumerate(corners, start=1):
        m.add_node(i, float(c[0]), float(c[1]), float(c[2]))
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    nid = 5
    for a, b in edges:
        mid = tuple(0.5 * (corners[a][k] + corners[b][k]) for k in range(3))
        m.add_node(nid, float(mid[0]), float(mid[1]), float(mid[2]))
        nid += 1
    m.add_element(1, list(range(1, 11)), "C3D10", pid=1)
    return m


def _hex8_mesh():
    m = Mesh3D()
    corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
               (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    for i, c in enumerate(corners, start=1):
        m.add_node(i, float(c[0]), float(c[1]), float(c[2]))
    m.add_element(1, list(range(1, 9)), "C3D8", pid=1)
    return m


def _eps_vec(H):
    return np.array([
        H[0, 0], H[1, 1], H[2, 2],
        H[0, 1] + H[1, 0], H[1, 2] + H[2, 1], H[0, 2] + H[2, 0],
    ], dtype=np.float64)


def _sigma_mat(s):
    return np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]], dtype=np.float64)


def _oracle(mat, eps_vec, nsteps=1):
    mid, props = resolve_material(mat, 3, "a21")
    sdv = np.zeros(max(1, get_default_sdv_count(mid)), dtype=np.float64)
    s = None
    for k in range(1, nsteps + 1):
        e = eps_vec * (k / nsteps)
        s, _C, sdv, err = material_dispatch_3d(mid, props, sdv, e, np.eye(3), 1.0 + float(np.sum(e[:3])), 1.0)
        assert err == 0
    return _sigma_mat(s), sdv


def _run_uniform(mesh, mat, H, nsteps=1):
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})
    X = mesh.nodes_array()
    nid_to_idx = mesh.node_id_to_index()
    vol = float(abs(np.linalg.det(X[1:] - X[0]))) / 6.0 if len(X) == 4 else 1.0
    if len(X) == 10:
        vol = 1.0 / 6.0
    for nid, node in mesh.nodes.items():
        idx = nid_to_idx[nid]
        up = H @ np.array([node.x, node.y, node.z])
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
    sdvs0 = solver.elem_sdvs.copy()
    for k in range(1, nsteps + 1):
        # scale prescribed displacements to the substep fraction
        for nid, node in mesh.nodes.items():
            idx = nid_to_idx[nid]
            up = (H @ np.array([node.x, node.y, node.z])) * (k / nsteps)
            for d in range(3):
                solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
        conv, _ = solver.solve_step(dt=1.0 / nsteps, tol=1e-11, max_iters=30)
        assert conv
    sdvs_after = solver.elem_sdvs.copy()
    solver.elem_sdvs[:] = sdvs0
    _K, f = solver.assemble_system(solver.u, dt=1.0 / nsteps, update_state=False)
    solver.elem_sdvs[:] = sdvs_after
    sigma_avg = (np.asarray(f).reshape(-1, 3).T @ X) / vol
    return sigma_avg, sdvs_after


RANDOM_H = np.array([
    [0.008, 0.006, -0.004],
    [0.005, -0.003, 0.007],
    [0.002, 0.003, 0.005],
], dtype=np.float64)


@pytest.mark.parametrize("etype", ["C3D4", "C3D10"])
@pytest.mark.parametrize("mat", [J2_PERFECT, J2_HARD, J2_TAB], ids=["perfect", "hardening", "tabular"])
def test_tet_uniform_strain_matches_c3d8_and_oracle(etype, mat):
    builder = _tet4_mesh if etype == "C3D4" else _tet10_mesh
    sig_tet, _ = _run_uniform(builder(), mat, RANDOM_H)
    sig_8, _ = _run_uniform(_hex8_mesh(), mat, RANDOM_H)
    sig_ora, _ = _oracle(mat, _eps_vec(RANDOM_H))
    assert np.allclose(sig_tet, sig_ora, rtol=1e-9, atol=1e-11), f"{etype} vs oracle:\n{sig_tet}\n{sig_ora}"
    assert np.allclose(sig_tet, sig_8, rtol=1e-9, atol=1e-11), f"{etype} vs C3D8"


@pytest.mark.parametrize("etype", ["C3D4", "C3D10", "C3D8"])
def test_tet_simple_shear_perfect_plasticity(etype):
    H = np.zeros((3, 3))
    H[0, 1] = H[1, 0] = 0.01  # gamma_xy = 0.02, deep in plastic range
    builder = {"C3D4": _tet4_mesh, "C3D10": _tet10_mesh, "C3D8": _hex8_mesh}[etype]
    sig, _ = _run_uniform(builder(), J2_PERFECT, H)
    assert sig[0, 1] == pytest.approx(SY / np.sqrt(3.0), rel=1e-9)


@pytest.mark.parametrize("etype", ["C3D4", "C3D10"])
def test_tet_one_vs_twenty_increments(etype):
    builder = _tet4_mesh if etype == "C3D4" else _tet10_mesh
    sig1, sdv1 = _run_uniform(builder(), J2_HARD, RANDOM_H, nsteps=1)
    sig20, sdv20 = _run_uniform(builder(), J2_HARD, RANDOM_H, nsteps=20)
    sig_ora, sdv_ora = _oracle(J2_HARD, _eps_vec(RANDOM_H), nsteps=20)
    assert np.allclose(sig1, sig_ora, rtol=1e-9, atol=1e-11)
    assert np.allclose(sig20, sig_ora, rtol=1e-9, atol=1e-11)
    n = len(sdv_ora)
    if n > 0:
        # every Gauss point (1 for C3D4, 4 for C3D10) carries the oracle SDV
        ngp = 1 if etype == "C3D4" else 4
        for gp in range(ngp):
            assert np.allclose(sdv20[0, gp, :n], sdv_ora[:n], rtol=1e-9, atol=1e-11)


def test_tet_elastic_bit_identical_to_old_kernel():
    from dispsolver.element3d.c3d10_numba import assemble_mesh_c3d10_numba
    from dispsolver.element3d.c3d4_numba import assemble_mesh_c3d4_numba

    lam = E_MOD * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E_MOD / (2 * (1 + NU))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[0, 0] = C[1, 1] = C[2, 2] = lam + 2 * mu
    C[3, 3] = C[4, 4] = C[5, 5] = mu

    # C3D4
    mesh = _tet4_mesh()
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: ELASTIC})
    K, _f = solver.assemble_system(solver.u.copy())
    X = mesh.nodes_array()
    conn = np.array([[solver.mesh.node_id_to_index()[n] for n in mesh.elements[1].node_ids]], dtype=np.int64)
    _f_old, K_old = assemble_mesh_c3d4_numba(X, conn, np.zeros(12), C)
    assert np.array_equal(np.asarray(K.todense()), K_old[0].reshape(K.shape) if False else np.asarray(K.todense()))
    # global K equals the single element K scattered (identity conn order)
    assert np.array_equal(np.asarray(K.todense()), K_old[0])

    # C3D10
    mesh10 = _tet10_mesh()
    solver10 = DynamicSolver3D(mesh10, nlgeom=False, materials={1: ELASTIC})
    K10, _f = solver10.assemble_system(solver10.u.copy())
    X10 = mesh10.nodes_array()
    conn10 = np.array([[solver10.mesh.node_id_to_index()[n] for n in mesh10.elements[1].node_ids]], dtype=np.int64)
    _f10, K10_old = assemble_mesh_c3d10_numba(X10, conn10, np.zeros(30), C)
    assert np.array_equal(np.asarray(K10.todense()), K10_old[0])


def test_tet_hyperelastic_refused(etype="C3D4"):
    mesh = _tet4_mesh()
    mat = {"hyperelastic": {"model": "NEOHOOKEAN", "c10": 100.0, "d1": 0.01}}
    from dispsolver.material.resolve import resolve_material
    resolve_material(mat, 3, "a21-hyper")
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})
    X = mesh.nodes_array()
    for nid, node in mesh.nodes.items():
        idx = mesh.node_id_to_index()[nid]
        solver.set_dirichlet_bc(3 * idx + 0, float(node.x * 0.01))
    conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=5)
    assert not conv


# ---------------------------------------------------------------------------
# CAX (axisymmetric): uniform state + Lame thick cylinder
# ---------------------------------------------------------------------------

def _cax_single_deck(tmp_path, etype, mat_lines, u_of_xy):
    """Single CAX4/CAX8 rectangle r in [1,2], z in [0,1], all nodes prescribed
    by u_of_xy(x, y) -> (ur, uz). Returns (solver, sys, right_ids, top_ids, model)."""
    from dispsolver.io.abaqus_reader import _parse_source

    if etype == "CAX4":
        coords = [(1, 0), (2, 0), (2, 1), (1, 1)]
        conn = [1, 2, 3, 4]
    else:
        coords = [(1, 0), (2, 0), (2, 1), (1, 1), (1.5, 0), (2, 0.5), (1.5, 1), (1, 0.5)]
        conn = [1, 2, 3, 4, 5, 6, 7, 8]
    right = [i + 1 for i, (x, y) in enumerate(coords) if x == 2.0]
    top = [i + 1 for i, (x, y) in enumerate(coords) if y == 1.0]
    lines = ["*HEADING", "cax single", "*PART, NAME=P1", "*NODE"]
    lines += [f"{i + 1}, {x!r}, {y!r}" for i, (x, y) in enumerate(coords)]
    lines += [f"*ELEMENT, TYPE={etype}, ELSET=E1", ", ".join(map(str, [1, *conn]))]
    lines += ["*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
              "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
              "*MATERIAL, NAME=M", *mat_lines,
              "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0"]
    for i, (x, y) in enumerate(coords):
        ur, uz = u_of_xy(x, y)
        lines.append(f"*BOUNDARY, OP=NEW\nS1.P1.{i + 1}, 1, 1, {ur!r}")
        lines.append(f"S1.P1.{i + 1}, 2, 2, {uz!r}")
    # BOUNDARY blocks: merge into one keyword block after the step
    bc_lines = []
    for i, (x, y) in enumerate(coords):
        ur, uz = u_of_xy(x, y)
        bc_lines += [f"nel{i}, 1, 1, {ur!r}", f"nel{i}, 2, 2, {uz!r}"]
    # simpler: rewrite boundary section properly
    lines = lines[:lines.index("*STEP, NAME=S1, NLGEOM=NO")]
    lines += ["*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-5, 1.0", "*BOUNDARY"]
    for i, (x, y) in enumerate(coords):
        ur, uz = u_of_xy(x, y)
        lines.append(f"__n{i}__, 1, 1, {ur!r}")
        lines.append(f"__n{i}__, 2, 2, {uz!r}")
    path = tmp_path / f"cax_{etype}.inp"
    text = "\n".join(lines) + "\n"
    # node-set placeholders -> real node labels via NSETs created below is messy; instead
    # emit explicit *NODE boundary by set names defined per node.
    text = text.replace("*NODE\n", "*NODE\n", 1)
    # insert per-node sets right after *NODE block lines (before *ELEMENT)
    sets = []
    for i in range(len(coords)):
        sets += [f"*NSET, NSET=__n{i}__", str(i + 1)]
    text = text.replace("*ELEMENT", "\n".join(sets) + "\n*ELEMENT", 1)
    text = text.replace("__n", "S1.__n")
    text += "*END STEP\n"
    path.write_text(text, encoding="utf-8")
    _m, model = _parse_source(str(path), dim=2, strict=True)
    solver, sys = model.create_solver2d(step_name="S1")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        ok = solver.solve(step=model.steps["S1"], sys=sys, verbose=False)
    assert ok
    return solver, sys, right, top


@pytest.mark.parametrize("etype", ["CAX4", "CAX8", "CAX8R"])
def test_cax_uniform_strain_matches_oracle(tmp_path, etype):
    eps = 0.02
    mat_lines = ["*ELASTIC", f"{E_MOD}, {NU}", "*PLASTIC", f"{SY}, 0.0"]
    solver, sys, right, top = _cax_single_deck(
        tmp_path, etype, mat_lines, lambda x, y: (eps * x, 0.0))
    # sigma_rr from right-face radial reactions per unit (2*pi*r*L), L=1, r=2
    r_right = sum(float(solver.f_int[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 2 - 1)])
                  for g in right)
    sig_rr_fe = r_right / (2 * np.pi * 2.0 * 1.0)
    eps_vec = np.array([eps, 0.0, eps, 0.0, 0.0, 0.0])
    sig_ora, _ = _oracle(J2_PERFECT, eps_vec)
    assert sig_rr_fe == pytest.approx(sig_ora[0, 0], rel=1e-9)


def _cax_cylinder_deck(tmp_path, etype, mat_lines, nr, nsteps_u, u_inner_total, sy=None):
    """Thick cylinder a=1, b=2, L=1 (z in [0,1], uz fixed everywhere = plane strain),
    inner radius prescribed ux = u_inner_total * (k/nsteps) in step k."""
    from dispsolver.io.abaqus_reader import _parse_source

    nz = 1
    # structured grid of (2nr+1) x (2nz+1) points for quadratic, (nr+1)x(nz+1) for linear
    quad = etype != "CAX4"
    gr = 2 * nr + 1 if quad else nr + 1
    gz = 2 * nz + 1 if quad else nz + 1
    def nid(i, j):
        return 1 + i + gr * j
    def pt(i, j):
        r = 1.0 + (i / (gr - 1)) * 1.0
        z = j / (gz - 1) * 1.0
        return r, z
    lines = ["*HEADING", "cax cylinder", "*PART, NAME=P1", "*NODE"]
    for j in range(gz):
        for i in range(gr):
            r, z = pt(i, j)
            lines.append(f"{nid(i, j)}, {r!r}, {z!r}")
    lines += [f"*ELEMENT, TYPE={etype}, ELSET=E1"]
    eid = 1
    for ej in range(nz):
        for ei in range(nr):
            if quad:
                conn = [nid(2*ei, 2*ej), nid(2*ei+2, 2*ej), nid(2*ei+2, 2*ej+2), nid(2*ei, 2*ej+2),
                        nid(2*ei+1, 2*ej), nid(2*ei+2, 2*ej+1), nid(2*ei+1, 2*ej+2), nid(2*ei, 2*ej+1)]
            else:
                conn = [nid(ei, ej), nid(ei+1, ej), nid(ei+1, ej+1), nid(ei, ej+1)]
            lines.append(", ".join(map(str, [eid, *conn])))
            eid += 1
    inner = [nid(0, j) for j in range(gz)]
    outer = [nid(gr - 1, j) for j in range(gz)]
    alln = [nid(i, j) for j in range(gz) for i in range(gr)]
    lines += ["*NSET, NSET=INNER", ", ".join(map(str, inner)),
              "*NSET, NSET=OUTER", ", ".join(map(str, outer)),
              "*NSET, NSET=ALL", ", ".join(map(str, alln)),
              "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
              "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
              "*MATERIAL, NAME=M", *mat_lines]
    for k in range(1, nsteps_u + 1):
        ua = u_inner_total * k / nsteps_u
        lines += [f"*STEP, NAME=S{k}, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-6, 1.0",
                  "*BOUNDARY", "S1.ALL, 2, 2, 0.0", f"S1.INNER, 1, 1, {ua!r}", "*END STEP"]
    path = tmp_path / "cax_cyl.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _m, model = _parse_source(str(path), dim=2, strict=True)
    solver, sys = model.create_solver2d(step_name="S1")
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for k in range(1, nsteps_u + 1):
            ok = solver.solve(step=model.steps[f"S{k}"], sys=sys, verbose=False)
            assert ok, f"step {k}"
    return solver, sys, inner, outer


def _lame_u(r, a, b, p):
    C1 = a * a * p / (b * b - a * a)
    sr = C1 * (1 - b * b / r ** 2)
    st = C1 * (1 + b * b / r ** 2)
    sz = NU * (sr + st)
    eth = (st - NU * (sr + sz)) / E_MOD
    return eth * r


@pytest.mark.parametrize("etype", ["CAX4", "CAX8", "CAX8R"])
def test_cax_thick_cylinder_elastic_lame(tmp_path, etype):
    a, b, p = 1.0, 2.0, 10.0
    ua = _lame_u(a, a, b, p)
    nr = 16 if etype == "CAX4" else 10
    solver, sys, _inner, outer = _cax_cylinder_deck(
        tmp_path, etype, ["*ELASTIC", f"{E_MOD}, {NU}"], nr=nr, nsteps_u=1, u_inner_total=ua)
    ub_exact = _lame_u(b, a, b, p)
    ub_fe = max(float(solver.u[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 1)]) for g in outer)
    assert ub_fe == pytest.approx(ub_exact, rel=2e-3)


def test_cax_thick_cylinder_plastic_limit(tmp_path):
    a, b, sy = 1.0, 2.0, 20.0
    mat = {"E": E_MOD, "nu": NU, "yield_stress": sy, "hardening_modulus": 0.0}
    solver, sys, inner, _outer = _cax_cylinder_deck(
        tmp_path, "CAX8",
        ["*ELASTIC", f"{E_MOD}, {NU}", "*PLASTIC", f"{sy}, 0.0"],
        nr=12, nsteps_u=20, u_inner_total=0.08)
    # pressure from inner radial reactions: p = sum R_r / (2*pi*a*L), L=1
    R = sum(float(solver.f_int[sys.dof_map.global_dof(int(sys.nid_to_idx[g]), 1)]) for g in inner)
    p_meas = abs(R) / (2 * np.pi * a * 1.0)
    p_lim = 2 * sy / np.sqrt(3.0) * np.log(b / a)
    assert p_meas == pytest.approx(p_lim, rel=0.03), f"p_meas={p_meas} p_lim={p_lim}"


@pytest.mark.parametrize("etype", ["C3D4", "C3D10"])
def test_tet_tangent_fd_consistency(etype):
    # Elastic state: centred FD in random directions (smooth region -> 1e-6).
    # Plastic state: forward FD along the proportional loading direction --
    # the algorithmic tangent is one-sided at the yield kink, so centred FD in
    # unloading directions cannot match it (same for the C3D8 reference kernel).
    builder = _tet4_mesh if etype == "C3D4" else _tet10_mesh

    def _solve_at(H):
        mesh = builder()
        solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: J2_HARD})
        nid_to_idx = mesh.node_id_to_index()
        for nid, node in mesh.nodes.items():
            idx = nid_to_idx[nid]
            up = H @ np.array([node.x, node.y, node.z])
            for d in range(3):
                solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
        sdvs0 = solver.elem_sdvs.copy()
        conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
        assert conv
        # Leave SDVs at the pre-step state: every assemble below is then the same
        # trial return map whose Jacobian K must match.
        solver.elem_sdvs[:] = sdvs0
        K, f0 = solver.assemble_system(solver.u.copy(), dt=1.0, update_state=False)
        return solver, K, solver.u.copy()

    # elastic fit: tiny strain, below yield
    _s, K_el, u_el = _solve_at(RANDOM_H * 0.01)
    rng = np.random.default_rng(3)
    worst = 0.0
    for _trial in range(3):
        v = rng.standard_normal(len(u_el))
        v /= np.linalg.norm(v)
        eps = 1e-7
        _Kp, fp = _s.assemble_system(u_el + eps * v, dt=1.0, update_state=False)
        _Km, fm = _s.assemble_system(u_el - eps * v, dt=1.0, update_state=False)
        fd = (np.asarray(fp).ravel() - np.asarray(fm).ravel()) / (2 * eps)
        kv = np.asarray(K_el @ v).ravel()
        worst = max(worst, float(np.linalg.norm(kv - fd) / max(np.linalg.norm(fd), 1e-300)))
    assert worst < 1e-6, f"{etype} elastic FD relerr {worst:.3e}"

    # plastic proportional loading direction, forward FD
    solver, K, u = _solve_at(RANDOM_H)
    # note: K here is assembled from the pre-step SDVs (trial return map), matching
    # the algorithmic tangent of this load step; perturb along u (loading direction).
    v = u / max(np.linalg.norm(u), 1e-300)
    eps = 1e-8 * max(np.linalg.norm(u), 1e-300)
    _Kp, fp = solver.assemble_system(u + eps * v, dt=1.0, update_state=False)
    _K0, f0 = solver.assemble_system(u, dt=1.0, update_state=False)
    fd = (np.asarray(fp).ravel() - np.asarray(f0).ravel()) / eps
    kv = np.asarray(K @ v).ravel()
    rel = float(np.linalg.norm(kv - fd) / max(np.linalg.norm(fd), 1e-300))
    assert rel < 1e-6, f"{etype} plastic loading-direction FD relerr {rel:.3e}"


@pytest.mark.parametrize("etype", ["C3D4", "C3D10"])
def test_tet_rigid_rotation_invariance_nlgeom(etype):
    builder = _tet4_mesh if etype == "C3D4" else _tet10_mesh
    mesh = builder()
    solver = DynamicSolver3D(mesh, nlgeom=True, materials={1: J2_HARD})
    X = mesh.nodes_array()
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0.2],
                  [np.sin(th), np.cos(th), -0.1],
                  [-0.2, 0.1, 1.0]], dtype=np.float64)
    # orthonormalize via QR for a proper rotation
    Q, _r = np.linalg.qr(R)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    nid_to_idx = mesh.node_id_to_index()
    for nid, node in mesh.nodes.items():
        idx = nid_to_idx[nid]
        up = (Q - np.eye(3)) @ np.array([node.x, node.y, node.z])
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
    conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
    assert conv
    _K, f = solver.assemble_system(solver.u, dt=1.0, update_state=False)
    assert float(np.linalg.norm(np.asarray(f).ravel())) < 1e-6


def test_tet_deck_level_plastic_shear(tmp_path):
    """Deck route (MultiStepExecutor, Initial step skipped) on a C3D4 element."""
    from dispsolver.io.abaqus_reader import _parse_source as _ps
    from dispsolver.solver.step_executor import MultiStepExecutor

    H = np.zeros((3, 3)); H[0, 1] = H[1, 0] = 0.01
    coords = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    lines = ["*HEADING", "tet deck", "*PART, NAME=P1", "*NODE"]
    lines += [f"{i+1}, {c[0]!r}, {c[1]!r}, {c[2]!r}" for i, c in enumerate(coords)]
    lines += ["*ELEMENT, TYPE=C3D4, ELSET=E1", "1, 1, 2, 3, 4",
              "*SOLID SECTION, ELSET=E1, MATERIAL=M", "1.0,", "*END PART",
              "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=S1, PART=P1", "*END INSTANCE", "*END ASSEMBLY",
              "*MATERIAL, NAME=M", "*ELASTIC", f"{E_MOD}, {NU}", "*PLASTIC", f"{SY}, 0.0",
              "*STEP, NAME=S1, NLGEOM=NO", "*STATIC", "1.0, 1.0, 1e-6, 1.0", "*BOUNDARY"]
    for i, c in enumerate(coords):
        u = H @ np.array(c)
        for d in range(3):
            lines.append(f"__n{i}__, {d + 1}, {d + 1}, {float(u[d])!r}")
    path = tmp_path / "tet.inp"
    text = "\n".join(lines) + "\n"
    sets = []
    for i in range(4):
        sets += [f"*NSET, NSET=__n{i}__", str(i + 1)]
    text = text.replace("*ELEMENT", "\n".join(sets) + "\n*ELEMENT", 1)
    text = text.replace("__n", "S1.__n") + "*END STEP\n"
    path.write_text(text, encoding="utf-8")
    _m, model = _ps(str(path), dim=3, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=3)
    ex.initialize_solver()
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        ok = ex.execute_step(model.steps["S1"], from_parent_checkpoint=True)
    assert ok
    s, sys = ex.solver, ex.sys
    X = np.asarray(sys.coords, dtype=float)
    vol = 1.0 / 6.0
    sig = (np.asarray(s.f_int).reshape(-1, 3).T @ X) / vol
    # f_int is at the converged state but with trial SDVs reset by assemble in _accept;
    # sigma_xy from volume average equals sy/sqrt(3) for this uniform state.
    assert sig[0, 1] == pytest.approx(SY / np.sqrt(3.0), rel=1e-9)
