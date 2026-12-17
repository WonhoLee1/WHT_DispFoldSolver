"""C3D10M patent formulation (US 6,044,210) acceptance tests.

Oracles: material_dispatch_3d at uniform strain, C3D8 reference element,
closed-form shares (face pressure 1/12 corner / 1/4 mid; body weights
V/32 corner, 7V/48 mid), Lame-free rigid modes, FD of the condensed element.
"""
from __future__ import annotations

import numpy as np
import pytest

from dispsolver.loads.integration import body_force_weights, face_pressure_forces
from dispsolver.material.resolve import resolve_material
from dispsolver.material3d.numba_materials import get_default_sdv_count, material_dispatch_3d
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

E_MOD, NU, SY = 1000.0, 0.3, 2.0
ELASTIC = {"E": E_MOD, "nu": NU}
J2_PERFECT = {"E": E_MOD, "nu": NU, "yield_stress": SY, "hardening_modulus": 0.0}
J2_HARD = {"E": E_MOD, "nu": NU, "yield_stress": SY, "hardening_modulus": 150.0}

CORNERS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]


def _tet10_coords(F=None):
    pts = [np.array(c, dtype=np.float64) for c in CORNERS]
    if F is not None:
        pts = [F @ p for p in pts]
    coords = list(pts)
    for a, b in EDGES:
        coords.append(0.5 * (pts[a] + pts[b]))
    return np.array(coords)


def _tet_mesh(etype, F=None):
    m = Mesh3D()
    X = _tet10_coords(F)
    for i, p in enumerate(X, start=1):
        m.add_node(i, float(p[0]), float(p[1]), float(p[2]))
    m.add_element(1, list(range(1, 11)), etype, pid=1)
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
    return np.array([H[0, 0], H[1, 1], H[2, 2],
                     H[0, 1] + H[1, 0], H[1, 2] + H[2, 1], H[0, 2] + H[2, 0]], dtype=np.float64)


def _sigma_mat(s):
    return np.array([[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]], dtype=np.float64)


def _oracle(mat, eps_vec):
    mid, props = resolve_material(mat, 3, "c3d10m")
    sdv = np.zeros(max(1, get_default_sdv_count(mid)), dtype=np.float64)
    s, _C, _sdv, err = material_dispatch_3d(mid, props, sdv, eps_vec, np.eye(3), 1.0 + float(np.sum(eps_vec[:3])), 1.0)
    assert err == 0
    return _sigma_mat(s)


def _run_uniform(mesh, mat, H, nlgeom=False):
    solver = DynamicSolver3D(mesh, nlgeom=nlgeom, materials={1: mat})
    X = mesh.nodes_array()
    nid_to_idx = mesh.node_id_to_index()
    vol = float(X[:, 0].max() * X[:, 1].max() * X[:, 2].max()) if len(X) == 8 else 1.0 / 6.0
    if len(X) == 8:
        vol = 1.0
    for nid, node in mesh.nodes.items():
        idx = nid_to_idx[nid]
        up = H @ np.array([node.x, node.y, node.z])
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
    sdvs0 = solver.elem_sdvs.copy()
    conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
    assert conv
    sdvs_after = solver.elem_sdvs.copy()
    solver.elem_sdvs[:] = sdvs0
    _K, f = solver.assemble_system(solver.u, dt=1.0, update_state=False)
    solver.elem_sdvs[:] = sdvs_after
    sigma_avg = (np.asarray(f).reshape(-1, 3).T @ X) / vol
    return sigma_avg, solver, sdvs_after


def test_rigid_translation_zero_force():
    mesh = _tet_mesh("C3D10M")
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: ELASTIC})
    u = np.tile(np.array([0.3, -0.2, 0.1]), 10)
    _K, f = solver.assemble_system(u, dt=1.0, update_state=False)
    assert float(np.linalg.norm(np.asarray(f).ravel())) < 1e-9


def test_rigid_rotation_zero_force_cr():
    mesh = _tet_mesh("C3D10M")
    solver = DynamicSolver3D(mesh, nlgeom=True, materials={1: J2_HARD})
    X = mesh.nodes_array()
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0.0],
                  [np.sin(th), np.cos(th), 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    Xc = X.mean(axis=0)
    nid_to_idx = mesh.node_id_to_index()
    for nid, node in mesh.nodes.items():
        idx = nid_to_idx[nid]
        up = (R - np.eye(3)) @ (np.array([node.x, node.y, node.z]) - Xc)
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
    conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
    assert conv
    _K, f = solver.assemble_system(solver.u, dt=1.0, update_state=False)
    assert float(np.linalg.norm(np.asarray(f).ravel())) < 1e-6


def test_single_element_eigenvalues():
    mesh = _tet_mesh("C3D10M")
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: ELASTIC})
    K, _f = solver.assemble_system(np.zeros(solver.num_dofs), dt=1.0, update_state=False)
    Kd = np.asarray(K.todense())
    w = np.linalg.eigvalsh(0.5 * (Kd + Kd.T))
    wmax = w.max()
    assert np.all(w[:6] > -1e-8 * wmax) and np.all(w[:6] < 1e-8 * wmax), w[:6]
    assert w[6] > 1e-4 * wmax, f"spurious zero modes beyond rigid 6: {w[:10]}"


RANDOM_H = np.array([[0.008, 0.006, -0.004],
                     [0.005, -0.003, 0.007],
                     [0.002, 0.003, 0.005]], dtype=np.float64)


@pytest.mark.parametrize("mat", [ELASTIC, J2_HARD, J2_PERFECT], ids=["elastic", "j2hard", "j2perfect"])
def test_uniform_strain_matches_c3d8_and_oracle(mat):
    # distorted (affine-transformed) tet: patch-exact uniform strain
    F_aff = np.array([[1.1, 0.12, -0.04], [0.03, 0.9, 0.1], [-0.06, 0.08, 1.05]], dtype=np.float64)
    mesh_m = _tet_mesh("C3D10M", F=F_aff)
    sig_m, _, _ = _run_uniform(mesh_m, mat, RANDOM_H)
    sig_8, _, _ = _run_uniform(_hex8_mesh(), mat, RANDOM_H)
    vol_aff = abs(np.linalg.det(F_aff)) / 6.0
    # sigma_avg in _run_uniform used vol=1/6 for tet: rescale to the affine volume
    sig_m = sig_m * (1.0 / 6.0) / vol_aff
    sig_ora = _oracle(mat, _eps_vec(RANDOM_H))
    assert np.allclose(sig_m, sig_ora, rtol=1e-9, atol=1e-11), f"vs oracle:\n{sig_m}\n{sig_ora}"
    assert np.allclose(sig_m, sig_8, rtol=1e-9, atol=1e-11), f"vs C3D8:\n{sig_m}\n{sig_8}"


def test_simple_shear_perfect_plasticity():
    H = np.zeros((3, 3))
    H[0, 1] = H[1, 0] = 0.01
    sig, _, _ = _run_uniform(_tet_mesh("C3D10M"), J2_PERFECT, H)
    assert sig[0, 1] == pytest.approx(SY / np.sqrt(3.0), rel=1e-9)


def test_fd_tangent_after_condensation():
    # elastic: centred FD, random directions
    mesh = _tet_mesh("C3D10M")
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: ELASTIC})
    K, _f = solver.assemble_system(np.zeros(solver.num_dofs), dt=1.0, update_state=False)
    rng = np.random.default_rng(5)
    worst = 0.0
    for _t in range(3):
        v = rng.standard_normal(solver.num_dofs)
        v /= np.linalg.norm(v)
        eps = 1e-7
        _Kp, fp = solver.assemble_system(eps * v, dt=1.0, update_state=False)
        _Km, fm = solver.assemble_system(-eps * v, dt=1.0, update_state=False)
        fd = (np.asarray(fp).ravel() - np.asarray(fm).ravel()) / (2 * eps)
        kv = np.asarray(K @ v).ravel()
        worst = max(worst, float(np.linalg.norm(kv - fd) / max(np.linalg.norm(fd), 1e-300)))
    assert worst < 1e-6, f"elastic FD relerr {worst:.3e}"

    # plastic: forward FD along the loading direction from the pre-step SDVs
    mesh = _tet_mesh("C3D10M")
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: J2_HARD})
    nid_to_idx = mesh.node_id_to_index()
    for nid, node in mesh.nodes.items():
        idx = nid_to_idx[nid]
        up = RANDOM_H @ np.array([node.x, node.y, node.z])
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(up[d]))
    sdvs0 = solver.elem_sdvs.copy()
    conv, _ = solver.solve_step(dt=1.0, tol=1e-11, max_iters=30)
    assert conv
    solver.elem_sdvs[:] = sdvs0
    u = solver.u.copy()
    K, f0 = solver.assemble_system(u, dt=1.0, update_state=False)
    v = u / np.linalg.norm(u)
    eps = 1e-8 * np.linalg.norm(u)
    _Kp, fp = solver.assemble_system(u + eps * v, dt=1.0, update_state=False)
    fd = (np.asarray(fp).ravel() - np.asarray(f0).ravel()) / eps
    kv = np.asarray(K @ v).ravel()
    rel = float(np.linalg.norm(kv - fd) / max(np.linalg.norm(fd), 1e-300))
    assert rel < 1e-6, f"plastic FD relerr {rel:.3e}"


def test_face_pressure_weights_12_4():
    X = _tet10_coords()
    loc, forces = face_pressure_forces(X, "C3D10M", 1, 2.0)
    mags = np.linalg.norm(forces, axis=1)
    # face 1 of the unit tet: area 0.5, total force = p*A = 1.0
    assert mags[0] == pytest.approx(1 / 12, rel=1e-12)
    assert mags[3] == pytest.approx(1 / 4, rel=1e-12)
    assert mags.sum() == pytest.approx(1.0, rel=1e-12)


def test_body_weights_shares():
    X = _tet10_coords()
    w = body_force_weights(X, "C3D10M")
    V = 1.0 / 6.0
    assert np.allclose(w[:4], V / 32, rtol=1e-12), w
    assert np.allclose(w[4:], 7 * V / 48, rtol=1e-12), w
    assert float(w.sum()) == pytest.approx(V, rel=1e-12)
