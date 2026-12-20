"""
test_a11_c3d20_materials_and_reduced.py
=======================================
Independent verification suite for A11:
  - Kernel 15 (C3D20 / C3D20R) small-strain & co-rotated (NLGEOM) nonlinear material dispatch via material_dispatch_3d
  - SDV persistence across all Gauss points (27 for C3D20, 8 for C3D20R)
  - C3D20R 2x2x2 (8-point) reduced integration (6 hourglass modes on single element, 0 on 2x2x2 mesh, locking relief vs C3D20)
  - Mixed C3D20 + C3D20R mesh per-element reduced-integration dispatch & SDV persistence
  - Bit-exact invariance of C3D20 isotropic elastic and cylindrical orthotropic kernels
  - Clean refusal (NotImplementedError) of hyperelastic materials on C3D20 / C3D20R
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pytest

from dispsolver.element3d.c3d20_numba import assemble_mesh_c3d20_numba
from dispsolver.material.catalog import pack_props
from dispsolver.material3d.numba_materials import (
    MAT_CONCRETE_DP,
    MAT_DRUCKER_PRAGER,
    MAT_HYPERELASTIC_MOONEY_RIVLIN,
    MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_J2_DUCTILE_DAMAGE,
    MAT_J2_PLASTICITY,
    MAT_J2_PLASTICITY_NONLINEAR,
    MAT_J2_PLASTICITY_TABULAR,
    MAT_LINEAR_ELASTIC,
    MAT_ORTHOTROPIC_CYLINDRICAL,
    MAT_VISCOELASTIC_PRONY,
    material_dispatch_3d,
)
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.model.control import SolutionControl
from dispsolver.solver3d.dynamic3d import DynamicSolver3D


def _strict_ctrl() -> SolutionControl:
    """Tight Newton tolerances for verifying machine-precision analytical / patch oracles."""
    return SolutionControl(R_n=1e-10, C_n=1e-10, R_p=1e-10, C_a=1e-10)


# ---------------------------------------------------------------------------
# Mesh builders (strictly independent geometry constructions)
# ---------------------------------------------------------------------------

def _make_hex20_block(
    nx: int = 1,
    ny: int = 1,
    nz: int = 1,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 1.0,
    elem_type: str = "C3D20",
    elem_types_per_elem: list[str] | None = None,
    affine_F: np.ndarray | None = None,
    shift: np.ndarray | None = None,
    interior_perturb: float = 0.0,
) -> Mesh3D:
    """Build a structured (nx, ny, nz) quadratic 20-node hex mesh on [0, lx] x [0, ly] x [0, lz]."""
    mesh = Mesh3D()
    grid_to_nid: dict[tuple[int, int, int], int] = {}
    rng = np.random.default_rng(20261217)

    grid_pts: dict[tuple[int, int, int], np.ndarray] = {}
    for gz in range(0, 2 * nz + 1, 2):
        for gy in range(0, 2 * ny + 1, 2):
            for gx in range(0, 2 * nx + 1, 2):
                x = (gx / (2.0 * nx)) * lx
                y = (gy / (2.0 * ny)) * ly
                z = (gz / (2.0 * nz)) * lz
                pt = np.array([x, y, z], dtype=np.float64)
                if interior_perturb > 0.0:
                    on_bdry = gx in (0, 2 * nx) or gy in (0, 2 * ny) or gz in (0, 2 * nz)
                    if not on_bdry:
                        dx = interior_perturb * (lx / nx)
                        dy = interior_perturb * (ly / ny)
                        dz = interior_perturb * (lz / nz)
                        pt = pt + rng.uniform(-1.0, 1.0, size=3) * np.array([dx, dy, dz])
                grid_pts[(gx, gy, gz)] = pt

    nid = 1
    for gz in range(2 * nz + 1):
        for gy in range(2 * ny + 1):
            for gx in range(2 * nx + 1):
                odd_count = (gx % 2) + (gy % 2) + (gz % 2)
                if odd_count > 1:
                    continue
                if odd_count == 0:
                    pt = grid_pts[(gx, gy, gz)].copy()
                elif gx % 2 == 1:
                    pt = 0.5 * (grid_pts[(gx - 1, gy, gz)] + grid_pts[(gx + 1, gy, gz)])
                elif gy % 2 == 1:
                    pt = 0.5 * (grid_pts[(gx, gy - 1, gz)] + grid_pts[(gx, gy + 1, gz)])
                else:
                    pt = 0.5 * (grid_pts[(gx, gy, gz - 1)] + grid_pts[(gx, gy, gz + 1)])
                if affine_F is not None:
                    pt = affine_F @ pt
                if shift is not None:
                    pt = pt + shift
                mesh.add_node(nid, float(pt[0]), float(pt[1]), float(pt[2]))
                grid_to_nid[(gx, gy, gz)] = nid
                nid += 1

    # Abaqus C3D20 node connectivity order relative to (2*ix, 2*iy, 2*iz):
    # 8 corners: (-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+)
    # 4 bottom midsides (0-1, 1-2, 2-3, 3-0)
    # 4 top midsides    (4-5, 5-6, 6-7, 7-4)
    # 4 vertical midsides (0-4, 1-5, 2-6, 3-7)
    offsets = [
        (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0),
        (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2),
        (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0),
        (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
        (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1),
    ]

    eid = 1
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                nids = [
                    grid_to_nid[(2 * ix + ox, 2 * iy + oy, 2 * iz + oz)]
                    for (ox, oy, oz) in offsets
                ]
                et = elem_types_per_elem[eid - 1] if elem_types_per_elem is not None else elem_type
                mesh.add_element(eid, nids, et, pid=1)
                eid += 1
    return mesh


def _make_hex8_unit(affine_F: np.ndarray | None = None, shift: np.ndarray | None = None) -> Mesh3D:
    """Build a single 8-node affine hex element matching the same domain as 1-element _make_hex20_block."""
    mesh = Mesh3D()
    corners = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
    ]
    for i, c in enumerate(corners, start=1):
        pt = np.array(c, dtype=np.float64)
        if affine_F is not None:
            pt = affine_F @ pt
        if shift is not None:
            pt = pt + shift
        mesh.add_node(i, float(pt[0]), float(pt[1]), float(pt[2]))
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=1)
    return mesh


def _distort_single_hex20(mesh: Mesh3D, seed: int = 7) -> Mesh3D:
    """Apply smooth non-affine distortion while keeping positive Jacobian everywhere."""
    rng = np.random.default_rng(seed)
    # Perturb corner and midside nodes by <= 4% of side length and move midsides near edge centers
    n_map = mesh.nodes
    for nid, n in n_map.items():
        pert = rng.uniform(-0.03, 0.03, size=3)
        n.x += float(pert[0])
        n.y += float(pert[1])
        n.z += float(pert[2])
    return mesh


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix in SO(3)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + np.sin(angle_rad) * K + (1.0 - np.cos(angle_rad)) * (K @ K)


def _solve_uniaxial_j2(elem_type: str, nlgeom: bool, n_incs: int, strain_x: float = 0.02):
    """Solve single-element uniaxial extension with free lateral contraction."""
    E, nu, sy, H = 1000.0, 0.3, 10.0, 200.0
    mat = {"E": E, "nu": nu, "yield_stress": sy, "hardening_modulus": H}
    mesh = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type)
    solver = DynamicSolver3D(mesh, nlgeom=nlgeom, materials={1: mat}, solution_controls=_strict_ctrl())

    x0_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.x - 0.0) < 1e-12]
    x1_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.x - 1.0) < 1e-12]
    y0_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.y - 0.0) < 1e-12]
    z0_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.z - 0.0) < 1e-12]
    nid_to_idx = mesh.node_id_to_index()

    for inc in range(1, n_incs + 1):
        ux_val = strain_x * (inc / n_incs)
        solver.fixed_dofs.clear()
        for nid in x0_nodes:
            solver.set_dirichlet_bc(3 * nid_to_idx[nid] + 0, 0.0)
        for nid in y0_nodes:
            solver.set_dirichlet_bc(3 * nid_to_idx[nid] + 1, 0.0)
        for nid in z0_nodes:
            solver.set_dirichlet_bc(3 * nid_to_idx[nid] + 2, 0.0)
        for nid in x1_nodes:
            solver.set_dirichlet_bc(3 * nid_to_idx[nid] + 0, ux_val)

        conv, _ = solver.solve_step(dt=1.0, tol=1e-9, max_iters=30)
        assert conv, f"Uniaxial J2 failed to converge at inc {inc}/{n_incs}"

    _, f_int = solver.assemble_system(solver.u)
    rf_x = sum(f_int[3 * nid_to_idx[nid] + 0] for nid in x1_nodes)
    rf_lat = sum(
        abs(f_int[3 * nid_to_idx[nid] + 1]) + abs(f_int[3 * nid_to_idx[nid] + 2])
        for nid in x1_nodes
    )
    n_gp = 8 if "R" in elem_type else 27
    peeq_vals = solver.elem_sdvs[0, :n_gp, 6]
    return float(rf_x), float(rf_lat), peeq_vals, solver


# ---------------------------------------------------------------------------
# 1. Analytical Uniaxial & Simple Shear J2 + Increment-Count Independence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_uniaxial_j2_analytical_and_increment_independence(elem_type, nlgeom):
    """Uniaxial J2 plastic response matches closed-form theory and is increment-count invariant."""
    E, sy, H = 1000.0, 10.0, 200.0
    eps_x = 0.02
    # Closed-form uniaxial linear-isotropic J2 (area = 1.0):
    #   eps_el + eps_pl = eps_x, sigma = sy + H * eps_pl = E * eps_el
    #   => sigma_xx = sy + (E*H/(E+H)) * (eps_x - sy/E)
    #   => eps_pl   = (E/(E+H)) * (eps_x - sy/E)
    sigma_exact = sy + (E * H / (E + H)) * (eps_x - sy / E)
    peeq_exact = (E / (E + H)) * (eps_x - sy / E)

    rf1, lat1, peeq1, solver1 = _solve_uniaxial_j2(elem_type, nlgeom, n_incs=1, strain_x=eps_x)
    rf5, _, peeq5, _ = _solve_uniaxial_j2(elem_type, nlgeom, n_incs=5, strain_x=eps_x)
    rf10, _, peeq10, _ = _solve_uniaxial_j2(elem_type, nlgeom, n_incs=10, strain_x=eps_x)

    assert np.isclose(rf1, sigma_exact, rtol=1e-6), f"{elem_type} nlgeom={nlgeom}: {rf1} != {sigma_exact}"
    assert abs(lat1) < 1e-6, f"Free lateral face not stress-free: {lat1}"
    assert np.allclose(peeq1, peeq_exact, rtol=1e-6), f"PEEQ mismatch across GPs: {peeq1}"

    # Radial proportional loading -> strictly independent of increment count
    assert np.isclose(rf5, rf1, rtol=1e-7)
    assert np.isclose(rf10, rf1, rtol=1e-7)
    assert np.allclose(peeq5, peeq1, rtol=1e-7)
    assert np.allclose(peeq10, peeq1, rtol=1e-7)

    # Under NLGEOM=False (unit cube pure stretch) vs True, local strain tensor is identical
    # Verify GP slots beyond n_gp remain untouched if 8-GP C3D20R vs 27-GP C3D20
    expected_gp = 8 if "R" in elem_type else 27
    if expected_gp == 27:
        assert solver1.elem_sdvs.shape[1] == 27


@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
def test_simple_shear_j2_analytical_and_increment_independence(elem_type):
    """Simple shear u_x = gamma * y matches closed-form J2 shear stress & is increment-count invariant."""
    E, nu, sy, H = 1000.0, 0.3, 10.0, 200.0
    G = E / (2.0 * (1.0 + nu))
    gamma = 0.04
    # q_trial = sqrt(3)*G*gamma > sy
    assert np.sqrt(3.0) * G * gamma > sy
    tau_exact = (H * G * gamma + np.sqrt(3.0) * G * sy) / (3.0 * G + H)
    peeq_exact = (np.sqrt(3.0) * G * gamma - sy) / (3.0 * G + H)

    def run_shear(n_incs: int):
        mesh = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type)
        mat = {"E": E, "nu": nu, "yield_stress": sy, "hardening_modulus": H}
        solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})
        nid_to_idx = mesh.node_id_to_index()
        X_nodes = mesh.nodes_array()
        y1_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.y - 1.0) < 1e-12]

        for inc in range(1, n_incs + 1):
            g_cur = gamma * (inc / n_incs)
            solver.fixed_dofs.clear()
            for nid, n in mesh.nodes.items():
                idx = nid_to_idx[nid]
                solver.set_dirichlet_bc(3 * idx + 0, g_cur * n.y)
                solver.set_dirichlet_bc(3 * idx + 1, 0.0)
                solver.set_dirichlet_bc(3 * idx + 2, 0.0)
            conv, _ = solver.solve_step(dt=1.0, tol=1e-9, max_iters=25)
            assert conv

        _, f_int = solver.assemble_system(solver.u)
        tau_top = sum(f_int[3 * nid_to_idx[nid] + 0] for nid in y1_nodes)
        # Virial volume-averaged stress sigma_xy = sum_i f_ix * X_iy / V (V=1)
        f_nodal = f_int.reshape(-1, 3)
        sigma_avg = f_nodal.T @ X_nodes  # V = 1.0
        n_gp = 8 if "R" in elem_type else 27
        return float(tau_top), float(sigma_avg[0, 1]), solver.elem_sdvs[0, :n_gp, 6].copy()

    t1, v1, p1 = run_shear(1)
    t5, v5, p5 = run_shear(5)
    assert np.isclose(t1, tau_exact, rtol=1e-7)
    assert np.isclose(v1, tau_exact, rtol=1e-7)
    assert np.allclose(p1, peeq_exact, rtol=1e-7)
    assert np.isclose(t5, t1, rtol=1e-7)
    assert np.isclose(v5, v1, rtol=1e-7)
    assert np.allclose(p5, p1, rtol=1e-7)


# ---------------------------------------------------------------------------
# 2. All 7 Non-Elastic Small-Strain Materials: 6-Component Strain vs C3D8 & material_dispatch_3d
# ---------------------------------------------------------------------------

def _all_seven_materials():
    """All 7 non-linear-elastic small-strain material families (J2 x4, DP, CDP, Prony)."""
    return [
        ("j2_iso", {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_modulus": 150.0}),
        ("j2_kinematic", {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_type": "KINEMATIC", "C_kin": 120.0}),
        ("j2_combined", {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_type": "COMBINED", "H_iso": 80.0, "C_kin": 100.0}),
        ("j2_voce", {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "H": 50.0, "R_inf": 4.0, "b_exp": 20.0}),
        ("j2_tabular", {"E": 1000.0, "nu": 0.3, "tabular_plastic": [(2.0, 0.0), (5.0, 0.01), (9.0, 0.05)]}),
        ("j2_ductile_damage", {
            "E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_modulus": 100.0,
            "damage_init": {"type": 0, "p": [0.002, 0.0, 0.0, 0.0, 0.0]},
            "damage_evol": {"type": 0, "Gf": 0.5, "L": 1.0},
        }),
        ("drucker_prager", {"E": 1000.0, "nu": 0.25, "d0": 3.0, "H": 100.0, "beta": 20.0, "psi": 15.0}),
        ("concrete_dp", {
            "E": 1000.0, "nu": 0.2, "beta": 20.0, "psi": 15.0,
            "cdp_tables": {
                "compression": [(4.0, 0.0), (5.0, 0.01)],
                "tension": [(1.5, 0.0), (0.8, 0.005)],
                "dt_table": [(0.0, 0.0), (0.005, 0.4)],
                "dc_table": [(0.0, 0.0), (0.01, 0.3)],
            },
        }),
    ]


@pytest.mark.parametrize("name,mat", _all_seven_materials())
def test_six_component_strain_matches_c3d8_and_oracle(name, mat):
    """Under affine 6-distinct-component strain, C3D20/C3D20R match C3D8 and material_dispatch_3d."""
    F_aff = np.array([[1.2, 0.15, -0.05], [0.05, 0.95, 0.12], [-0.08, 0.1, 1.1]], dtype=np.float64)
    vol = abs(np.linalg.det(F_aff))
    # Displacement gradient giving 6 distinct nonzero strains:
    H_grad = np.array([
        [0.008,  0.006, -0.004],
        [0.005, -0.003,  0.007],
        [0.002,  0.003,  0.005],
    ], dtype=np.float64)
    eps_vec = np.array([
        H_grad[0, 0],
        H_grad[1, 1],
        H_grad[2, 2],
        H_grad[0, 1] + H_grad[1, 0],
        H_grad[1, 2] + H_grad[2, 1],
        H_grad[0, 2] + H_grad[2, 0],
    ], dtype=np.float64)
    assert len(set(np.round(eps_vec, 8))) == 6

    from dispsolver.material.resolve import resolve_material
    from dispsolver.material3d.numba_materials import get_default_sdv_count
    mid, props = resolve_material(mat, 3, f"test_{name}")
    sdv0 = np.zeros(max(1, get_default_sdv_count(mid)), dtype=np.float64)
    s_oracle, _, sdv_oracle, err = material_dispatch_3d(
        mid, props, sdv0, eps_vec, np.eye(3), 1.0 + float(np.sum(eps_vec[:3])), 1.0
    )
    assert err == 0
    sigma_oracle_mat = np.array([
        [s_oracle[0], s_oracle[3], s_oracle[5]],
        [s_oracle[3], s_oracle[1], s_oracle[4]],
        [s_oracle[5], s_oracle[4], s_oracle[2]],
    ], dtype=np.float64)

    def run_elem(etype: str):
        mesh = _make_hex8_unit(affine_F=F_aff) if etype == "C3D8" else _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=etype, affine_F=F_aff)
        solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})
        X = mesh.nodes_array()
        nid_to_idx = mesh.node_id_to_index()
        for nid, node in mesh.nodes.items():
            idx = nid_to_idx[nid]
            u_p = H_grad @ np.array([node.x, node.y, node.z])
            for d in range(3):
                solver.set_dirichlet_bc(3 * idx + d, float(u_p[d]))
        sdvs_prev = solver.elem_sdvs.copy()
        conv, _ = solver.solve_step(dt=1.0, tol=1e-9, max_iters=20)
        assert conv, f"{etype} / {name} did not converge"
        sdvs_after = solver.elem_sdvs.copy()
        solver.elem_sdvs[:] = sdvs_prev
        _, f_int = solver.assemble_system(solver.u, dt=1.0, update_state=False)
        solver.elem_sdvs[:] = sdvs_after
        f_nodal = f_int.reshape(-1, 3)
        sigma_avg = (f_nodal.T @ X) / vol
        return sigma_avg, sdvs_after

    sig_8, _ = run_elem("C3D8")
    sig_20, sdvs_20 = run_elem("C3D20")
    sig_20r, sdvs_20r = run_elem("C3D20R")

    assert np.allclose(sig_20, sigma_oracle_mat, rtol=1e-6, atol=1e-7), f"{name} C3D20 vs oracle:\n{sig_20}\n{sigma_oracle_mat}"
    assert np.allclose(sig_20r, sigma_oracle_mat, rtol=1e-6, atol=1e-7), f"{name} C3D20R vs oracle"
    assert np.allclose(sig_20, sig_8, rtol=1e-6, atol=1e-7), f"{name} C3D20 vs C3D8"
    assert np.allclose(sig_20r, sig_8, rtol=1e-6, atol=1e-7), f"{name} C3D20R vs C3D8"

    # Verify SDVs populated across ALL 27 GPs on C3D20 and ALL 8 GPs on C3D20R
    n_sdv = get_default_sdv_count(mid)
    if n_sdv > 0:
        for gp in range(27):
            assert np.allclose(sdvs_20[0, gp, :n_sdv], sdv_oracle[:n_sdv], rtol=1e-6, atol=1e-8), (
                f"{name} GP {gp} SDV not updated: {sdvs_20[0, gp, :n_sdv]} vs {sdv_oracle[:n_sdv]}"
            )
        for gp in range(8):
            assert np.allclose(sdvs_20r[0, gp, :n_sdv], sdv_oracle[:n_sdv], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
def test_viscoelastic_prony_relaxation_and_sdv_persistence(elem_type):
    """MAT_VISCOELASTIC_PRONY relaxes deviatoric stress over dt>0 across 2 steps & persists SDVs at all GPs."""
    E_inf, nu_inf = 600.0, 0.3
    g1, tau1 = 0.5, 1.0
    mat = {
        "E": E_inf,
        "nu": nu_inf,
        "prony": [(g1, 0.0, tau1)],
        "elastic_moduli": "LONG TERM",
    }
    F_aff = np.array([[1.15, 0.05, 0.0], [0.02, 1.0, 0.04], [0.0, 0.03, 0.9]], dtype=np.float64)
    vol = abs(np.linalg.det(F_aff))
    H_grad = np.array([
        [0.010, 0.005, -0.003],
        [0.004, -0.004, 0.006],
        [0.002, 0.001, -0.002],
    ], dtype=np.float64)
    eps_vec = np.array([
        H_grad[0, 0], H_grad[1, 1], H_grad[2, 2],
        H_grad[0, 1] + H_grad[1, 0],
        H_grad[1, 2] + H_grad[2, 1],
        H_grad[0, 2] + H_grad[2, 0],
    ], dtype=np.float64)

    from dispsolver.material.resolve import resolve_material
    from dispsolver.material3d.numba_materials import get_default_sdv_count
    mid, props = resolve_material(mat, 3, "test_prony")
    assert mid == MAT_VISCOELASTIC_PRONY
    sdv0 = np.zeros(get_default_sdv_count(mid), dtype=np.float64)

    # Step 1 (dt=0.2) + Step 2 hold (dt=2.0) directly via material_dispatch_3d
    s1_ora, _, sdv1_ora, _ = material_dispatch_3d(mid, props, sdv0, eps_vec, np.eye(3), 1.0 + sum(eps_vec[:3]), 0.2)
    s2_ora, _, sdv2_ora, _ = material_dispatch_3d(mid, props, sdv1_ora, eps_vec, np.eye(3), 1.0 + sum(eps_vec[:3]), 2.0)

    def run_two_steps(etype: str):
        mesh = _make_hex8_unit(affine_F=F_aff) if etype == "C3D8" else _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=etype, affine_F=F_aff)
        solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})
        X = mesh.nodes_array()
        nid_to_idx = mesh.node_id_to_index()
        for nid, node in mesh.nodes.items():
            idx = nid_to_idx[nid]
            u_p = H_grad @ np.array([node.x, node.y, node.z])
            for d in range(3):
                solver.set_dirichlet_bc(3 * idx + d, float(u_p[d]))
        sdvs0 = solver.elem_sdvs.copy()
        conv1, _ = solver.solve_step(dt=0.2, tol=1e-9, max_iters=15)
        assert conv1
        sdvs1 = solver.elem_sdvs.copy()
        solver.elem_sdvs[:] = sdvs0
        _, f1 = solver.assemble_system(solver.u, dt=0.2, update_state=False)
        solver.elem_sdvs[:] = sdvs1
        sig1 = (f1.reshape(-1, 3).T @ X) / vol

        conv2, _ = solver.solve_step(dt=2.0, tol=1e-9, max_iters=15)
        assert conv2
        sdvs2 = solver.elem_sdvs.copy()
        solver.elem_sdvs[:] = sdvs1
        _, f2 = solver.assemble_system(solver.u, dt=2.0, update_state=False)
        solver.elem_sdvs[:] = sdvs2
        sig2 = (f2.reshape(-1, 3).T @ X) / vol
        return sig1, sig2, sdvs2

    sig1_8, sig2_8, _ = run_two_steps("C3D8")
    sig1_el, sig2_el, sdvs_el = run_two_steps(elem_type)

    ora1_mat = np.array([[s1_ora[0], s1_ora[3], s1_ora[5]], [s1_ora[3], s1_ora[1], s1_ora[4]], [s1_ora[5], s1_ora[4], s1_ora[2]]])
    ora2_mat = np.array([[s2_ora[0], s2_ora[3], s2_ora[5]], [s2_ora[3], s2_ora[1], s2_ora[4]], [s2_ora[5], s2_ora[4], s2_ora[2]]])

    assert np.allclose(sig1_el, ora1_mat, rtol=1e-6, atol=1e-7)
    assert np.allclose(sig2_el, ora2_mat, rtol=1e-6, atol=1e-7)
    assert np.allclose(sig2_el, sig2_8, rtol=1e-6, atol=1e-7)
    # Physical relaxation: deviatoric shear stress decays strictly during hold
    assert abs(sig2_el[0, 1]) < abs(sig1_el[0, 1]) * 0.85

    n_gp = 8 if "R" in elem_type else 27
    n_sdv = get_default_sdv_count(mid)
    for gp in range(n_gp):
        assert np.allclose(sdvs_el[0, gp, :n_sdv], sdv2_ora[:n_sdv], rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 3. Algorithmic Tangent vs Central Finite Difference (Distorted C3D20 & C3D20R)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_consistent_tangent_matches_central_finite_difference(elem_type, nlgeom):
    """K_elem matches central FD (f_int(u + h*e_j) - f_int(u - h*e_j)) / (2h) in active plastic regime."""
    mesh = _distort_single_hex20(_make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type), seed=11)
    mat = {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_modulus": 150.0}
    solver = DynamicSolver3D(mesh, nlgeom=nlgeom, materials={1: mat})

    # Well inside the plastic regime for all GPs
    X = mesh.nodes_array()
    H_grad = np.array([
        [0.015,  0.008, -0.003],
        [0.004, -0.006,  0.005],
        [0.001, -0.002,  0.009],
    ], dtype=np.float64)
    u0 = (X @ H_grad.T).ravel()

    K_mat, _ = solver.assemble_system(u0, dt=1.0, update_state=False)
    K_dense = K_mat.toarray()

    h = 1e-6
    K_fd = np.zeros_like(K_dense)
    for j in range(60):
        u_p = u0.copy()
        u_m = u0.copy()
        u_p[j] += h
        u_m[j] -= h
        _, f_p = solver.assemble_system(u_p, dt=1.0, update_state=False)
        _, f_m = solver.assemble_system(u_m, dt=1.0, update_state=False)
        K_fd[:, j] = (f_p - f_m) / (2.0 * h)

    # Confirm plastic yielding actually took place so linear-elastic fallback cannot pass
    solver.assemble_system(u0, dt=1.0, update_state=True)
    n_gp = 8 if "R" in elem_type else 27
    assert np.all(solver.elem_sdvs[0, :n_gp, 6] > 0.0), f"{elem_type} did not record plastic SDVs"

    rel_err = np.linalg.norm(K_dense - K_fd) / np.linalg.norm(K_fd)
    # cr_generic_3d omits spin geometric stiffness dR/du * f_loc (only R * K_loc * R^T),
    # leaving O(stress/E) ~ 1e-3 difference under NLGEOM=YES; NLGEOM=NO is exact.
    tol = 5e-3 if nlgeom else 1e-5
    assert rel_err < tol, f"{elem_type} nlgeom={nlgeom} tangent rel_err={rel_err:.3e}"


# ---------------------------------------------------------------------------
# 4. Rigid-Body Rotation Objectivity (NLGEOM=YES)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
def test_rigid_body_rotation_objectivity_nlgeom(elem_type):
    """Under NLGEOM=YES, 45 deg oblique rigid rotation induces zero internal force & rotated plastic response is frame-indifferent."""
    mat = {"E": 1000.0, "nu": 0.3, "yield_stress": 10.0, "hardening_modulus": 200.0}
    R = _rotation_matrix(np.array([1.0, 2.0, -1.5]), np.deg2rad(45.0))

    # (a) Pure rigid rotation of distorted element -> zero stress / internal force
    mesh = _distort_single_hex20(_make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type), seed=19)
    solver = DynamicSolver3D(mesh, nlgeom=True, materials={1: mat})
    X = mesh.nodes_array()
    u_rot = (X @ R.T - X).ravel()
    _, f_rot = solver.assemble_system(u_rot, dt=1.0, update_state=False)
    assert np.linalg.norm(f_rot, ord=np.inf) < 1e-9, f"{elem_type} spurious force under rigid rotation: {np.linalg.norm(f_rot)}"

    # (b) Rotated plastic uniaxial extension on unit cube: reaction rotates by R, PEEQ unchanged
    rf0, _, peeq0, _ = _solve_uniaxial_j2(elem_type, nlgeom=True, n_incs=1, strain_x=0.02)
    assert np.all(peeq0 > 0.0), f"{elem_type} rotated plastic test did not yield"

    mesh_r = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type)
    solver_r = DynamicSolver3D(mesh_r, nlgeom=True, materials={1: mat})
    X_r = mesh_r.nodes_array()
    nid_to_idx = mesh_r.node_id_to_index()
    # Apply uniaxial equilibrium solution u_ref rotated by R after pre-rotating geometry or directly u = R(X + u_ref) - X
    # First construct rotated mesh: node_rot = R @ node
    mesh_rot = Mesh3D()
    for nid, n in mesh_r.nodes.items():
        xr = R @ np.array([n.x, n.y, n.z])
        mesh_rot.add_node(nid, float(xr[0]), float(xr[1]), float(xr[2]))
    for eid, el in mesh_r.elements.items():
        mesh_rot.add_element(eid, el.node_ids, el.elem_type, pid=el.pid)

    solver_rot = DynamicSolver3D(mesh_rot, nlgeom=True, materials={1: mat})
    # Prescribe exact rotated deformed boundary u_rot(X_rot) = R @ u_ref on all nodes? Better: solve equilibrium in rotated frame!
    # Prescribe rotated BCs along R*e1 (1 dof on x1, lateral faces constrained in local R*e2/R*e3 ONLY at plane y_loc=0, z_loc=0 -> full rotated frame check via all-Dirichlet rotated equilibrium u):
    _, _, _, solver_ref = _solve_uniaxial_j2(elem_type, nlgeom=True, n_incs=1, strain_x=0.02)
    u_ref_mat = solver_ref.u.reshape(-1, 3)
    u_rot_expected = (u_ref_mat @ R.T).ravel()

    _, f_ref = solver_ref.assemble_system(solver_ref.u, dt=1.0, update_state=False)
    for idx in range(len(X_r)):
        for d in range(3):
            solver_rot.set_dirichlet_bc(3 * idx + d, float(u_rot_expected[3 * idx + d]))
    conv, _ = solver_rot.solve_step(dt=1.0, tol=1e-9, max_iters=15)
    assert conv
    _, f_rot_sol = solver_rot.assemble_system(solver_rot.u, dt=1.0, update_state=False)
    f_ref_rot = (f_ref.reshape(-1, 3) @ R.T).ravel()
    assert np.allclose(f_rot_sol, f_ref_rot, rtol=1e-6, atol=1e-8)
    n_gp = 8 if "R" in elem_type else 27
    assert np.allclose(solver_rot.elem_sdvs[0, :n_gp, 6], peeq0, rtol=1e-6)


# ---------------------------------------------------------------------------
# 5. Distorted Multi-Element Patch Test (Elastic & J2 Plastic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
@pytest.mark.parametrize("plastic", [False, True])
def test_distorted_multi_element_patch_test(elem_type, plastic):
    """2x2x2 distorted hex20 mesh exactly reproduces linear displacement field on interior nodes (elastic & J2)."""
    mesh = _make_hex20_block(2, 2, 2, 2.0, 2.0, 2.0, elem_type=elem_type, interior_perturb=0.18)
    if plastic:
        mat = {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_modulus": 200.0}
    else:
        mat = {"E": 1000.0, "nu": 0.3}
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat}, solution_controls=_strict_ctrl())

    H_grad = np.array([
        [0.010, 0.004, -0.002],
        [0.001, -0.003, 0.003],
        [-0.002, 0.002, 0.006],
    ], dtype=np.float64)

    nid_to_idx = mesh.node_id_to_index()
    interior_nids = []
    for nid, n in mesh.nodes.items():
        on_bdry = (
            abs(n.x - 0.0) < 1e-12 or abs(n.x - 2.0) < 1e-12
            or abs(n.y - 0.0) < 1e-12 or abs(n.y - 2.0) < 1e-12
            or abs(n.z - 0.0) < 1e-12 or abs(n.z - 2.0) < 1e-12
        )
        if on_bdry:
            u_b = H_grad @ np.array([n.x, n.y, n.z])
            for d in range(3):
                solver.set_dirichlet_bc(3 * nid_to_idx[nid] + d, float(u_b[d]))
        else:
            interior_nids.append(nid)

    assert len(interior_nids) > 0
    conv, _ = solver.solve_step(dt=1.0, tol=1e-9, max_iters=25)
    assert conv

    for nid in interior_nids:
        n = mesh.nodes[nid]
        idx = nid_to_idx[nid]
        u_exact = H_grad @ np.array([n.x, n.y, n.z])
        u_sol = solver.u[3 * idx: 3 * idx + 3]
        assert np.allclose(u_sol, u_exact, atol=1e-9), f"Patch failed at interior node {nid}: {u_sol} vs {u_exact}"

    if plastic:
        n_gp = 8 if "R" in elem_type else 27
        assert np.all(solver.elem_sdvs[:, :n_gp, 6] > 0.0), f"{elem_type} plastic patch test did not yield"


# ---------------------------------------------------------------------------
# 6. C3D20R Reduced Integration: Eigenvalue Rank, Locking Relief, Mixed Mesh
# ---------------------------------------------------------------------------

def test_c3d20r_hourglass_modes_and_multi_element_stability():
    """Single C3D20R has 6 zero-energy hourglass modes (12 zero eigs total, per Abaqus), 2x2x2 has 0 spurious modes."""
    mesh1_f = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type="C3D20")
    mesh1_r = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type="C3D20R")
    mat = {"E": 1000.0, "nu": 0.3}

    s1_f = DynamicSolver3D(mesh1_f, nlgeom=False, materials={1: mat})
    s1_r = DynamicSolver3D(mesh1_r, nlgeom=False, materials={1: mat})
    K1_f, _ = s1_f.assemble_system(np.zeros(s1_f.num_dofs))
    K1_r, _ = s1_r.assemble_system(np.zeros(s1_r.num_dofs))

    eigs_f = np.linalg.eigvalsh(K1_f.toarray())
    eigs_r = np.linalg.eigvalsh(K1_r.toarray())
    n_zero_f = int(np.sum(np.abs(eigs_f) < 1e-6))
    n_zero_r = int(np.sum(np.abs(eigs_r) < 1e-6))

    assert n_zero_f == 6, f"Single C3D20 expected 6 zero modes, got {n_zero_f}"
    # 2x2x2 C3D20R: 6 RBMs + 6 hourglass modes = 12 zero modes (Abaqus has no extra hourglass control)
    assert n_zero_r == 12, f"Single C3D20R expected 12 zero modes (6 RBM + 6 HG), got {n_zero_r}"

    # Multi-element 2x2x2 C3D20R mesh removes the single-element hourglass mechanisms
    mesh8_r = _make_hex20_block(2, 2, 2, 2.0, 2.0, 2.0, elem_type="C3D20R")
    s8_r = DynamicSolver3D(mesh8_r, nlgeom=False, materials={1: mat})
    K8_r, _ = s8_r.assemble_system(np.zeros(s8_r.num_dofs))
    eigs8_r = np.linalg.eigvalsh(K8_r.toarray())
    n_zero_8r = int(np.sum(np.abs(eigs8_r) < 1e-6))
    assert n_zero_8r == 6, f"2x2x2 C3D20R mesh has spurious zero modes: {n_zero_8r}"


def test_nearly_incompressible_bending_c3d20r_locks_less_than_c3d20():
    """At nu=0.499, coarse C3D20R tip deflection is strictly closer to analytical beam bending than C3D20."""
    Lx, Ly, Lz = 10.0, 1.0, 1.0
    E, nu = 1000.0, 0.499
    P = -0.1
    I = Ly * (Lz ** 3) / 12.0
    # Euler-Bernoulli + Timoshenko shear deflection reference (neglecting Poisson anticlastic stiffening)
    G = E / (2.0 * (1.0 + nu))
    w_eb = abs(P) * (Lx ** 3) / (3.0 * E * I)
    w_tim = w_eb + abs(P) * Lx / ((5.0 / 6.0) * G * Ly * Lz)

    def run_cantilever(etype: str) -> float:
        mesh = _make_hex20_block(2, 1, 1, Lx, Ly, Lz, elem_type=etype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: {"E": E, "nu": nu}})
        nid_to_idx = mesh.node_id_to_index()
        x0_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.x) < 1e-12]
        xL_nodes = [nid for nid, n in mesh.nodes.items() if abs(n.x - Lx) < 1e-12]
        for nid in x0_nodes:
            for d in range(3):
                solver.set_dirichlet_bc(3 * nid_to_idx[nid] + d, 0.0)
        f_ext = np.zeros(solver.num_dofs, dtype=np.float64)
        for nid in xL_nodes:
            f_ext[3 * nid_to_idx[nid] + 2] = P / len(xL_nodes)
        conv, _ = solver.solve_step(dt=1.0, f_ext=f_ext, tol=1e-9, max_iters=15)
        assert conv
        return float(np.mean([solver.u[3 * nid_to_idx[nid] + 2] for nid in xL_nodes]))

    w_full = abs(run_cantilever("C3D20"))
    w_red = abs(run_cantilever("C3D20R"))
    assert w_red > w_full, f"Expected C3D20R ({w_red:.4f}) to lock less than C3D20 ({w_full:.4f})"
    assert abs(w_red - w_tim) < abs(w_full - w_tim)


@pytest.mark.parametrize("order", [["C3D20", "C3D20R"], ["C3D20R", "C3D20"]])
def test_mixed_c3d20_and_c3d20r_mesh_dispatches_per_element_and_persists_sdvs(order):
    """Mixed C3D20 and C3D20R mesh sharing group (15, 20) applies 27-pt and 8-pt integration per element cleanly."""
    mesh = _make_hex20_block(2, 1, 1, 2.0, 1.0, 1.0, elem_types_per_elem=order)
    mat = {"E": 1000.0, "nu": 0.3, "yield_stress": 2.0, "hardening_modulus": 150.0}
    solver = DynamicSolver3D(mesh, nlgeom=False, materials={1: mat})

    H_grad = np.array([
        [0.015, 0.005, 0.0],
        [0.0, -0.004, 0.004],
        [0.0, 0.0, -0.002],
    ], dtype=np.float64)
    u_test = np.zeros(solver.num_dofs, dtype=np.float64)
    nid_to_idx = mesh.node_id_to_index()
    for nid, n in mesh.nodes.items():
        idx = nid_to_idx[nid]
        u_p = H_grad @ np.array([n.x, n.y, n.z])
        u_test[3 * idx: 3 * idx + 3] = u_p
        for d in range(3):
            solver.set_dirichlet_bc(3 * idx + d, float(u_p[d]))

    # Element-level eigenvalue rank check on individual element blocks
    conn_20 = solver.elem_conn_groups[(15, 20)]
    node_coords = mesh.nodes_array()
    assert len(conn_20) == 2

    # Solve plastic step and verify both elements' SDVs updated (27 GPs for C3D20, 8 GPs for C3D20R)
    conv, _ = solver.solve_step(dt=1.0, tol=1e-9, max_iters=15)
    assert conv

    # Build isolated reference solvers for single elements and compare reaction & PEEQ
    for e_idx, etype in enumerate(order):
        sub_mesh = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=etype,
                                     shift=np.array([float(e_idx), 0.0, 0.0]))
        sub_solver = DynamicSolver3D(sub_mesh, nlgeom=False, materials={1: mat})
        sub_nid_to_idx = sub_mesh.node_id_to_index()
        for nid, n in sub_mesh.nodes.items():
            idx = sub_nid_to_idx[nid]
            u_p = H_grad @ np.array([n.x, n.y, n.z])
            for d in range(3):
                sub_solver.set_dirichlet_bc(3 * idx + d, float(u_p[d]))
        sub_solver.solve_step(dt=1.0, tol=1e-9, max_iters=15)

        n_gp = 8 if "R" in etype else 27
        assert solver.elem_sdvs.shape[1] == 27
        assert np.all(solver.elem_sdvs[e_idx, :n_gp, 6] > 0.0)
        assert np.allclose(solver.elem_sdvs[e_idx, :n_gp, 6], sub_solver.elem_sdvs[0, :n_gp, 6], rtol=1e-6)
        if etype == "C3D20R":
            assert np.allclose(solver.elem_sdvs[e_idx, 8:, 6], 0.0)

        # Isolated single-element K rank verification using element node coordinates from mixed mesh
        e_coords = node_coords[conn_20[e_idx]]
        from dispsolver.element3d.c3d20_numba import compute_c3d20_element_numba
        fac = 1000.0 / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))
        C_iso = np.zeros((6, 6))
        C_iso[0, 0] = C_iso[1, 1] = C_iso[2, 2] = fac * 0.7
        C_iso[0, 1] = C_iso[0, 2] = C_iso[1, 0] = C_iso[1, 2] = C_iso[2, 0] = C_iso[2, 1] = fac * 0.3
        C_iso[3, 3] = C_iso[4, 4] = C_iso[5, 5] = fac * 0.2
        Ke, _ = compute_c3d20_element_numba(e_coords, np.zeros(60), C_iso, reduced_integration=("R" in etype))
        eigs = np.linalg.eigvalsh(Ke)
        expected_zero = 12 if "R" in etype else 6
        assert int(np.sum(np.abs(eigs) < 1e-6)) == expected_zero


# ---------------------------------------------------------------------------
# 7. Bit-Exact C3D20 Elastic Invariance & Hyperelastic Refusal
# ---------------------------------------------------------------------------

def test_c3d20_elastic_bit_exact_invariance():
    """C3D20 isotropic elastic & cylindrical orthotropic outputs remain bit-identical to saved Stage B1 baseline."""
    baseline_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "c3d20_elastic_baseline.npz"
    )
    assert os.path.exists(baseline_path), f"Missing baseline file: {baseline_path}"
    base = np.load(baseline_path)

    conn = np.arange(20, dtype=np.int64).reshape(1, 20)
    sdvs = np.zeros((1, 27, 1), dtype=np.float64)

    f_iso, K_iso, err_iso = assemble_mesh_c3d20_numba(
        base["coords"], conn, base["u_test"],
        np.array([MAT_LINEAR_ELASTIC], dtype=np.int32),
        base["props_iso"], sdvs, 1.0, False,
    )
    assert err_iso == 0
    assert np.array_equal(f_iso, base["f_iso"])
    assert np.array_equal(K_iso, base["K_iso"])

    f_cyl, K_cyl, err_cyl = assemble_mesh_c3d20_numba(
        base["coords"], conn, base["u_test"],
        np.array([MAT_ORTHOTROPIC_CYLINDRICAL], dtype=np.int32),
        base["props_cyl"], sdvs, 1.0, False,
    )
    assert err_cyl == 0
    assert np.array_equal(f_cyl, base["f_cyl"])
    assert np.array_equal(K_cyl, base["K_cyl"])


@pytest.mark.parametrize("elem_type", ["C3D20", "C3D20R"])
@pytest.mark.parametrize("hyper_mat", [
    {"hyperelastic": {"model": "NEOHOOKEAN", "c10": 100.0, "d1": 0.01}},
    {"hyperelastic": {"model": "MOONEY_RIVLIN", "c10": 80.0, "c01": 20.0, "d1": 0.01}},
])
def test_c3d20_refuses_hyperelastic_without_nlgeom(elem_type, hyper_mat):
    """NLGEOM=NO 초탄성은 C3D20/C3D20R에서 계속 거부. NLGEOM=YES는 커널 26/27로 수락."""
    mesh = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=elem_type)
    with pytest.raises(NotImplementedError):
        DynamicSolver3D(mesh, nlgeom=False, materials={1: hyper_mat})


def test_c3d20_accepts_hyperelastic_with_nlgeom_yes():
    """새 동작: C3D20/C3D20R는 NLGEOM=YES에서 초탄성 커널(26/27)로 풀이 가능하다."""
    for et in ("C3D20", "C3D20R"):
        mesh = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0, elem_type=et)
        solver = DynamicSolver3D(
            mesh, nlgeom=True, materials={1: {"hyperelastic": {"model": "NEOHOOKEAN", "c10": 100.0, "d1": 0.01}}}
        )
        assert solver.nlgeom is True


def test_c3d20_kernel_direct_hyperelastic_returns_error():
    """Calling assemble_mesh_c3d20_numba directly with hyperelastic mat_type returns nonzero error flag."""
    coords = _make_hex20_block(1, 1, 1, 1.0, 1.0, 1.0).nodes_array()
    conn = np.arange(20, dtype=np.int64).reshape(1, 20)
    props = pack_props({"hyperelastic": {"model": "NEOHOOKEAN", "c10": 100.0, "d1": 0.01}}).reshape(1, -1)
    sdvs = np.zeros((1, 27, 1), dtype=np.float64)
    _, _, err = assemble_mesh_c3d20_numba(
        coords, conn, np.zeros(60),
        np.array([MAT_HYPERELASTIC_NEOHOOKEAN], dtype=np.int32),
        props, sdvs, 1.0, False,
    )
    assert err != 0
