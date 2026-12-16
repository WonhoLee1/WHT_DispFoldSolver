"""P2-1 Stage 1 RED test: ex12/teardrop PSA CPE4H_CR folding convergence past Step 31.

Uses the exact 2D-Opt1 teardrop model (`CPE4I_CR` + `CPE4H_CR` + `CPE4_CR`) at
1.0 deg/step (`max_iters=25`, `tol=1e-4`). On base `9bbd103`, Step 30 converges
with `min_J_PSA=0.7231 > 0` and Step 31 (`31.0 deg`) fails solely due to slow
linear convergence (`0.71x`/iter) exhausting `max_iters=25` while `min_J_PSA=0.7061 > 0`.
"""

from __future__ import annotations

import math
import numpy as np

from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig


def _min_corner_detj_ratio(coords_4x2: np.ndarray, u_8: np.ndarray) -> float:
    x = coords_4x2 + u_8.reshape(4, 2)
    worst = 1e9
    for xi, eta in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        dN = np.array(
            [
                [-0.25 * (1.0 - eta), 0.25 * (1.0 - eta), 0.25 * (1.0 + eta), -0.25 * (1.0 + eta)],
                [-0.25 * (1.0 - xi), -0.25 * (1.0 + xi), 0.25 * (1.0 + xi), 0.25 * (1.0 - xi)],
            ],
            dtype=np.float64,
        )
        det0 = float(np.linalg.det(dN @ coords_4x2))
        detc = float(np.linalg.det(dN @ x))
        worst = min(worst, detc / det0 if abs(det0) > 1e-30 else 0.0)
    return worst


def test_teardrop_2d_opt1_psa_cpe4h_converges_past_step31():
    """2D-Opt1 teardrop fold (1 deg/step, max_iters=25) must converge through at least 35 deg."""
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

    pivot_L = meta["left_pivot"]
    pivot_R = meta["right_pivot"]
    hinge_gap = config.geometry.hinge_half_gap
    nid_map = mesh.node_id_to_index()
    disp_left = [nid for nid, nd in mesh.nodes.items() if nd.x <= -hinge_gap + 1e-4 and nd.y >= 0.0]
    disp_right = [nid for nid, nd in mesh.nodes.items() if nd.x >= hinge_gap - 1e-4 and nd.y >= 0.0]

    substeps = 90
    target_step = 35
    theta_prev = 0.0
    for step in range(1, target_step + 1):
        theta_curr = math.radians(90.0) * (step / float(substeps))
        cL, sL = math.cos(-theta_curr), math.sin(-theta_curr)
        for nid in meta["plate_left_nodes"] + meta["disp_bottom_left_nids"]:
            nd = mesh.nodes[nid]
            dx0, dy0 = nd.x - pivot_L[0], nd.y - pivot_L[1]
            solver.fix_dof(nid, 0, pivot_L[0] + cL * dx0 - sL * dy0 - nd.x)
            solver.fix_dof(nid, 1, pivot_L[1] + sL * dx0 + cL * dy0 - nd.y)

        cR, sR = math.cos(theta_curr), math.sin(theta_curr)
        for nid in meta["plate_right_nodes"] + meta["disp_bottom_right_nids"]:
            nd = mesh.nodes[nid]
            dx0, dy0 = nd.x - pivot_R[0], nd.y - pivot_R[1]
            solver.fix_dof(nid, 0, pivot_R[0] + cR * dx0 - sR * dy0 - nd.x)
            solver.fix_dof(nid, 1, pivot_R[1] + sR * dx0 + cR * dy0 - nd.y)

        dL = -(theta_curr - theta_prev)
        cdL, sdL = math.cos(dL), math.sin(dL)
        for nid in disp_left:
            nd = mesh.nodes[nid]
            idx = nid_map[nid]
            dx = (nd.x + solver.u[2 * idx]) - pivot_L[0]
            dy = (nd.y + solver.u[2 * idx + 1]) - pivot_L[1]
            solver.u[2 * idx] = pivot_L[0] + cdL * dx - sdL * dy - nd.x
            solver.u[2 * idx + 1] = pivot_L[1] + sdL * dx + cdL * dy - nd.y

        dR = +(theta_curr - theta_prev)
        cdR, sdR = math.cos(dR), math.sin(dR)
        for nid in disp_right:
            nd = mesh.nodes[nid]
            idx = nid_map[nid]
            dx = (nd.x + solver.u[2 * idx]) - pivot_R[0]
            dy = (nd.y + solver.u[2 * idx + 1]) - pivot_R[1]
            solver.u[2 * idx] = pivot_R[0] + cdR * dx - sdR * dy - nd.x
            solver.u[2 * idx + 1] = pivot_R[1] + sdR * dx + cdR * dy - nd.y

        for dof, val in solver.fixed_dofs.items():
            solver.u[dof] = val

        converged, iters = solver.solve_step(1.0, max_iters=25, tol=1e-4)
        theta_prev = theta_curr

        min_j_psa = min(
            _min_corner_detj_ratio(
                np.array([[mesh.nodes[n].x, mesh.nodes[n].y] for n in el.node_ids], dtype=np.float64),
                np.array([solver.u[2 * nid_map[n] + k] for n in el.node_ids for k in (0, 1)], dtype=np.float64),
            )
            for el in mesh.elements.values()
            if el.pid == 2
        )
        assert converged, (
            f"Teardrop 2D-Opt1 stalled at step={step} ({math.degrees(theta_curr):.1f} deg), "
            f"iters={iters}, min_J_PSA={min_j_psa:.4f}"
        )
        assert min_j_psa > 0.0, f"PSA inverted at step={step}: min_J_PSA={min_j_psa:.4f}"

    _, f_int = solver.assemble_system(solver.u, dt=1.0, update_state=False)
    free_mask = np.ones(solver.num_dofs, dtype=bool)
    free_mask[list(solver.fixed_dofs.keys())] = False
    r_free_max = float(np.max(np.abs(f_int[free_mask])))
    assert r_free_max < 1e-2, f"Unbalanced free-DOF residual at target step: {r_free_max:.3e}"
