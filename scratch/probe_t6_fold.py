"""Diagnose the teardrop step-1 stall under the variational CR (exp2 P0_VarCR behavior check)."""
import math
import numpy as np
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig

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
theta_prev = 0.0
for step in range(1, 9):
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

    converged, iters = solver.solve_step(1.0, max_iters=60, tol=1e-4)
    theta_prev = theta_curr
    deg = math.degrees(theta_curr)
    print(f"step {step} ({deg:.0f} deg): converged={converged} iters={iters}")
