import math, numpy as np, contextlib, io
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig
from tests.test_p2_1_extrapolation import _plate_rotation_plan, _FakeStep

config = UnifiedFoldModelConfig(preset="teardrop", dim="2D", elem_case="2D-Opt1")
config.geometry.width_z = 1.0
config.mesh.nz_elements = 1
mesh, meta = GmshMeshGenerator(config).build()
materials = {1: {"E": 4000.0, "nu": 0.30}, 2: {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499},
             3: {"E": 70000.0, "nu": 0.22}, 4: {"E": 200000.0, "nu": 0.30}}
solver = DynamicSolver2D(mesh, materials=materials, nlgeom=True)
solver.max_du_limit = 1.0
solver.line_search_iters = 0
plan1 = _plate_rotation_plan(solver, meta, math.radians(1.0))
solver._lower_step = lambda step, sys, tt: plan1
with contextlib.redirect_stdout(io.StringIO()):
    ok = solver.solve(step=_FakeStep(plan1, time_period=1.0/90.0, extrapolation="LINEAR"), sys=None, verbose=False)
u1 = solver.u.copy()
half_gap = float(config.geometry.hinge_half_gap)
nid_map = mesh.node_id_to_index()
fixed = set(solver.fixed_dofs.keys())
hinge_free = [nid for nid, nd in mesh.nodes.items() if abs(nd.x) < half_gap and nd.y >= 0.0 and (2*nid_map[nid]) not in fixed]
print("n hinge_free:", len(hinge_free), "first:", hinge_free[:3], "coords:", [(mesh.nodes[n].x, mesh.nodes[n].y) for n in hinge_free[:3]])
est = u1.copy()
nid0 = hinge_free[0]
est[2 * nid_map[nid0]] += 20.0
err = solver.assemble_system(est, dt=1.0/90.0)
print("forced-state last_assembly_error:", solver.last_assembly_error)
# which elements use that node?
using = [eid for eid, el in mesh.elements.items() if nid0 in el.node_ids]
print("elements using node", nid0, ":", using[:5], "pids:", [mesh.elements[e].pid for e in using[:5]])
