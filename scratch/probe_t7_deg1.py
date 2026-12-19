import math, numpy as np
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig
from tests.test_p2_1_extrapolation import _plate_rotation_plan

config = UnifiedFoldModelConfig(preset="teardrop", dim="2D", elem_case="2D-Opt1")
config.geometry.width_z = 1.0
config.mesh.nz_elements = 1
mesh, meta = GmshMeshGenerator(config).build()
materials = {1: {"E": 4000.0, "nu": 0.30}, 2: {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499},
             3: {"E": 70000.0, "nu": 0.22}, 4: {"E": 200000.0, "nu": 0.30}}
solver = DynamicSolver2D(mesh, materials=materials, nlgeom=True)
solver.max_du_limit = 1.0
solver.line_search_iters = 0
plan = _plate_rotation_plan(solver, meta, math.radians(90.0))

err_log = []
orig_asm = solver.assemble_system
def asm(u, dt=1.0, **kw):
    K, f = orig_asm(u, dt=dt, **kw)
    err_log.append((solver.last_assembly_error, float(np.linalg.norm(u))))
    return K, f
solver.assemble_system = asm

t1 = 1.0/90.0
dofs1, vals1 = plan._targets(t1)
for d, v in zip(dofs1.tolist(), vals1.tolist()):
    solver.fixed_dofs[d] = v
conv, iters = solver.solve_step(dt=t1, f_ext=np.zeros(solver.num_dofs), max_iters=50, tol=1e-4)
print("1deg:", conv, iters, "assemblies:", len(err_log))
print("err,u-norms:", [(e, round(un, 3)) for e, un in err_log[:12]])
