"""Diagnose the inversion-fallback test failure: where does the fold stop?"""
import math, contextlib, io
import numpy as np
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from example_disp_fold.gmsh_mesh_generator import GmshMeshGenerator
from example_disp_fold.model_spec import UnifiedFoldModelConfig
from tests.test_p2_1_extrapolation import _plate_rotation_plan, _run_fake_step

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
plan = _plate_rotation_plan(solver, meta, math.radians(90.0))

flags = []
orig = solver._apply_extrapolated_estimate
def spy(t_next, dt):
    if len(solver.history_u) >= 2:
        du = solver.history_u[-1] - solver.history_u[-2]
        solver.history_u[-1] = solver.history_u[-2] + 8.0 * du
    orig(t_next, dt)
    flags.append((solver.history_t[-1] if solver.history_t else 0.0,
                  bool(getattr(solver, "_extrap_skipped_inversion", False))))
solver._apply_extrapolated_estimate = spy

ok = _run_fake_step(solver, plan, time_period=1.0, extrapolation="LINEAR")
print("ok", ok)
print("last t:", solver.history_t[-1] if solver.history_t else None)
print("flags (t, skipped):", [(round(t, 3), sk) for t, sk in flags[:12]])
print("n flags:", len(flags))
