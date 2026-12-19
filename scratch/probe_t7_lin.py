import numpy as np, contextlib, io
from tests.test_p2_1_extrapolation import _linear_block_mesh, _StretchPlan

solver, meta = _linear_block_mesh()
plan = _StretchPlan(solver.mesh, meta, amp=0.02, half_gap=solver._t7_half_gap)
solver._lower_step = lambda step, sys, total_time: plan

class FS:
    name="S"; procedure="STATIC"; time_period=1.0; nlgeom=False
    dt_init=0.05; dt_min=1e-8; dt_max=0.2; extrapolation="LINEAR"
    control=None; restart_write=None; contact_interferences=[]
    class interactions:
        @staticmethod
        def items(): return []

# capture residuals per iteration via assemble_system
orig = solver.assemble_system
log = []
def asm(u, dt=1.0, **kw):
    K, f = orig(u, dt=dt, **kw)
    dofs, _ = plan.prescribed(0.0)
    mask = np.ones(len(u), dtype=bool); mask[dofs] = False
    r = -np.asarray(f)[mask]
    log.append(float(np.linalg.norm(r)))
    return K, f
solver.assemble_system = asm

with contextlib.redirect_stdout(io.StringIO()):
    ok = solver.solve(step=FS(), sys=None, output_mgr=None, verbose=False)
print("ok", ok, "stats", solver.last_solve_stats)
print("residuals per assembly:", ["%.3e" % v for v in log[:20]])
