"""Uzawa AL under full step: trace the residual to see stall vs divergence."""
import sys
import numpy as np
sys.path.insert(0, "tests")
from test_dual_mortar_2d import _create_2d_block_fixture

solver, contact, slave_segs, master_segs, nid_to_idx = _create_2d_block_fixture(
    n_top_x=4, n_bot_x=3, augmented_lagrange=True
)
log = []
orig = solver.assemble_system
def asm(u, dt=1.0, **kw):
    K, f = orig(u, dt=dt, **kw)
    log.append(float(np.linalg.norm(np.asarray(f))))
    return K, f
solver.assemble_system = asm
converged, iters = solver.solve_step(dt=1.0, max_iters=60, augment_relaxation=1.0)
print("converged", converged, "iters", iters, "assemblies", len(log))
print(["%.3e" % v for v in log[:40]])
