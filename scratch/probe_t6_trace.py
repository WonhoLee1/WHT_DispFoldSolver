"""Trace the Armijo line search during CPE4I multilayer 2-point bending substep 2."""
import numpy as np
from benchmark_element.mechanics_patches_2d import make_multilayer_two_point_bending_mesh_2d
from benchmark_element.two_point_bending_multilayer_theory import (
    MultilayerTwoPointBendingTheory, get_standard_display_stackup,
)
from dispsolver.solver2d.dynamic2d import DynamicSolver2D

layers = get_standard_display_stackup("3layer")
theory = MultilayerTwoPointBendingTheory(layers=layers, D=20.0, shear_efficiency=0.45)
L, nx = 80.0, 40
mesh, groups, elem_pids = make_multilayer_two_point_bending_mesh_2d("CPE4I", layers=layers, L=L, nx=nx, ny_per_layer=2)
materials = {idx + 1: {"E": l.E, "nu": l.nu} for idx, l in enumerate(layers)}
solver = DynamicSolver2D(mesh, materials=materials, nlgeom=True)
for nid in groups["apex_nodes"]:
    solver.fix_dof(nid, 0, 0.0)
y_target_half = 0.5 * 20.0
cur_y_top = 0.5 * theory.total_thickness
disp_y = y_target_half - cur_y_top
n_substeps = 5

orig_solve = solver._solve_step_newton
trace = []
def traced(dt=1.0, tol=1e-5, max_iters=25, **kw):
    import dispsolver.solver2d.dynamic2d as d2
    # monkeypatch the line search internal? simpler: record residual norms via assemble
    res = orig_solve(dt=dt, tol=tol, max_iters=max_iters, **kw)
    return res
# Instrument: patch np prints inside _solve_step_newton via verbose-like capture is complex;
# instead record per-iteration residuals by wrapping assemble_system calls.
orig_asm = solver.assemble_system
log = []
def asm(u, dt=1.0, **kw):
    K, f = orig_asm(u, dt=dt, **kw)
    log.append((float(np.linalg.norm(f)), u.copy()))
    return K, f
solver.assemble_system = asm

for s in range(1, 3):
    frac = s / float(n_substeps)
    ramp = frac * frac * (3.0 - 2.0 * frac)
    step_disp = disp_y * ramp * 0.15
    for nid in groups["right"]:
        solver.fix_dof(nid, 1, step_disp)
    for nid in groups["left"]:
        solver.fix_dof(nid, 1, -step_disp)
    log.clear()
    conv, iters = solver.solve_step(dt=1.0, max_iters=35)
    print(f"--- substep {s}: conv={conv} iters={iters}, {len(log)} assemblies")
    prev = None
    for i, (rn, uu) in enumerate(log):
        marker = ""
        if prev is not None and prev > 0.0:
            marker = f" ratio={rn/prev:.4g}"
        print(f"  asm {i}: |f|={rn:.6e}{marker}")
        prev = rn
