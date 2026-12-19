"""Diagnose CPE4I multilayer 2-point bending divergence under the variational CR."""
import numpy as np
from benchmark_element.mechanics_patches_2d import make_multilayer_two_point_bending_mesh_2d
from benchmark_element.two_point_bending_multilayer_theory import (
    MultilayerTwoPointBendingTheory, get_standard_display_stackup,
)
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.element2d.cr_wrapper_2d import (
    _extract_corotational_variational_quad2d, compute_cpe4i_element_numba,
)

# 1) FD check on a RECTANGULAR (axis-aligned) quad
coords = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 0.5], [0.0, 0.5]], dtype=np.float64)
th = np.deg2rad(40.0)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
u_def = np.array([[0.0, 0.0], [0.03, 0.016], [0.044, 0.024], [-0.008, 0.010]], dtype=np.float64)
x = (coords + u_def) @ R.T + np.array([1.2, -0.7])
u = (x - coords).reshape(8)
props = np.zeros(24); props[0] = 4000.0; props[1] = 0.30

def kern(c, uu):
    Rl, ul, p, q, g, H, G = _extract_corotational_variational_quad2d(c, uu)
    fl, Kl, err = compute_cpe4i_element_numba(c, ul, 0, props, np.zeros((4, 8)), 1.0, None)
    return Rl, p, q, g, H, G, fl, Kl, err

Rl, p, q, g, H, G, fl, Kl, err = kern(coords, u)
Kfd = np.zeros((8, 8))
h = 1e-7
for j in range(8):
    up = u.copy(); um = u.copy(); up[j] += h; um[j] -= h
    _, _, _, _, _, _, fp, _, _ = kern(coords, up)
    _, _, _, _, _, _, fm, _, _ = kern(coords, um)
    Kfd[:, j] = (fp - fm) / (2 * h)
print("rect FD:", float(np.linalg.norm((G.T @ Kl) - Kfd) / max(np.linalg.norm(Kfd), 1e-30)))

# 2) benchmark divergence trace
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
for s in range(1, n_substeps + 1):
    frac = s / float(n_substeps)
    ramp = frac * frac * (3.0 - 2.0 * frac)
    step_disp = disp_y * ramp * 0.15
    for nid in groups["right"]:
        solver.fix_dof(nid, 1, step_disp)
    for nid in groups["left"]:
        solver.fix_dof(nid, 1, -step_disp)
    conv, iters = solver.solve_step(dt=1.0, max_iters=35)
    # element error flag / min corner J
    print(f"substep {s}: conv={conv} iters={iters} err_flag={getattr(solver,'last_error',None)}")
    if not conv:
        break
