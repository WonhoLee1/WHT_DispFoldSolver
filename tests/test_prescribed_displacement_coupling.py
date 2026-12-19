"""A prescribed displacement acts on the free equations through K_fp.

apply_boundary_conditions zeroes the columns of the fixed DOFs; the right-hand side then needs
-K_fp (target - u_p).  Without it the first iteration moved the fixed nodes alone, the elements next to them were
crushed, and Newton's method started from that state (45 degree bending: residual 1710 instead of 171)."""
import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from dispsolver.mesh2d.mesh2d import Mesh2D
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

MAT = {0: {"E": 1000.0, "nu": 0.3}}


def _bar(dim, n=4):
    if dim == 2:
        mesh, faces = Mesh2D(), [(0.0, 0.0), (0.0, 1.0)]
        for i in range(n + 1):
            for j, (_, y) in enumerate(faces):
                mesh.add_node(2 * i + j + 1, float(i), y)
        for e in range(n):
            mesh.add_element(e + 1, [2 * e + 1, 2 * e + 3, 2 * e + 4, 2 * e + 2], "CPE4", pid=0)
        solver, m = DynamicSolver2D(mesh, materials=MAT, nlgeom=False), 2
    else:
        mesh = Mesh3D()
        for i in range(n + 1):
            for j, (y, z) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                mesh.add_node(4 * i + j + 1, float(i), float(y), float(z))
        for e in range(n):
            a = 4 * e
            mesh.add_element(e + 1, [a + 1, a + 5, a + 6, a + 2, a + 4, a + 8, a + 7, a + 3], "C3D8", pid=0)
        solver, m = DynamicSolver3D(mesh, materials=MAT, nlgeom=False), 4
    for k in range(m):
        for d in range(dim):
            solver.fix_dof(k + 1, d, 0.0)
            solver.fix_dof(m * n + k + 1, d, 0.01 * (d + 1))
    return solver


@pytest.mark.parametrize("csr", [True, False])
@pytest.mark.parametrize("dim", [2, 3])
def test_one_linear_solve_gives_the_exact_solution(dim, csr):
    solver = _bar(dim)
    p = np.array(sorted(solver.fixed_dofs))
    v = np.array([solver.fixed_dofs[i] for i in p])
    free = np.setdiff1d(np.arange(solver.num_dofs), p)
    u0 = np.random.default_rng(1).normal(scale=1e-3, size=solver.num_dofs)       # part of the target already applied
    K, f = solver.assemble_system(u0, dt=1.0)[:2]
    K = K.tocsr().copy()

    exact = u0.copy()
    exact[p] = v
    exact[free] += spsolve(K[free][:, free].tocsc(), -f[free] - K[free][:, p] @ (v - u0[p]))

    K_bc, r_bc = solver.apply_boundary_conditions(K if csr else K.tocoo(), -f, u0)
    np.testing.assert_allclose(u0 + spsolve(K_bc.tocsc(), r_bc), exact, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_linear_problem_is_solved_by_the_first_iteration(dim):
    solver = _bar(dim)
    converged, iterations = solver.solve_step(dt=1.0)
    assert converged and iterations <= 2
    f = solver.assemble_system(solver.u, dt=1.0)[1]
    free = np.setdiff1d(np.arange(solver.num_dofs), list(solver.fixed_dofs))
    assert np.abs(f[free]).max() < 1e-10 * np.abs(f).max()
