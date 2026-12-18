"""RED tests for DynamicSolver3D._is_symmetric() global off-diagonal scaling defect.

Issue:
DynamicSolver3D._is_symmetric() scales asymmetry by the global max off-diagonal
entry (`1e-10 * abs(off).max()`). When a model mixes a stiff symmetric block
(e.g. O(1e11) steel/glass or AL penalty) with a weak unsymmetric block
(e.g. O(1) soft PSA friction tangent), the weak block's large local asymmetry
is masked as "symmetric" (returns True) and PARDISO factors only the upper
triangle with mtype=2, returning the wrong solution vector.

Expected right now:
- The 2 mixed-scale unsymmetric tests FAIL (RED).
- The 3 symmetry/roundoff/1e15-BC control tests PASS.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D


def _make_1elem_solver3d() -> DynamicSolver3D:
    mesh = Mesh3D()
    coords = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    for nid, (x, y, z) in enumerate(coords, start=1):
        mesh.add_node(nid, x, y, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=0)
    return DynamicSolver3D(mesh, {"E": 1000.0, "nu": 0.3}, nlgeom=False)


def _block_matrix(size: int, top_left_2x2: np.ndarray, bottom_right_2x2: np.ndarray) -> csr_matrix:
    """Build sparse matrix of size `size` with two 2x2 blocks at [0:2, 0:2] and [2:4, 2:4] and I elsewhere."""
    dense = np.eye(size, dtype=np.float64)
    dense[0:2, 0:2] = top_left_2x2
    dense[2:4, 2:4] = bottom_right_2x2
    return csr_matrix(dense)


def test_is_symmetric_detects_weak_unsymmetric_block_beside_stiff_symmetric_block():
    """A 2x2 O(1) block with 40% asymmetry must read False even beside an O(1e11) symmetric block."""
    stiff_sym = np.array([[2.0e11, -1.0e11], [-1.0e11, 2.0e11]], dtype=np.float64)
    weak_unsym = np.array([[2.0, -1.0], [-0.2, 2.0]], dtype=np.float64)
    K = _block_matrix(4, stiff_sym, weak_unsym)
    assert DynamicSolver3D._is_symmetric(K) is False


def test_dynamic3d_solve_linear_matches_dense_for_mixed_scale_unsymmetric_system():
    """DynamicSolver3D._solve_linear must solve a mixed-scale unsymmetric system to dense accuracy."""
    stiff_sym = np.array([[2.0e11, -1.0e11], [-1.0e11, 2.0e11]], dtype=np.float64)
    weak_unsym = np.array([[2.0, -1.0], [-0.2, 2.0]], dtype=np.float64)
    K = _block_matrix(24, stiff_sym, weak_unsym)

    rhs = np.zeros(24, dtype=np.float64)
    rhs[0] = 1.0e11
    rhs[2:4] = [1.0, 1.0]
    x_ref = np.linalg.solve(K.toarray(), rhs)

    solver = _make_1elem_solver3d()
    try:
        assert solver.pardiso_solver is not None
        x_solver = solver._solve_linear(K, rhs)
    finally:
        solver.close()

    np.testing.assert_allclose(x_solver, x_ref, rtol=1e-9, atol=1e-12)


def test_is_symmetric_true_for_exact_symmetric_mixed_scale():
    """Control: exact symmetric blocks with 1e11 scale contrast must still return True."""
    stiff_sym = np.array([[2.0e11, -1.0e11], [-1.0e11, 2.0e11]], dtype=np.float64)
    weak_sym = np.array([[2.0, -0.6], [-0.6, 2.0]], dtype=np.float64)
    K = _block_matrix(4, stiff_sym, weak_sym)
    assert DynamicSolver3D._is_symmetric(K) is True


def test_is_symmetric_true_for_roundoff_level_asymmetry():
    """Control: roundoff asymmetry (1e-13 relative to local scale) must return True."""
    stiff = np.array([[2.0e11, -1.0e11], [-1.0e11 + 1.0e-2, 2.0e11]], dtype=np.float64)
    weak = np.array([[2.0, -0.6], [-0.6 + 2.0e-13, 2.0]], dtype=np.float64)
    K = _block_matrix(4, stiff, weak)
    assert DynamicSolver3D._is_symmetric(K) is True


def test_is_symmetric_unaffected_by_1e15_prescribed_diagonal_penalty():
    """Control: 1e15 diagonal Dirichlet penalties (zeroed off-diagonals) must not mask or flip symmetry."""
    bc_penalty = np.diag([1.0e15, 1.0e15])
    free_sym = np.array([[2.0, -0.6], [-0.6, 2.0]], dtype=np.float64)
    free_unsym = np.array([[2.0, -1.0], [-0.2, 2.0]], dtype=np.float64)

    K_sym = _block_matrix(4, bc_penalty, free_sym)
    K_unsym = _block_matrix(4, bc_penalty, free_unsym)

    assert DynamicSolver3D._is_symmetric(K_sym) is True
    assert DynamicSolver3D._is_symmetric(K_unsym) is False
