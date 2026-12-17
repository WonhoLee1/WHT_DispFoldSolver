"""
c3d10_numba.py
==============
Numba Kernel for Standard 3D 10-Node Quadratic Tetrahedron (C3D10) Elements.

Note: Abaqus C3D10M modifies shape functions for contact consistency (strictly positive
nodal forces) and enforces constant volumetric strain with hourglass stabilization.
This kernel is an honest standard 4-point quadratic tetrahedron (C3D10).
"""

from __future__ import annotations
import numpy as np

from dispsolver.material3d.numba_materials import material_dispatch_3d

try:
    import numba
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


if HAS_NUMBA:
    # 4-point Gauss Quadrature natural coordinates & weights for 3D Tet10
    _A_TET10 = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0  # ~ 0.58541020
    _B_TET10 = (5.0 - np.sqrt(5.0)) / 20.0        # ~ 0.13819660

    _GAUSS_POINTS_NATURAL_TET10 = np.array([
        [_A_TET10, _B_TET10, _B_TET10],
        [_B_TET10, _A_TET10, _B_TET10],
        [_B_TET10, _B_TET10, _A_TET10],
        [_B_TET10, _B_TET10, _B_TET10]
    ], dtype=np.float64)

    _GAUSS_WEIGHTS_TET10 = np.array([1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0, 1.0 / 24.0], dtype=np.float64)

    @njit(fastmath=True)
    def _sd3d_tet10(xi: float, eta: float, zeta: float) -> np.ndarray:
        """Evaluate 10-node natural shape derivatives dN_i / d(xi, eta, zeta) (3, 10)."""
        x, y, z = xi, eta, zeta
        w = 1.0 - x - y - z

        dN = np.zeros((3, 10), dtype=np.float64)

        # dN / dxi
        dN[0, 0] = 1.0 - 4.0 * w
        dN[0, 1] = 4.0 * x - 1.0
        dN[0, 2] = 0.0
        dN[0, 3] = 0.0
        dN[0, 4] = 4.0 * (w - x)
        dN[0, 5] = 4.0 * y
        dN[0, 6] = -4.0 * y
        dN[0, 7] = -4.0 * z
        dN[0, 8] = 4.0 * z
        dN[0, 9] = 0.0

        # dN / deta
        dN[1, 0] = 1.0 - 4.0 * w
        dN[1, 1] = 0.0
        dN[1, 2] = 4.0 * y - 1.0
        dN[1, 3] = 0.0
        dN[1, 4] = -4.0 * x
        dN[1, 5] = 4.0 * x
        dN[1, 6] = 4.0 * (w - y)
        dN[1, 7] = -4.0 * z
        dN[1, 8] = 0.0
        dN[1, 9] = 4.0 * z

        # dN / dzeta
        dN[2, 0] = 1.0 - 4.0 * w
        dN[2, 1] = 0.0
        dN[2, 2] = 0.0
        dN[2, 3] = 4.0 * z - 1.0
        dN[2, 4] = -4.0 * x
        dN[2, 5] = 0.0
        dN[2, 6] = -4.0 * y
        dN[2, 7] = 4.0 * (w - z)
        dN[2, 8] = 4.0 * x
        dN[2, 9] = 4.0 * y

        return dN

    @njit(fastmath=True)
    def compute_c3d10_element_numba(coords: np.ndarray, u_elem: np.ndarray, C_mat: np.ndarray):
        """Compute 3D 10-node Tet10 element stiffness (30x30) and internal force vector (30)."""
        K_elem = np.zeros((30, 30), dtype=np.float64)
        f_int = np.zeros(30, dtype=np.float64)

        for pt_idx in range(4):
            xi = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 0]
            eta = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 1]
            zeta = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 2]
            weight = _GAUSS_WEIGHTS_TET10[pt_idx]

            dN_dxi = _sd3d_tet10(xi, eta, zeta)

            # 3x3 Jacobian matrix
            J = dN_dxi @ coords
            detJ = (
                J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) -
                J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) +
                J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
            )

            invJ = np.zeros((3, 3), dtype=np.float64)
            invJ[0, 0] = (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) / detJ
            invJ[0, 1] = (J[0, 2] * J[2, 1] - J[0, 1] * J[2, 2]) / detJ
            invJ[0, 2] = (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) / detJ

            invJ[1, 0] = (J[1, 2] * J[2, 0] - J[1, 0] * J[2, 2]) / detJ
            invJ[1, 1] = (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) / detJ
            invJ[1, 2] = (J[0, 2] * J[1, 0] - J[0, 0] * J[1, 2]) / detJ

            invJ[2, 0] = (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]) / detJ
            invJ[2, 1] = (J[0, 1] * J[2, 0] - J[0, 0] * J[2, 1]) / detJ
            invJ[2, 2] = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / detJ

            # Physical derivatives dN / dX = invJ @ dN_dxi (3, 10)
            dN_dX = invJ @ dN_dxi

            # Construct 6 x 30 Strain-Displacement B matrix
            B = np.zeros((6, 30), dtype=np.float64)
            for i in range(10):
                B[0, 3*i + 0] = dN_dX[0, i]
                B[1, 3*i + 1] = dN_dX[1, i]
                B[2, 3*i + 2] = dN_dX[2, i]

                B[3, 3*i + 0] = dN_dX[1, i]
                B[3, 3*i + 1] = dN_dX[0, i]

                B[4, 3*i + 1] = dN_dX[2, i]
                B[4, 3*i + 2] = dN_dX[1, i]

                B[5, 3*i + 0] = dN_dX[2, i]
                B[5, 3*i + 2] = dN_dX[0, i]

            strain = B @ u_elem
            stress = C_mat @ strain

            dV = detJ * weight
            K_elem += (B.T @ C_mat @ B) * dV
            f_int += (B.T @ stress) * dV

        return K_elem, f_int

    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d10_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        C_mat: np.ndarray
    ):
        """Parallel OpenMP mesh assembly kernel for C3D10 Tet10 elements."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 30), dtype=np.float64)
        K_elems = np.zeros((n_elems, 30, 30), dtype=np.float64)

        for e in prange(n_elems):
            nodes_e = elem_conn[e]
            coords_e = np.zeros((10, 3), dtype=np.float64)
            u_e = np.zeros(30, dtype=np.float64)

            for i in range(10):
                nid = nodes_e[i]
                coords_e[i, 0] = node_coords[nid, 0]
                coords_e[i, 1] = node_coords[nid, 1]
                coords_e[i, 2] = node_coords[nid, 2]

                u_e[3*i + 0] = u_global[3*nid + 0]
                u_e[3*i + 1] = u_global[3*nid + 1]
                u_e[3*i + 2] = u_global[3*nid + 2]

            Ke, fe = compute_c3d10_element_numba(coords_e, u_e, C_mat)
            K_elems[e] = Ke
            f_elems[e] = fe

        return f_elems, K_elems

    @njit(fastmath=True)
    def compute_c3d10_umat_element_numba(
        coords: np.ndarray,
        u_elem: np.ndarray,
        mat_type: int,
        props: np.ndarray,
        sdvs: np.ndarray,
        dt: float = 1.0,
    ):
        """C3D10 element via material_dispatch_3d per Gauss point (A21, mirrors
        c3d20_numba.compute_c3d20_umat_element_numba). sdvs: (4, max_sdv)."""
        K_elem = np.zeros((30, 30), dtype=np.float64)
        f_int = np.zeros(30, dtype=np.float64)
        error_flag = 0
        I_3x3 = np.eye(3, dtype=np.float64)

        for pt_idx in range(4):
            xi = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 0]
            eta = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 1]
            zeta = _GAUSS_POINTS_NATURAL_TET10[pt_idx, 2]
            weight = _GAUSS_WEIGHTS_TET10[pt_idx]

            dN_dxi = _sd3d_tet10(xi, eta, zeta)
            J = dN_dxi @ coords
            detJ = (
                J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) -
                J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) +
                J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
            )
            if detJ <= 0.0:
                return K_elem, f_int, 1

            invJ = np.zeros((3, 3), dtype=np.float64)
            invJ[0, 0] = (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) / detJ
            invJ[0, 1] = (J[0, 2] * J[2, 1] - J[0, 1] * J[2, 2]) / detJ
            invJ[0, 2] = (J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]) / detJ
            invJ[1, 0] = (J[1, 2] * J[2, 0] - J[1, 0] * J[2, 2]) / detJ
            invJ[1, 1] = (J[0, 0] * J[2, 2] - J[0, 2] * J[2, 0]) / detJ
            invJ[1, 2] = (J[0, 2] * J[1, 0] - J[0, 0] * J[1, 2]) / detJ
            invJ[2, 0] = (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]) / detJ
            invJ[2, 1] = (J[0, 1] * J[2, 0] - J[0, 0] * J[2, 1]) / detJ
            invJ[2, 2] = (J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) / detJ

            dN_dX = invJ @ dN_dxi

            B = np.zeros((6, 30), dtype=np.float64)
            for i in range(10):
                B[0, 3*i + 0] = dN_dX[0, i]
                B[1, 3*i + 1] = dN_dX[1, i]
                B[2, 3*i + 2] = dN_dX[2, i]
                B[3, 3*i + 0] = dN_dX[1, i]
                B[3, 3*i + 1] = dN_dX[0, i]
                B[4, 3*i + 1] = dN_dX[2, i]
                B[4, 3*i + 2] = dN_dX[1, i]
                B[5, 3*i + 0] = dN_dX[2, i]
                B[5, 3*i + 2] = dN_dX[0, i]

            strain = B @ u_elem
            vol_ratio = 1.0 + strain[0] + strain[1] + strain[2]
            sdv_gp = sdvs[pt_idx] if sdvs.shape[0] > pt_idx else np.zeros(0, dtype=np.float64)

            stress, C_tangent, sdv_new, mat_err = material_dispatch_3d(
                mat_type, props, sdv_gp, strain, I_3x3, vol_ratio, dt
            )
            if mat_err != 0:
                error_flag = mat_err

            if sdvs.shape[0] > pt_idx:
                n_sdv_copy = min(sdvs.shape[1], sdv_new.shape[0])
                for i in range(n_sdv_copy):
                    sdvs[pt_idx, i] = sdv_new[i]

            dV = detJ * weight
            f_int += (B.T @ stress) * dV
            K_elem += (B.T @ C_tangent @ B) * dV

        return K_elem, f_int, error_flag

    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d10_umat_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        elem_mat_types: np.ndarray,
        elem_props: np.ndarray,
        elem_sdvs: np.ndarray,
        dt: float = 1.0,
    ):
        """Parallel C3D10 assembly through material_dispatch_3d (nonlinear materials).
        Linear-elastic elements keep the legacy kernel in the solver dispatch."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 30), dtype=np.float64)
        K_elems = np.zeros((n_elems, 30, 30), dtype=np.float64)
        elem_errs = np.zeros(n_elems, dtype=np.int32)

        for e in prange(n_elems):
            coords_e = np.zeros((10, 3), dtype=np.float64)
            u_e = np.zeros(30, dtype=np.float64)
            for i in range(10):
                nid = elem_conn[e, i]
                coords_e[i, 0] = node_coords[nid, 0]
                coords_e[i, 1] = node_coords[nid, 1]
                coords_e[i, 2] = node_coords[nid, 2]
                u_e[3*i + 0] = u_global[3*nid + 0]
                u_e[3*i + 1] = u_global[3*nid + 1]
                u_e[3*i + 2] = u_global[3*nid + 2]

            K_e, f_e, err_e = compute_c3d10_umat_element_numba(
                coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt)
            K_elems[e] = K_e
            f_elems[e] = f_e
            elem_errs[e] = err_e

        has_err = 0
        for e in range(n_elems):
            if elem_errs[e] != 0:
                has_err = 1
                break
        return f_elems, K_elems, has_err

    # Legacy aliases
    compute_c3d10m_element_numba = compute_c3d10_element_numba
    assemble_mesh_c3d10m_numba = assemble_mesh_c3d10_numba
