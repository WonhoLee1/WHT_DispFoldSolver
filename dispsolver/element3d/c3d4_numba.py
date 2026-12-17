"""
c3d4_numba.py
=============
Numba Kernel for Standard 3D 4-Node Linear Tetrahedron (C3D4) Elements.

Note: Bonet & Burton (1998) Average Nodal Pressure (ANP) requires a 2-pass
global mesh-wide nodal volume averaging scheme (Va = sum 1/4 V^(e), theta_a = va / Va).
On an isolated single element, theta_a == J and ANP collapses identically to standard C3D4.
This kernel is an honest 1-point linear tetrahedron element (C3D4).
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
    @njit(fastmath=True)
    def compute_c3d4_element_numba(coords: np.ndarray, u_elem: np.ndarray, C_mat: np.ndarray):
        """Compute 3D 4-node Tet4 element stiffness (12x12) and internal force vector (12)."""
        # Natural derivatives dN / d(xi, eta, zeta) for Tet4 (3, 4)
        dN_dxi = np.array([
            [-1.0,  1.0,  0.0,  0.0],
            [-1.0,  0.0,  1.0,  0.0],
            [-1.0,  0.0,  0.0,  1.0]
        ], dtype=np.float64)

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

        # Physical derivatives dN / dX = invJ @ dN_dxi (3, 4)
        dN_dX = invJ @ dN_dxi

        # Construct 6 x 12 Strain-Displacement B matrix
        B = np.zeros((6, 12), dtype=np.float64)
        for i in range(4):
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

        # Tet4 Volume V = detJ / 6.0
        Ve = abs(detJ) / 6.0

        f_int = (B.T @ stress) * Ve
        K_elem = (B.T @ C_mat @ B) * Ve

        return K_elem, f_int

    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d4_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        C_mat: np.ndarray
    ):
        """Parallel OpenMP mesh assembly kernel for C3D4 Tet4 elements."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 12), dtype=np.float64)
        K_elems = np.zeros((n_elems, 12, 12), dtype=np.float64)

        for e in prange(n_elems):
            nodes_e = elem_conn[e]
            coords_e = np.zeros((4, 3), dtype=np.float64)
            u_e = np.zeros(12, dtype=np.float64)

            for i in range(4):
                nid = nodes_e[i]
                coords_e[i, 0] = node_coords[nid, 0]
                coords_e[i, 1] = node_coords[nid, 1]
                coords_e[i, 2] = node_coords[nid, 2]

                u_e[3*i + 0] = u_global[3*nid + 0]
                u_e[3*i + 1] = u_global[3*nid + 1]
                u_e[3*i + 2] = u_global[3*nid + 2]

            Ke, fe = compute_c3d4_element_numba(coords_e, u_e, C_mat)
            K_elems[e] = Ke
            f_elems[e] = fe

        return f_elems, K_elems

    @njit(fastmath=True)
    def compute_c3d4_umat_element_numba(
        coords: np.ndarray,
        u_elem: np.ndarray,
        mat_type: int,
        props: np.ndarray,
        sdvs: np.ndarray,
        dt: float = 1.0,
    ):
        """C3D4 element via material_dispatch_3d at the single GP (A21, mirrors
        the C3D20 UMAT pattern). sdvs: (1, max_sdv) or empty."""
        dN_dxi = np.array([
            [-1.0,  1.0,  0.0,  0.0],
            [-1.0,  0.0,  1.0,  0.0],
            [-1.0,  0.0,  0.0,  1.0]
        ], dtype=np.float64)

        J = dN_dxi @ coords
        detJ = (
            J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) -
            J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0]) +
            J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0])
        )
        if detJ <= 0.0:
            return np.zeros((12, 12), dtype=np.float64), np.zeros(12, dtype=np.float64), 1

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

        B = np.zeros((6, 12), dtype=np.float64)
        for i in range(4):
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
        I_3x3 = np.eye(3, dtype=np.float64)
        sdv_gp = sdvs[0] if sdvs.shape[0] > 0 else np.zeros(0, dtype=np.float64)

        stress, C_tangent, sdv_new, mat_err = material_dispatch_3d(
            mat_type, props, sdv_gp, strain, I_3x3, vol_ratio, dt
        )

        if sdvs.shape[0] > 0:
            n_sdv_copy = min(sdvs.shape[1], sdv_new.shape[0])
            for i in range(n_sdv_copy):
                sdvs[0, i] = sdv_new[i]

        Ve = abs(detJ) / 6.0
        f_int = (B.T @ stress) * Ve
        K_elem = (B.T @ C_tangent @ B) * Ve
        return K_elem, f_int, mat_err

    @njit(parallel=True, fastmath=True, nogil=True)
    def assemble_mesh_c3d4_umat_numba(
        node_coords: np.ndarray,
        elem_conn: np.ndarray,
        u_global: np.ndarray,
        elem_mat_types: np.ndarray,
        elem_props: np.ndarray,
        elem_sdvs: np.ndarray,
        dt: float = 1.0,
    ):
        """Parallel C3D4 assembly through material_dispatch_3d (nonlinear materials).
        Linear-elastic elements keep the legacy kernel in the solver dispatch."""
        n_elems = elem_conn.shape[0]
        f_elems = np.zeros((n_elems, 12), dtype=np.float64)
        K_elems = np.zeros((n_elems, 12, 12), dtype=np.float64)
        elem_errs = np.zeros(n_elems, dtype=np.int32)

        for e in prange(n_elems):
            coords_e = np.zeros((4, 3), dtype=np.float64)
            u_e = np.zeros(12, dtype=np.float64)
            for i in range(4):
                nid = elem_conn[e, i]
                coords_e[i, 0] = node_coords[nid, 0]
                coords_e[i, 1] = node_coords[nid, 1]
                coords_e[i, 2] = node_coords[nid, 2]
                u_e[3*i + 0] = u_global[3*nid + 0]
                u_e[3*i + 1] = u_global[3*nid + 1]
                u_e[3*i + 2] = u_global[3*nid + 2]

            K_e, f_e, err_e = compute_c3d4_umat_element_numba(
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
    compute_c3d4_anp_element_numba = compute_c3d4_element_numba
    assemble_mesh_c3d4_anp_numba = assemble_mesh_c3d4_numba
