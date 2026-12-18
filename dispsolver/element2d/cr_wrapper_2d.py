"""
cr_wrapper_2d.py
================
Universal Co-Rotational (CR) Kinematic Wrapper for 2D Solid Elements.
Enables large-rotation, geometrically non-linear (NLGEOM) capability
for arbitrary 2D core element formulations:
- CPE4I_CR: 4-node Incompatible EAS Quad + Corotational
- CPE4H_CR: 4-node Mixed u-P Hybrid Quad + Corotational
- CPE4R_CR: 4-node Reduced-Integration Hourglass Quad + Corotational
- CPE6M_CR: 6-node Modified Quadratic Triangle + Corotational

Theory:
- Felippa & Haugen (2005) Unified Corotational Framework, VARIATIONAL
  (work-consistent) pull-back (P2-1 Stage B, R6 / seam S6):
  u_loc = R (x - xc) - (X - Xc), R cur->local from the xi-edge pair
  e = sum_a c_a x_a with c = (-1/2, 1/2, 1/2, -1/2),
      G = T + (W y) g^T,
      f = G^T f_loc = T^T f_loc + g m,   m = f_loc . (W y),
      K = G^T K_loc G + a g^T + g a^T - g g^T (f_loc . y) + m H,
      a = T^T (W^T f_loc),  H = d2 theta / du2.
  A small-strain local kernel is in moment balance about the REFERENCE
  coordinates X, not the deformed ones y, so m != 0 in general: dropping
  the force term g m leaves a couple on the element (the 22% hinge-moment
  error of the pre-T6 transform). Requires K_loc = d f_loc / d u_loc;
  the CPE4R hourglass / CPE4_CR distortion forces live inside f_loc, K_loc.
- Hyperelastic CPE4H core is total Lagrangian and bypasses the wrapper
  (Stage A), so it needs no pull-back at all.
"""

from __future__ import annotations
import numpy as np
from numba import njit, prange

from dispsolver.element2d.cpe4i_numba import compute_cpe4i_element_numba
from dispsolver.element2d.cpe4h_numba import compute_cpe4h_element_numba
from dispsolver.element2d.cpe4ih_numba import compute_cpe4ih_element_numba
from dispsolver.element2d.cpe4r_numba import compute_cpe4r_element_numba
from dispsolver.element2d.cpe6m_numba import compute_cpe6m_element_numba
from dispsolver.material3d.numba_materials import is_hyperelastic_material


# ==============================================================================
# 2D 4-node Quad Corotational Kinematics (variational, R6)
# ==============================================================================

@njit(fastmath=False)
def _extract_corotational_variational_quad2d(coords: np.ndarray, u_elem: np.ndarray):
    """Exact variational CR kinematics for 4-node Quad: R, u_loc, p, q, g_th, H_th, G_loc.

    R cur->local from the xi-edge pair (e = 0.5*((x1+x2)-(x0+x3)) == sum_a c_a x_a with
    c = (-1/2, 1/2, 1/2, -1/2)); theta = atan2 of e minus its reference value, so
    g_th = d theta / d u and H_th = d2 theta / d u2 are the derivatives of THIS
    definition (changing the frame definition requires re-deriving g and H).
    p = local positions y, q = W y with W = [[0, 1], [-1, 0]] (dR = W R dtheta),
    G = T + q g^T with T = blockdiag(R) minus the mean (T a = R a for any zero-mean a).
    """
    x_curr = np.zeros((4, 2), dtype=np.float64)
    for a in range(4):
        x_curr[a, 0] = coords[a, 0] + u_elem[2 * a + 0]
        x_curr[a, 1] = coords[a, 1] + u_elem[2 * a + 1]

    v1_ref = 0.5 * ((coords[1] + coords[2]) - (coords[0] + coords[3]))
    v1_cur = 0.5 * ((x_curr[1] + x_curr[2]) - (x_curr[0] + x_curr[3]))

    vx = v1_cur[0]
    vy = v1_cur[1]
    L2 = vx * vx + vy * vy
    if L2 < 1e-28:
        L2 = 1e-28
    len_cur = np.sqrt(L2)
    L4 = L2 * L2

    len_ref = np.sqrt(v1_ref[0] * v1_ref[0] + v1_ref[1] * v1_ref[1])
    if len_ref < 1e-14:
        len_ref = 1e-14

    e1_ref0 = v1_ref[0] / len_ref
    e1_ref1 = v1_ref[1] / len_ref
    e1_cur0 = vx / len_cur
    e1_cur1 = vy / len_cur

    cos_th = e1_cur0 * e1_ref0 + e1_cur1 * e1_ref1
    sin_th = e1_cur1 * e1_ref0 - e1_cur0 * e1_ref1

    R = np.array([
        [ cos_th, sin_th],
        [-sin_th, cos_th],
    ], dtype=np.float64)

    xc_ref0 = 0.25 * (coords[0, 0] + coords[1, 0] + coords[2, 0] + coords[3, 0])
    xc_ref1 = 0.25 * (coords[0, 1] + coords[1, 1] + coords[2, 1] + coords[3, 1])
    xc_cur0 = 0.25 * (x_curr[0, 0] + x_curr[1, 0] + x_curr[2, 0] + x_curr[3, 0])
    xc_cur1 = 0.25 * (x_curr[0, 1] + x_curr[1, 1] + x_curr[2, 1] + x_curr[3, 1])

    p = np.zeros(8, dtype=np.float64)
    q = np.zeros(8, dtype=np.float64)
    u_loc = np.zeros(8, dtype=np.float64)
    for a in range(4):
        dx_c0 = x_curr[a, 0] - xc_cur0
        dx_c1 = x_curr[a, 1] - xc_cur1
        dx_r0 = coords[a, 0] - xc_ref0
        dx_r1 = coords[a, 1] - xc_ref1

        px = R[0, 0] * dx_c0 + R[0, 1] * dx_c1
        py = R[1, 0] * dx_c0 + R[1, 1] * dx_c1
        p[2 * a + 0] = px
        p[2 * a + 1] = py
        q[2 * a + 0] = py          # q = W y: (W y)_x = y_y, (W y)_y = -y_x
        q[2 * a + 1] = -px
        u_loc[2 * a + 0] = px - dx_r0
        u_loc[2 * a + 1] = py - dx_r1

    w = np.array([-0.5, 0.5, 0.5, -0.5], dtype=np.float64)
    g_th = np.zeros(8, dtype=np.float64)
    for a in range(4):
        g_th[2 * a + 0] = w[a] * (-vy / L2)
        g_th[2 * a + 1] = w[a] * (vx / L2)

    m00 = (2.0 * vx * vy) / L4
    m01 = (vy * vy - vx * vx) / L4
    m11 = -m00
    H_th = np.zeros((8, 8), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            wab = w[a] * w[b]
            H_th[2 * a + 0, 2 * b + 0] = wab * m00
            H_th[2 * a + 0, 2 * b + 1] = wab * m01
            H_th[2 * a + 1, 2 * b + 0] = wab * m01
            H_th[2 * a + 1, 2 * b + 1] = wab * m11

    G_loc = np.zeros((8, 8), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            pc = 0.75 if a == b else -0.25   # T: R at every node with the mean removed
            G_loc[2 * a + 0, 2 * b + 0] = pc * R[0, 0]
            G_loc[2 * a + 0, 2 * b + 1] = pc * R[0, 1]
            G_loc[2 * a + 1, 2 * b + 0] = pc * R[1, 0]
            G_loc[2 * a + 1, 2 * b + 1] = pc * R[1, 1]
    for i in range(8):
        qi = q[i]
        for j in range(8):
            G_loc[i, j] += qi * g_th[j]      # G = T + (W y) g^T

    return R, u_loc, p, q, g_th, H_th, G_loc


@njit(fastmath=False)
def _transform_corotational_variational_quad2d(
    R: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    g_th: np.ndarray,
    H_th: np.ndarray,
    G_loc: np.ndarray,
    f_loc: np.ndarray,
    K_loc: np.ndarray,
):
    """Consistent variational pull-back fe = G_loc^T f_loc and Ke = G_loc^T K_loc G_loc + K_sigma.

    K_sigma collects the derivatives of G (the rotation gradient):
    a g^T + g a^T - g g^T (f_loc . y) + m H_th with a = T^T (W^T f_loc) and
    m = f_loc . (W y). f_loc from a small-strain kernel is in moment balance
    about the REFERENCE X, not the deformed y, so m is generally nonzero and
    the FORCE carries the g m term (dropping it leaves a couple on the element).
    K stays symmetric when K_loc is; it is NOT symmetrized (a non-symmetric
    K_loc, e.g. F-bar or non-associated plasticity, stays non-symmetric).
    """
    fe = G_loc.T @ f_loc

    cos_th = R[0, 0]
    sin_th = R[0, 1]
    # R'(th)^T = [[-sin_th, -cos_th], [cos_th, -sin_th]] = R^T W^T, so
    # a = T^T (W^T f_loc) = (R^T W^T f_loc) minus its mean over the nodes.
    ftilde = np.zeros(8, dtype=np.float64)
    mean0 = 0.0
    mean1 = 0.0
    for a in range(4):
        flx = f_loc[2 * a + 0]
        fly = f_loc[2 * a + 1]
        tx = -sin_th * flx - cos_th * fly
        ty = cos_th * flx - sin_th * fly
        ftilde[2 * a + 0] = tx
        ftilde[2 * a + 1] = ty
        mean0 += tx
        mean1 += ty
    mean0 *= 0.25
    mean1 *= 0.25

    h = np.zeros(8, dtype=np.float64)
    for a in range(4):
        h[2 * a + 0] = ftilde[2 * a + 0] - mean0
        h[2 * a + 1] = ftilde[2 * a + 1] - mean1

    c1 = 0.0
    c2 = 0.0
    for i in range(8):
        c1 += q[i] * f_loc[i]        # m  = f_loc . (W y)
        c2 -= p[i] * f_loc[i]        # -(f_loc . y)

    Ke = G_loc.T @ K_loc @ G_loc
    for i in range(8):
        hi = h[i]
        gi = g_th[i]
        for j in range(8):
            Ke[i, j] += hi * g_th[j] + gi * h[j] + c2 * gi * g_th[j] + c1 * H_th[i, j]

    return fe, Ke


# ==============================================================================
# 2D 6-node Triangle Corotational Kinematics (CPE6M)
# ==============================================================================

@njit(fastmath=True)
def _extract_corotational_frame_tri6_2d(coords: np.ndarray, u_elem: np.ndarray):
    """Extract 2x2 rotation matrix R and 12-element deformational displacement u_loc for Tri6."""
    x_curr = np.zeros((6, 2), dtype=np.float64)
    for a in range(6):
        x_curr[a, 0] = coords[a, 0] + u_elem[2 * a + 0]
        x_curr[a, 1] = coords[a, 1] + u_elem[2 * a + 1]

    # Base side vector: from corner node 0 to corner node 1
    v1_ref = coords[1] - coords[0]
    v1_cur = x_curr[1] - x_curr[0]

    len_cur = np.sqrt(v1_cur[0] * v1_cur[0] + v1_cur[1] * v1_cur[1])
    len_ref = np.sqrt(v1_ref[0] * v1_ref[0] + v1_ref[1] * v1_ref[1])
    if len_cur < 1e-14:
        len_cur = 1e-14
    if len_ref < 1e-14:
        len_ref = 1e-14

    e1_ref = v1_ref / len_ref
    e1_cur = v1_cur / len_cur

    cos_th = e1_cur[0] * e1_ref[0] + e1_cur[1] * e1_ref[1]
    sin_th = e1_cur[1] * e1_ref[0] - e1_cur[0] * e1_ref[1]

    R = np.array([
        [ cos_th, sin_th],
        [-sin_th, cos_th]
    ], dtype=np.float64)

    xc_ref0 = (coords[0, 0] + coords[1, 0] + coords[2, 0] + coords[3, 0] + coords[4, 0] + coords[5, 0]) / 6.0
    xc_ref1 = (coords[0, 1] + coords[1, 1] + coords[2, 1] + coords[3, 1] + coords[4, 1] + coords[5, 1]) / 6.0

    xc_cur0 = (x_curr[0, 0] + x_curr[1, 0] + x_curr[2, 0] + x_curr[3, 0] + x_curr[4, 0] + x_curr[5, 0]) / 6.0
    xc_cur1 = (x_curr[0, 1] + x_curr[1, 1] + x_curr[2, 1] + x_curr[3, 1] + x_curr[4, 1] + x_curr[5, 1]) / 6.0

    u_loc = np.zeros(12, dtype=np.float64)
    for a in range(6):
        dx_c0 = x_curr[a, 0] - xc_cur0
        dx_c1 = x_curr[a, 1] - xc_cur1

        dx_r0 = coords[a, 0] - xc_ref0
        dx_r1 = coords[a, 1] - xc_ref1

        xl_a = R[0, 0] * dx_c0 + R[0, 1] * dx_c1
        yl_a = R[1, 0] * dx_c0 + R[1, 1] * dx_c1

        u_loc[2 * a + 0] = xl_a - dx_r0
        u_loc[2 * a + 1] = yl_a - dx_r1

    return R, u_loc, x_curr


@njit(fastmath=True)
def _transform_corotational_system_tri6_2d(R: np.ndarray, f_loc: np.ndarray, K_loc: np.ndarray):
    """Transform 12-element f_loc and 12x12 K_loc from local corotational frame to global frame."""
    RT = R.T
    fe = np.zeros(12, dtype=np.float64)
    for a in range(6):
        fl_x = f_loc[2 * a + 0]
        fl_y = f_loc[2 * a + 1]
        fe[2 * a + 0] = RT[0, 0] * fl_x + RT[0, 1] * fl_y
        fe[2 * a + 1] = RT[1, 0] * fl_x + RT[1, 1] * fl_y

    Ke = np.zeros((12, 12), dtype=np.float64)
    for a in range(6):
        for b in range(6):
            Klab = K_loc[2 * a: 2 * a + 2, 2 * b: 2 * b + 2]
            Kab = RT @ Klab @ R
            Ke[2 * a: 2 * a + 2, 2 * b: 2 * b + 2] = Kab

    return fe, Ke


# ==============================================================================
# Specific Element Compute Kernels (CPE4I_CR, CPE4H_CR, CPE4R_CR, CPE6M_CR)
# ==============================================================================
# A13-1: every compute_*_cr takes an optional elem_stress_init row (Abaqus
# plane order xx yy zz xy) and adds its force IN THE ELEMENT FRAME (reference
# coords) before the co-rotational transform -- the initial stress is carried
# with the element, the same convention the 3D "native" kernels use.

from dispsolver.element2d.initial_stress2d import initial_stress_force_single_2d


@njit(fastmath=True)
def compute_cpe4i_cr_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls=None, elem_stress_init=None):
    R, u_loc, p, q, g_th, H_th, G_loc = _extract_corotational_variational_quad2d(coords, u_elem)
    f_loc, K_loc, err = compute_cpe4i_element_numba(coords, u_loc, mat_type, props, sdvs, dt, elem_controls)
    if elem_stress_init is not None and elem_stress_init.shape[0] >= 4:
        f_loc += initial_stress_force_single_2d(coords, elem_stress_init[:4])
    fe, Ke = _transform_corotational_variational_quad2d(R, p, q, g_th, H_th, G_loc, f_loc, K_loc)
    return fe, Ke, err


@njit(fastmath=True)
def compute_cpe4h_cr_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls=None, elem_stress_init=None):
    if is_hyperelastic_material(mat_type):
        return compute_cpe4h_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls)
    R, u_loc, p, q, g_th, H_th, G_loc = _extract_corotational_variational_quad2d(coords, u_elem)
    f_loc, K_loc, err = compute_cpe4h_element_numba(coords, u_loc, mat_type, props, sdvs, dt, elem_controls)
    if elem_stress_init is not None and elem_stress_init.shape[0] >= 4:
        f_loc += initial_stress_force_single_2d(coords, elem_stress_init[:4])
    fe, Ke = _transform_corotational_variational_quad2d(R, p, q, g_th, H_th, G_loc, f_loc, K_loc)
    return fe, Ke, err


@njit(fastmath=True)
def compute_cpe4r_cr_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls=None, elem_stress_init=None):
    R, u_loc, p, q, g_th, H_th, G_loc = _extract_corotational_variational_quad2d(coords, u_elem)
    f_loc, K_loc, err = compute_cpe4r_element_numba(coords, u_loc, mat_type, props, sdvs, dt, elem_controls)
    if elem_stress_init is not None and elem_stress_init.shape[0] >= 4:
        f_loc += initial_stress_force_single_2d(coords, elem_stress_init[:4])
    fe, Ke = _transform_corotational_variational_quad2d(R, p, q, g_th, H_th, G_loc, f_loc, K_loc)
    return fe, Ke, err


@njit(fastmath=True)
def compute_cpe6m_cr_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls=None, elem_stress_init=None):
    R, u_loc, _ = _extract_corotational_frame_tri6_2d(coords, u_elem)
    f_loc, K_loc, err = compute_cpe6m_element_numba(coords, u_loc, mat_type, props, sdvs, dt, elem_controls)
    if elem_stress_init is not None and elem_stress_init.shape[0] >= 4:
        f_loc += initial_stress_force_single_2d(coords, elem_stress_init[:4])
    fe, Ke = _transform_corotational_system_tri6_2d(R, f_loc, K_loc)
    return fe, Ke, err


@njit(fastmath=True)
def compute_cpe4ih_cr_element_numba(coords, u_elem, mat_type, props, sdvs, dt, elem_controls=None, elem_stress_init=None):
    R, u_loc, p, q, g_th, H_th, G_loc = _extract_corotational_variational_quad2d(coords, u_elem)
    f_loc, K_loc, err = compute_cpe4ih_element_numba(coords, u_loc, mat_type, props, sdvs, dt, elem_controls)
    if elem_stress_init is not None and elem_stress_init.shape[0] >= 4:
        f_loc += initial_stress_force_single_2d(coords, elem_stress_init[:4])
    fe, Ke = _transform_corotational_variational_quad2d(R, p, q, g_th, H_th, G_loc, f_loc, K_loc)
    return fe, Ke, err


# ==============================================================================
# Parallel Mesh Assembly Dispatchers
# ==============================================================================

@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe4i_cr_numba(node_coords_all, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt, elem_controls=None, elem_stress_init=None):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 8), dtype=np.float64)
    k_elems = np.zeros((n_elems, 8, 8), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)
    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((4, 2), dtype=np.float64)
        u_e = np.zeros(8, dtype=np.float64)
        for i in range(4):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]
        fe, Ke, err = compute_cpe4i_cr_element_numba(coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt, elem_controls[e] if elem_controls is not None else None, elem_stress_init[e] if elem_stress_init is not None else np.empty(0, dtype=np.float64))
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err
    return f_elems, k_elems, int(np.sum(errors))


@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe4h_cr_numba(node_coords_all, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt, elem_controls=None, elem_stress_init=None):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 8), dtype=np.float64)
    k_elems = np.zeros((n_elems, 8, 8), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)
    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((4, 2), dtype=np.float64)
        u_e = np.zeros(8, dtype=np.float64)
        for i in range(4):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]
        fe, Ke, err = compute_cpe4h_cr_element_numba(coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt, elem_controls[e] if elem_controls is not None else None, elem_stress_init[e] if elem_stress_init is not None else np.empty(0, dtype=np.float64))
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err
    return f_elems, k_elems, int(np.sum(errors))


@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe4ih_cr_numba(node_coords_all, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt, elem_controls=None, elem_stress_init=None):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 8), dtype=np.float64)
    k_elems = np.zeros((n_elems, 8, 8), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)
    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((4, 2), dtype=np.float64)
        u_e = np.zeros(8, dtype=np.float64)
        for i in range(4):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]
        fe, Ke, err = compute_cpe4ih_cr_element_numba(coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt, elem_controls[e] if elem_controls is not None else None, elem_stress_init[e] if elem_stress_init is not None else np.empty(0, dtype=np.float64))
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err
    return f_elems, k_elems, int(np.sum(errors))


@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe4r_cr_numba(node_coords_all, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt, elem_controls=None, elem_stress_init=None):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 8), dtype=np.float64)
    k_elems = np.zeros((n_elems, 8, 8), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)
    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((4, 2), dtype=np.float64)
        u_e = np.zeros(8, dtype=np.float64)
        for i in range(4):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]
        fe, Ke, err = compute_cpe4r_cr_element_numba(coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt, elem_controls[e] if elem_controls is not None else None, elem_stress_init[e] if elem_stress_init is not None else np.empty(0, dtype=np.float64))
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err
    return f_elems, k_elems, int(np.sum(errors))


@njit(parallel=True, fastmath=True)
def assemble_mesh_cpe6m_cr_numba(node_coords_all, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt, elem_controls=None, elem_stress_init=None):
    n_elems = elem_conn.shape[0]
    f_elems = np.zeros((n_elems, 12), dtype=np.float64)
    k_elems = np.zeros((n_elems, 12, 12), dtype=np.float64)
    errors = np.zeros(n_elems, dtype=np.int32)
    for e in prange(n_elems):
        conn_e = elem_conn[e]
        coords_e = np.zeros((6, 2), dtype=np.float64)
        u_e = np.zeros(12, dtype=np.float64)
        for i in range(6):
            nid = conn_e[i]
            coords_e[i, 0] = node_coords_all[nid, 0]
            coords_e[i, 1] = node_coords_all[nid, 1]
            u_e[2 * i + 0] = u_global[2 * nid + 0]
            u_e[2 * i + 1] = u_global[2 * nid + 1]
        fe, Ke, err = compute_cpe6m_cr_element_numba(coords_e, u_e, elem_mat_types[e], elem_props[e], elem_sdvs[e], dt, elem_controls[e] if elem_controls is not None else None, elem_stress_init[e] if elem_stress_init is not None else np.empty(0, dtype=np.float64))
        f_elems[e] = fe
        k_elems[e] = Ke
        errors[e] = err
    return f_elems, k_elems, int(np.sum(errors))
