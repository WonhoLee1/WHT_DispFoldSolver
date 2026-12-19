"""CPE6M for finite-strain hyperelasticity: three uniform-strain quadrilaterals around a centre node.

The triangle is divided into one quadrilateral per corner (corner, midside, centre, midside).  The centre node carries
two displacement components of its own, eliminated in the element; its reference position is
-1/15 of the sum of the corners + 2/5 of the sum of the midside nodes (US patent 6,044,210).  With zero strain the
stiffness reproduces the element matrix written by Abaqus 2024 (1e-9, the precision of the material tangent).

Each quadrilateral carries the stress of its mean deformation gradient F: Pi = A W(F).  (The volumetric correction
Fbar = F (J / det F)^(1/n) that C3D10M needs is the identity here: in 2D the area ratio J of a quadrilateral equals the
determinant of its mean deformation gradient.)

Hourglass control: the xi eta mode of each quadrilateral with incompatible modes eliminated for a constant Jacobian,
U = sum_k d_k (j_k . y)^2 / 2, y = gamma . x, j_k = dx/dxi_k at the centre (current), and from the initial state
d_k = 4/3 det(J0) E / (1 - nu^2) / |j_k|^4.
"""
import numpy as np
from numba import njit, prange

from dispsolver.element3d.hyperelastic_tl_numba import _inv_det, material_point, spatial_operators

A_TRI, B_TRI = -1.0 / 15.0, 2.0 / 5.0
_CELLS = np.array([[0, 3, 6, 5], [1, 4, 6, 3], [2, 5, 6, 4]])
_DN = np.array([[-0.25, 0.25, 0.25, -0.25], [-0.25, -0.25, 0.25, 0.25]])       # dN/dxi, dN/deta at the centre
_H = np.array([1.0, -1.0, 1.0, -1.0])


@njit(cache=True)
def _area_gradient(x):
    """(area, d area / d x_a) of a quadrilateral."""
    g = np.empty((4, 2)); area = 0.0
    for a in range(4):
        b, c = (a + 1) % 4, (a + 3) % 4
        g[a, 0] = 0.5 * (x[b, 1] - x[c, 1])
        g[a, 1] = 0.5 * (x[c, 0] - x[b, 0])
        area += 0.5 * (x[a, 0] * x[b, 1] - x[b, 0] * x[a, 1])
    return area, g


@njit(cache=True)
def _cell(X, x, mat_type, props, sdv, dt):
    """(f, K, new state, error) of one quadrilateral."""
    f = np.zeros(8); K = np.zeros((8, 8))
    A, G0 = _area_gradient(X)
    if not A > 0.0:
        return f, K, sdv, 1
    G0 = G0 / A
    F = x.T.copy() @ G0
    Finv, detF = _inv_det(F)
    if not detF > 0.0:
        return f, K, sdv, 1
    Fb, S, D, sdv_new, err = material_point(F, 1.0, mat_type, props, sdv, dt)
    T, Sv, Dv, tau = spatial_operators(Fb, S, D, 2)
    g = G0 @ Finv
    L = np.zeros((4, 8)); geo = np.zeros((4, 4))
    for m in range(4):
        for i in range(2):
            L[2 * i, 2 * m + i] = g[m, 0]; L[2 * i + 1, 2 * m + i] = g[m, 1]
    geo[:2, :2] = tau; geo[2:, 2:] = tau
    B = T @ L
    f += B.T @ Sv * A
    K += (B.T @ (Dv @ B) + L.T @ (geo @ L)) * A

    # hourglass control with the moduli of the undeformed material
    _, _, D0, _, _ = material_point(np.eye(2), 1.0, mat_type, props, np.zeros_like(sdv), dt)
    G, lam = D0[3, 3], D0[0, 1]
    modulus = 4.0 * G * (lam + G) / (lam + 2.0 * G)                                    # E / (1 - nu^2)
    gamma = 0.25 * (_H - G0 @ (X.T.copy() @ _H))
    y = x.T.copy() @ gamma
    j0 = _DN @ X; j = _DN @ x
    det0 = j0[0, 0] * j0[1, 1] - j0[0, 1] * j0[1, 0]
    for k in range(2):
        d_k = 4.0 / 3.0 * det0 * modulus / (j0[k, 0] ** 2 + j0[k, 1] ** 2) ** 2
        strain = j[k, 0] * y[0] + j[k, 1] * y[1]
        b = np.empty(8)
        for m in range(4):
            for i in range(2):
                b[2 * m + i] = _DN[k, m] * y[i] + gamma[m] * j[k, i]
        f += d_k * strain * b
        for r in range(8):
            for s in range(8):
                K[r, s] += d_k * b[r] * b[s]
                if r % 2 == s % 2:
                    K[r, s] += d_k * strain * (_DN[k, r // 2] * gamma[s // 2] + gamma[r // 2] * _DN[k, s // 2])
    return f, K, sdv_new, err


@njit(cache=True)
def _with_centre_node(X6, u6, mat_type, props, sdvs, dt):
    """(f, K, error) of the six nodes, and the reference and current positions of all seven; sdvs is replaced by the
    new state."""
    X = np.empty((7, 2)); x = np.empty((7, 2))
    X[:6] = X6; x[:6] = X6 + u6
    for i in range(2):
        X[6, i] = A_TRI * X[:3, i].sum() + B_TRI * X[3:6, i].sum()
        x[6, i] = A_TRI * x[:3, i].sum() + B_TRI * x[3:6, i].sum()
    f = np.zeros(14); K = np.zeros((14, 14)); new = sdvs.copy()
    for it in range(30):
        f[:] = 0.0; K[:] = 0.0
        failed = 0
        for c in range(3):
            Xc = np.empty((4, 2)); xc = np.empty((4, 2))
            for m in range(4):
                Xc[m] = X[_CELLS[c, m]]; xc[m] = x[_CELLS[c, m]]
            fc, Kc, state, err = _cell(Xc, xc, mat_type, props, sdvs[c].copy(), dt)
            if err:
                failed = 1
            for s in range(min(len(state), sdvs.shape[1])):
                new[c, s] = state[s]
            for r in range(8):
                rr = 2 * _CELLS[c, r // 2] + r % 2
                f[rr] += fc[r]
                for s in range(8):
                    K[rr, 2 * _CELLS[c, s // 2] + s % 2] += Kc[r, s]
        if failed:
            return np.zeros(12), np.zeros((12, 12)), 1, X, x
        Kinv, det = _inv_det(K[12:, 12:].copy())
        if det == 0.0:
            return np.zeros(12), np.zeros((12, 12)), 1, X, x
        dx = -(Kinv @ f[12:].copy())
        size = np.abs(X[:3] - X[6]).max()
        if np.abs(dx).max() <= 1e-13 * size:
            sdvs[:] = new
            return f[:12].copy(), K[:12, :12] - K[:12, 12:].copy() @ (Kinv @ K[12:, :12].copy()), 0, X, x
        x[6] += dx * min(1.0, 0.2 * size / max(np.abs(dx).max(), 1e-300))
    return np.zeros(12), np.zeros((12, 12)), 1, X, x


@njit(cache=True)
def cpe6m_hyperelastic_element(X6, u6, mat_type, props, sdvs, dt):
    """(f, K, error) of the six nodes; sdvs is replaced by the new state."""
    f, K, err, _, _ = _with_centre_node(X6, u6, mat_type, props, sdvs, dt)
    return f, K, err


def cell_deformation(X6, u6, mat_type, props, sdvs):
    """(F, area) of the three quadrilaterals at equilibrium of the centre node; the stored state is not changed."""
    _, _, err, X, x = _with_centre_node(X6, u6, mat_type, props, sdvs[:3].copy(), 0.0)
    if err:
        return None
    out = [_area_gradient(X[c].copy()) for c in _CELLS]
    return [(x[c].T @ (g / A), A) for c, (A, g) in zip(_CELLS, out)]


@njit(cache=True, parallel=True)
def assemble_mesh_cpe6m_hyperelastic(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt):
    ne = elem_conn.shape[0]
    f = np.zeros((ne, 12)); K = np.zeros((ne, 12, 12)); errors = np.zeros(ne, dtype=np.int64)
    for e in prange(ne):
        X = np.empty((6, 2)); u = np.empty((6, 2))
        for m in range(6):
            for i in range(2):
                X[m, i] = node_coords[elem_conn[e, m], i]
                u[m, i] = u_global[elem_conn[e, m] * 2 + i]
        state = elem_sdvs[e, :3].copy()
        f[e], K[e], errors[e] = cpe6m_hyperelastic_element(X, u, elem_mat_types[e], elem_props[e], state, dt)
        elem_sdvs[e, :3] = state
    return f, K, int(errors.sum() > 0)
