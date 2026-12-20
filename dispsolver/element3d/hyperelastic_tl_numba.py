"""Finite-strain hyperelastic continuum elements (2D plane strain and 3D), total Lagrangian.

One kernel for every element without further assumptions.  The element enters as a table of shape function
derivatives and weights; the material enters through its own strain energy W.  Potential of an element:

    Pi = int W(Fbar) dV0,    Fbar = F (Jbar / J)^(1/n),    Jbar = int J dV0 / V0          (fbar = True)
    Pi = int W(F) dV0                                                                      (fbar = False)

with n the dimension of the element.  This is the selectively reduced integration of Abaqus for first-order
quadrilaterals and hexahedra (Theory Guide 3.2.4, "Solid isoparametric quadrilaterals and hexahedra"): in plane
strain only the in-plane part of F is modified and F33 stays 1.  The internal force and the stiffness are the
first and second variations of Pi, so the stiffness is symmetric.

With g_a = F^-T dN_a/dX, gbar_a = int J g_a dV0 / (V0 Jbar), and dL = sum du_a (x) g_a:

    dLbar    = dL + (d_thetabar - tr dL) / n I,       d_thetabar = sum du_a . gbar_a
    dPi      = int tau : dLbar dV0
    D dPi    = int { dLbar : c : DLbar + tau : [dLbar^T DLbar] + b tau : dL + a tau : DL + a b n p
                     + p [tr(dL DL) + M - d_thetabar D_thetabar] } dV0

with a, b the volumetric corrections (d_thetabar - tr dL) / n of the two variations, p = tr_n(tau) / n and
M = int J (tr dL tr DL - tr(dL DL)) dV0 / (V0 Jbar).  Without fbar the corrections and the last line vanish.
"""
import numpy as np
from numba import njit, prange

from dispsolver.material3d.numba_materials import material_dispatch_3d

# ------------------------------------------------------------------ element tables (reference coordinates)
_G2, _G3 = 1.0 / np.sqrt(3.0), np.sqrt(0.6)
_QUAD = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
_HEX = [(x, y, z) for z in (-1, 1) for x, y in _QUAD]
_TRI = [(0, 0), (1, 0), (0, 1)]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_TRI3GP = [(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)]
_A4, _B4 = (5 + 3 * np.sqrt(5)) / 20, (5 - np.sqrt(5)) / 20


def _mid(nodes, edges):
    return nodes + [tuple((a + b) / 2 for a, b in zip(nodes[i], nodes[j])) for i, j in edges]


_QUAD8 = _mid(_QUAD, [(0, 1), (1, 2), (2, 3), (3, 0)])
_TRI6 = _mid(_TRI, [(0, 1), (1, 2), (2, 0)])
_TET10 = _mid(_TET, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])
_WEDGE = [(x, y, z) for z in (-1, 1) for x, y in _TRI]
_BILINEAR = [(0, 0), (1, 0), (0, 1), (1, 1)]
_P2 = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]

# serendipity hexahedron, nodes as in c3d20_numba.py: corners, then the mid-edge nodes 9-20
_HEX20 = _mid([tuple(map(float, n)) for n in _HEX], [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                                     (0, 4), (1, 5), (2, 6), (3, 7)])
_HEX20_POWERS = [(i, j, k) for i in range(3) for j in range(3) for k in range(3) if (i, j, k).count(2) <= 1]
_HEX20_WT = {-_G3: 5 / 9, 0.0: 8 / 9, _G3: 5 / 9}
_HEX20_PTS = [(a, b, c) for a in _HEX20_WT for b in _HEX20_WT for c in _HEX20_WT]

# rule: (nodes, monomial exponents that span the shape functions, Gauss points, weights, F-bar).  The points are in
# the order of the small-strain kernels, so the state variables of a point keep their row when NLGEOM changes.
_RULES = {
    "QUAD4_FBAR": (_QUAD, _BILINEAR, [(a * _G2, b * _G2) for a, b in _QUAD], [1.0] * 4, True),
    "TRI3": (_TRI, _BILINEAR[:3], [(1 / 3, 1 / 3)], [0.5], False),
    "TRI6": (_TRI6, _P2, _TRI3GP, [1 / 6] * 3, False),
    "QUAD8": (_QUAD8, _P2 + [(2, 1), (1, 2)], None, None, False),
    "QUAD8_REDUCED": (_QUAD8, _P2 + [(2, 1), (1, 2)], None, None, False),
    "HEX8_FBAR": (_HEX, [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                  [(a, b, c) for a in (-_G2, _G2) for b in (-_G2, _G2) for c in (-_G2, _G2)], [1.0] * 8, True),
    "TET4": (_TET, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0.25, 0.25, 0.25)], [1 / 6], False),
    "TET10": (_TET10, [(i, j, k) for i in range(3) for j in range(3 - i) for k in range(3 - i - j)],
              None, [1 / 24] * 4, False),
    "WEDGE6": (_WEDGE, [(i, j, k) for k in (0, 1) for i, j in _BILINEAR[:3]],
               [(a, b, s * _G2) for s in (-1, 1) for a, b in _TRI3GP], [1 / 6] * 6, False),
    "HEX20": (_HEX20, _HEX20_POWERS, _HEX20_PTS,
              [_HEX20_WT[a] * _HEX20_WT[b] * _HEX20_WT[c] for a, b, c in _HEX20_PTS], False),
    "HEX20_REDUCED": (_HEX20, _HEX20_POWERS,
                      [(a, b, c) for a in (-_G2, _G2) for b in (-_G2, _G2) for c in (-_G2, _G2)], [1.0] * 8, False),
}


def element_table(rule: str):
    """(dN, w, fbar): dN[gp, node, direction] = dN_node / dxi_direction, w[gp], and the F-bar switch."""
    nodes, powers, points, weights, fbar = _RULES[rule]
    if rule == "TET10":
        from dispsolver.element3d.c3d10_numba import _GAUSS_POINTS_NATURAL_TET10 as points
    elif rule == "QUAD8":
        from dispsolver.element2d.cpe8_numba import _GPS_3X3 as points, _WTS_3X3 as weights
    elif rule == "QUAD8_REDUCED":
        from dispsolver.element2d.cpe8_numba import _GPS_2X2 as points, _WTS_2X2 as weights
    nodes, points, powers = np.array(nodes, float), np.array(points, float), np.array(powers)
    # shape functions are the combinations of the monomials that are 1 at one node and 0 at the others
    coef = np.linalg.inv(np.prod(nodes[:, None, :] ** powers[None], axis=2))
    dN = np.empty((len(points), len(nodes), nodes.shape[1]))
    for d in range(nodes.shape[1]):
        lower = powers.copy()
        lower[:, d] = np.maximum(lower[:, d] - 1, 0)
        dN[:, :, d] = (powers[:, d] * np.prod(points[:, None, :] ** lower[None], axis=2)) @ coef
    return dN, np.array(weights, float), bool(fbar)


# ------------------------------------------------------------------ kernel
@njit(cache=True)
def _inv_det(A):
    n = A.shape[0]
    B = np.empty((n, n))
    if n == 2:
        det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
        if det == 0.0:
            return B, 0.0
        B[0, 0] = A[1, 1] / det; B[1, 1] = A[0, 0] / det
        B[0, 1] = -A[0, 1] / det; B[1, 0] = -A[1, 0] / det
        return B, det
    c00 = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]
    c01 = A[1, 2] * A[2, 0] - A[1, 0] * A[2, 2]
    c02 = A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]
    det = A[0, 0] * c00 + A[0, 1] * c01 + A[0, 2] * c02
    if det == 0.0:
        return B, 0.0
    B[0, 0] = c00 / det; B[1, 0] = c01 / det; B[2, 0] = c02 / det
    B[0, 1] = (A[0, 2] * A[2, 1] - A[0, 1] * A[2, 2]) / det
    B[1, 1] = (A[0, 0] * A[2, 2] - A[0, 2] * A[2, 0]) / det
    B[2, 1] = (A[0, 1] * A[2, 0] - A[0, 0] * A[2, 1]) / det
    B[0, 2] = (A[0, 1] * A[1, 2] - A[0, 2] * A[1, 1]) / det
    B[1, 2] = (A[0, 2] * A[1, 0] - A[0, 0] * A[1, 2]) / det
    B[2, 2] = (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) / det
    return B, det


@njit(cache=True)
def element_kinematics(X, x, dN, w, fbar):
    """(F, J, g, dV, ratio, Jbar, gbar, error) at the Gauss points; ratio = (Jbar / J)^(1/n)."""
    ng, nn, n = dN.shape
    F = np.zeros((ng, n, n)); J = np.empty(ng); g = np.empty((ng, nn, n)); dV = np.empty(ng)
    ratio = np.ones(ng); gbar = np.zeros((nn, n))
    V = 0.0; vol = 0.0
    for q in range(ng):
        Jinv, detX = _inv_det(X.T.copy() @ dN[q].copy())
        if not detX > 0.0:
            return F, J, g, dV, ratio, 1.0, gbar, 1
        G = dN[q].copy() @ Jinv
        F[q] = x.T.copy() @ G
        Finv, J[q] = _inv_det(F[q].copy())
        if not J[q] > 0.0:
            return F, J, g, dV, ratio, 1.0, gbar, 1
        g[q] = G @ Finv
        dV[q] = w[q] * detX
        V += dV[q]; vol += J[q] * dV[q]
    Jbar = vol / V
    if fbar:
        for q in range(ng):
            ratio[q] = (Jbar / J[q]) ** (1.0 / n)
            gbar += g[q] * (J[q] * dV[q] / vol)
    return F, J, g, dV, ratio, Jbar, gbar, 0


@njit(cache=True)
def material_point(F, ratio, mat_type, props, sdv, dt):
    """2nd Piola-Kirchhoff stress, tangent dS/dE and the new state at the (modified) deformation gradient."""
    n = F.shape[0]
    Fb = np.eye(3)
    for i in range(n):
        for j in range(n):
            Fb[i, j] = ratio * F[i, j]
    C = Fb.T.copy() @ Fb
    E = np.array([0.5 * (C[0, 0] - 1.0), 0.5 * (C[1, 1] - 1.0), 0.5 * (C[2, 2] - 1.0), C[0, 1], C[1, 2], C[0, 2]])
    S, D, sdv_new, err = material_dispatch_3d(mat_type, props, sdv, E, Fb, 1.0, dt)
    return Fb, S, D, sdv_new, err


@njit(cache=True)
def spatial_operators(Fb, S, D, n):
    """(T, Sv, Dv, tau): dE = T dL with dL the velocity gradient of Fb (row major, engineering shear strains), the
    stress and tangent in the components of an n-dimensional element, and the Kirchhoff stress."""
    nv = 3 if n == 2 else 6
    voigt_i = np.array([0, 1, 0]) if n == 2 else np.array([0, 1, 2, 0, 1, 0])
    voigt_j = np.array([0, 1, 1]) if n == 2 else np.array([0, 1, 2, 1, 2, 2])
    row = np.array([0, 1, 3]) if n == 2 else np.arange(6)
    T = np.zeros((nv, n * n)); Dv = np.empty((nv, nv)); Sv = np.empty(nv); tau = np.zeros((n, n))
    for v in range(nv):
        Sv[v] = S[row[v]]
        for v2 in range(nv):
            Dv[v, v2] = D[row[v], row[v2]]
        a, b = voigt_i[v], voigt_j[v]
        scale = 0.5 if a == b else 1.0
        for i in range(n):
            for j in range(n):
                T[v, i * n + j] = scale * (Fb[i, a] * Fb[j, b] + Fb[j, a] * Fb[i, b])
                tau[i, j] += Sv[v] * T[v, i * n + j]
    return T, Sv, Dv, tau


@njit(cache=True)
def hyperelastic_element(X, u, dN, w, fbar, mat_type, props, sdvs, dt):
    ng, nn, n = dN.shape
    nd = nn * n
    f = np.zeros(nd); K = np.zeros((nd, nd))
    x = X + u
    F, J, g, dV, ratio, Jbar, gbar, err = element_kinematics(X, x, dN, w, fbar)
    if err:
        return f, K, 1
    L = np.zeros((n * n, nd))
    geo = np.zeros((n * n, n * n)); a = np.zeros(nd); tl = np.zeros(nd); tb = np.zeros(nd); tr = np.zeros(nd)
    if fbar:
        for m in range(nn):
            for i in range(n):
                tb[m * n + i] = gbar[m, i]
    M = np.zeros((nd, nd)); p_sum = 0.0; vol = 0.0
    failed = 0
    for q in range(ng):
        Fb, S, D, sdv_new, err = material_point(F[q], ratio[q], mat_type, props, sdvs[q].copy(), dt)
        if err:
            failed = 1
        for s in range(min(len(sdv_new), sdvs.shape[1])):
            sdvs[q, s] = sdv_new[s]
        T, Sv, Dv, tau = spatial_operators(Fb, S, D, n)
        p = 0.0
        for i in range(n):
            p += tau[i, i] / n
        for m in range(nn):
            for i in range(n):
                tr[m * n + i] = g[q, m, i]
        if fbar:
            a[:] = (tb - tr) / n
        L[:] = 0.0
        for m in range(nn):
            for i in range(n):
                for j in range(n):
                    L[i * n + j, m * n + i] += g[q, m, j]
        if fbar:
            for i in range(n):
                L[i * n + i] += a
        B = T @ L
        f += B.T @ Sv * dV[q]
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    geo[i * n + j, i * n + k] = tau[j, k]
        K += (B.T @ (Dv @ B) + L.T @ (geo @ L)) * dV[q]
        if fbar:
            for m in range(nn):                      # tau : dL with the unmodified dL
                for i in range(n):
                    t = 0.0
                    for j in range(n):
                        t += tau[i, j] * g[q, m, j]
                    tl[m * n + i] = t
            p_sum += p * dV[q]
            Jv = J[q] * dV[q]
            vol += Jv
            for r in range(nd):
                for s in range(nd):
                    cross = g[q, r // n, s % n] * g[q, s // n, r % n]          # tr(dL DL)
                    K[r, s] += p * cross * dV[q]
                    M[r, s] += Jv * (tr[r] * tr[s] - cross)
            # tau : (dLbar DLbar - dL DL) = b tau : dL + a tau : DL + a b n p
            for r in range(nd):
                for s in range(nd):
                    K[r, s] += (a[s] * tl[r] + a[r] * tl[s] + a[r] * a[s] * n * p) * dV[q]
    if fbar:
        for r in range(nd):
            for s in range(nd):
                K[r, s] += p_sum * (M[r, s] / vol - tb[r] * tb[s])
    return f, K, failed


@njit(cache=True, parallel=True)
def assemble_mesh_hyperelastic_tl(node_coords, elem_conn, u_global, elem_mat_types, elem_props, elem_sdvs, dt,
                                  dN, w, fbar):
    ne, nn, n = elem_conn.shape[0], dN.shape[1], dN.shape[2]
    f = np.zeros((ne, nn * n)); K = np.zeros((ne, nn * n, nn * n)); errors = np.zeros(ne, dtype=np.int64)
    for e in prange(ne):
        X = np.empty((nn, n)); u = np.empty((nn, n))
        for m in range(nn):
            for i in range(n):
                X[m, i] = node_coords[elem_conn[e, m], i]
                u[m, i] = u_global[elem_conn[e, m] * n + i]
        f[e], K[e], errors[e] = hyperelastic_element(X, u, dN, w, fbar, elem_mat_types[e], elem_props[e],
                                                     elem_sdvs[e], dt)
    return f, K, int(errors.sum() > 0)
