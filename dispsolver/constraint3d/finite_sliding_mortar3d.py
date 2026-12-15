"""
finite_sliding_mortar3d.py
===========================
Finite-sliding 3D mortar contact: the overlap of slave and master facets is recomputed at
every displacement, and the tangent is the exact derivative of the assembled force.

For slave node a, with Psi_a = sum_c A_ac N_c on each slave facet:

    num_a = sum_pairs int Psi_a (x_m - x_s) . n dA        penetration integral, > 0 closed
    p_a   = <lambda_a + k num_a / D_a>                    nodal pressure, <.> = max(0, .)
    f     = -sum_pairs int (sum_a p_a Psi_a) (N_s, -N_m) n dA

x_m is the closest point of the master facet to x_s and n its normal there, oriented towards
the slave.  DUAL: A = D M^-1 makes Psi biorthogonal to N (Wohlmuth 2000); STANDARD: A = I.
M_ab = int N_a N_b and D_a = int N_a cover only the part of the facet that overlaps the master,
so a uniform penetration of a partly covered facet gives the uniform pressure on that part
(Cichosz & Bischoff 2011; Popp, Seitz, Gee & Wall 2013).

Coulomb friction.  With the operators D^n, M^n of the last converged state n, per node:

    g_a  = int Psi_a (x_s - x_m) dA / D_a                 gap vector
    r_a  = (D^n x_s - M^n x_m)_a / D^n_a - g_a            relative motion of the points paired at n
    s    = s_e^n + w T r_a,  T = I - n_a n_a^T            trial elastic slip
    t_a  = mu p_a s / max(|s|, gamma),   f += sum_pairs int (sum_a t_a Psi_a) (N_s, -N_m) dA

n_a is the direction of int Psi_a n dA, hence t_a is normal to the resultant of p_a.  r_a vanishes
for a rigid motion of both bodies and for closing along n (Puso & Laursen 2004, objective slip).  The
elastic slip s_e = s min(1, gamma / |s|) is stored by its components along a slave facet edge projected
on the tangent plane and its perpendicular, and so turns with the surface.  gamma is the Abaqus
"allowable elastic slip".  w < 1 only in the increment in which the node lands: the part of the motion
after touching, w = g / (g - g^n).  A node that was off the master at n has no friction until the next
converged state.

Tangent.  Everything above depends on the displacement through the 24 coordinates of each
facet pair: the clipped polygon, its area, both projections and the normal.  The pair
integrals are therefore evaluated on complex coordinates x + i h e_k, whose imaginary part
is h times the exact derivative for h -> 0 (Squire & Trapp 1998, SIAM Rev. 40, 110-112), and
combined by the chain rule in `assemble`.  The tangent is not symmetric.

References: Puso & Laursen (2004), CMAME 193, 601-629; Popp, Gitterle, Gee & Wall (2010),
IJNME 83, 1428-1465; Wohlmuth (2000), SIAM J. Numer. Anal. 38, 989-1012; Cichosz & Bischoff
(2011), CMAME 200, 1317-1332; Popp, Seitz, Gee & Wall (2013), CMAME 264, 67-80.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from dispsolver.constraint3d.augmentation import (
    augment_multipliers, augmentation_violation, mean_face_edge_length, resolve_augmentation_tolerance)
from dispsolver.contact.flat_bvh_tree3d import _inverse_quad4_2d_numba
from dispsolver.contact.nodal_output import NodalContactOutput, facet_node_areas, tangent_frame
from dispsolver.contact.mortar_kernel3d import _TRI7, dual_transformation, facet_overlaps


_INV_SQRT3 = 1.0 / np.sqrt(3.0)

# 2x2 Gauss-Legendre rule on reference quad [-1, 1]^2
_GAUSS2X2 = (
    (-_INV_SQRT3, -_INV_SQRT3, 1.0),
    (+_INV_SQRT3, -_INV_SQRT3, 1.0),
    (+_INV_SQRT3, +_INV_SQRT3, 1.0),
    (-_INV_SQRT3, +_INV_SQRT3, 1.0),
)


# ==============================================================================
# Bilinear Quad4 Shape Functions & Differential Geometry
# ==============================================================================
@njit(fastmath=True)
def _quad4_shape_functions_numba(xi: float, eta: float) -> np.ndarray:
    """Evaluate 4 standard bilinear shape functions on [-1, 1]^2."""
    N = np.empty(4, dtype=np.float64)
    N[0] = 0.25 * (1.0 - xi) * (1.0 - eta)
    N[1] = 0.25 * (1.0 + xi) * (1.0 - eta)
    N[2] = 0.25 * (1.0 + xi) * (1.0 + eta)
    N[3] = 0.25 * (1.0 - xi) * (1.0 + eta)
    return N


def _quad4_shape_functions(xi: float, eta: float) -> Tuple[float, float, float, float]:
    """Pure Python wrapper for Quad4 shape functions."""
    return (
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    )


@njit(fastmath=True)
def _quad4_tangents_and_normal_numba(q: np.ndarray, xi: float, eta: float):
    """Compute tangent vectors, outward normal, and area Jacobian on Quad4.

    Parameters
    ----------
    q : np.ndarray, shape (4, 3)
        Nodal coordinates [q0, q1, q2, q3]
    xi, eta : float
        Convected natural coordinates in [-1, 1]^2

    Returns
    -------
    t_xi : (3,) tangent dx/dxi
    t_eta : (3,) tangent dx/deta
    unit_n : (3,) unit normal vector
    dA : float, differential surface area Jacobian ||t_xi x t_eta||
    """
    dN_dxi = np.array([
        -0.25 * (1.0 - eta),
         0.25 * (1.0 - eta),
         0.25 * (1.0 + eta),
        -0.25 * (1.0 + eta),
    ], dtype=np.float64)

    dN_deta = np.array([
        -0.25 * (1.0 - xi),
        -0.25 * (1.0 + xi),
         0.25 * (1.0 + xi),
         0.25 * (1.0 - xi),
    ], dtype=np.float64)

    t_xi = np.zeros(3, dtype=np.float64)
    t_eta = np.zeros(3, dtype=np.float64)
    for k in range(4):
        for d in range(3):
            t_xi[d] += dN_dxi[k] * q[k, d]
            t_eta[d] += dN_deta[k] * q[k, d]

    n = np.array([
        t_xi[1] * t_eta[2] - t_xi[2] * t_eta[1],
        t_xi[2] * t_eta[0] - t_xi[0] * t_eta[2],
        t_xi[0] * t_eta[1] - t_xi[1] * t_eta[0],
    ], dtype=np.float64)

    norm_n = np.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
    dA = norm_n
    if norm_n > 1e-14:
        unit_n = n / norm_n
    else:
        unit_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    return t_xi, t_eta, unit_n, dA


@njit(fastmath=True)
def _project_point_to_quad4_numba(
    p: np.ndarray,
    q: np.ndarray,
    max_iter: int = 25,
    tol: float = 1e-10,
):
    """Convected coordinate projection: Find (xi, eta) minimizing ||x(xi, eta) - p||.

    Solves the nonlinear orthogonality condition:
        R_alpha = (x(xi, eta) - p) . d(x)/d(xi_alpha) = 0
    via Newton-Raphson with metric curvature augmentation (Gonzalez 1996, Popp 2010).
    """
    xi = 0.0
    eta = 0.0
    for _ in range(max_iter):
        N = _quad4_shape_functions_numba(xi, eta)
        r = np.zeros(3, dtype=np.float64)
        for k in range(4):
            for d in range(3):
                r[d] += N[k] * q[k, d]

        diff = r - p

        dN_dxi = np.array([
            -0.25 * (1.0 - eta),
             0.25 * (1.0 - eta),
             0.25 * (1.0 + eta),
            -0.25 * (1.0 + eta),
        ], dtype=np.float64)

        dN_deta = np.array([
            -0.25 * (1.0 - xi),
            -0.25 * (1.0 + xi),
             0.25 * (1.0 + xi),
             0.25 * (1.0 - xi),
        ], dtype=np.float64)

        t_xi = np.zeros(3, dtype=np.float64)
        t_eta = np.zeros(3, dtype=np.float64)
        for k in range(4):
            for d in range(3):
                t_xi[d] += dN_dxi[k] * q[k, d]
                t_eta[d] += dN_deta[k] * q[k, d]

        R1 = diff[0] * t_xi[0] + diff[1] * t_xi[1] + diff[2] * t_xi[2]
        R2 = diff[0] * t_eta[0] + diff[1] * t_eta[1] + diff[2] * t_eta[2]

        if np.sqrt(R1**2 + R2**2) < tol:
            break

        # Tangent metric tensor: a_{alpha beta} = a_alpha . a_beta
        J11 = t_xi[0] * t_xi[0] + t_xi[1] * t_xi[1] + t_xi[2] * t_xi[2]
        J12 = t_xi[0] * t_eta[0] + t_xi[1] * t_eta[1] + t_xi[2] * t_eta[2]
        J22 = t_eta[0] * t_eta[0] + t_eta[1] * t_eta[1] + t_eta[2] * t_eta[2]

        # Second derivatives: d2N / dxi deta
        d2N_dxi_deta = np.array([0.25, -0.25, 0.25, -0.25], dtype=np.float64)
        t_xi_eta = np.zeros(3, dtype=np.float64)
        for k in range(4):
            for d in range(3):
                t_xi_eta[d] += d2N_dxi_deta[k] * q[k, d]

        # Gonzalez curvature augmentation: J12_full = J12 + diff . t_xi_eta
        J12_full = J12 + (diff[0] * t_xi_eta[0] + diff[1] * t_xi_eta[1] + diff[2] * t_xi_eta[2])

        det = J11 * J22 - J12_full * J12_full
        if np.abs(det) < 1e-15:
            break

        d_xi = (-R1 * J22 + R2 * J12_full) / det
        d_eta = (-R2 * J11 + R1 * J12_full) / det

        xi += d_xi
        eta += d_eta

        if np.abs(d_xi) < tol and np.abs(d_eta) < tol:
            break

    # Final evaluation of projected coordinates and Euclidean distance
    N = _quad4_shape_functions_numba(xi, eta)
    proj_pt = np.zeros(3, dtype=np.float64)
    for k in range(4):
        for d in range(3):
            proj_pt[d] += N[k] * q[k, d]

    dist = np.sqrt(np.sum((p - proj_pt)**2))
    return xi, eta, dist, proj_pt


# ==============================================================================
# Pair integrals and their derivatives
# ==============================================================================
_STEP = 1e-30  # complex step: the truncation error is O(_STEP^2), there is no cancellation


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]  # no conjugation: must stay analytic


@njit(cache=True)
def _cross(a, b):
    out = np.empty(3, np.complex128)
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]
    return out


@njit(cache=True)
def _facet_point(q, xi, eta):
    """Shape functions, position and the derivatives x_xi, x_eta, x_xieta on a bilinear facet."""
    N = np.empty(4, np.complex128)
    x, t1 = np.zeros(q.shape[1], np.complex128), np.zeros(q.shape[1], np.complex128)
    t2, t12 = np.zeros(q.shape[1], np.complex128), np.zeros(q.shape[1], np.complex128)
    for a in range(4):
        sx = 1.0 if a in (1, 2) else -1.0
        sy = 1.0 if a in (2, 3) else -1.0
        N[a] = 0.25 * (1.0 + sx * xi) * (1.0 + sy * eta)
        for d in range(q.shape[1]):
            x[d] += N[a] * q[a, d]
            t1[d] += 0.25 * sx * (1.0 + sy * eta) * q[a, d]
            t2[d] += 0.25 * sy * (1.0 + sx * xi) * q[a, d]
            t12[d] += 0.25 * sx * sy * q[a, d]
    return N, x, t1, t2, t12


@njit(cache=True)
def _clip(subject, clip, out):
    """Sutherland-Hodgman on complex coordinates (decisions on the real part), counter-
    clockwise `clip`.  Same tolerance as `sutherland_hodgman_clip_quad4_numba`."""
    buffer = np.empty((16, 2), np.complex128)
    count = 4
    out[:4] = subject
    for k in range(4):
        buffer[:count] = out[:count]
        edge = clip[(k + 1) % 4] - clip[k]
        n, count = count, 0
        for j in range(n):
            a, b = buffer[(j - 1) % n], buffer[j]
            da = edge[0] * (a[1] - clip[k, 1]) - edge[1] * (a[0] - clip[k, 0])
            db = edge[0] * (b[1] - clip[k, 1]) - edge[1] * (b[0] - clip[k, 0])
            inside_a, inside_b = da.real >= -1e-12, db.real >= -1e-12
            if inside_a != inside_b:
                s = da / (da - db)
                if s.real < 0.0 or s.real > 1.0:  # within the tolerance band
                    s = s * 0.0 + min(1.0, max(0.0, s.real))
                out[count, 0], out[count, 1] = a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])
                count += 1
            if inside_b:
                out[count] = b
                count += 1
        if count < 3:
            return 0
    return count


@njit(cache=True)
def _integrate_pair(xs, xm, sign, rule, guess, fresh, mass, G, B, M, V, W):
    """Integrals over the overlap of one facet pair, at complex nodal positions (4, 3):

        mass_ab = int N_a N_b    G_a = int N_a (x_m - x_s) . n    M_ab = int N_a N_b^m
        B_a,jd  = int N_a (N_j, -N_j^m) n_d    V_a = int N_a n    W_a = int N_a (x_s - x_m)

    `guess` caches the natural coordinates of the quadrature points (real part), filled when `fresh`.
    """
    mass[:], G[:], B[:], M[:], V[:], W[:] = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    av = 0.5 * _cross(xs[2] - xs[0], xs[3] - xs[1])
    area = np.sqrt(_dot(av, av))
    n = av / area
    h = np.sqrt(area)  # facet-sized units: the clipping tolerance is relative
    origin = 0.25 * (xs[0] + xs[1] + xs[2] + xs[3])
    t1 = xs[1] - xs[0]
    t1 = t1 - _dot(t1, n) * n
    t1 = t1 / np.sqrt(_dot(t1, t1))
    t2 = _cross(n, t1)
    ps, pm = np.empty((4, 2), np.complex128), np.empty((4, 2), np.complex128)
    for a in range(4):
        ds, dm = (xs[a] - origin) / h, (xm[a] - origin) / h
        ps[a, 0], ps[a, 1] = _dot(ds, t1), _dot(ds, t2)
        pm[a, 0], pm[a, 1] = _dot(dm, t1), _dot(dm, t2)
    polygon = np.empty((16, 2), np.complex128)
    nv = _clip(pm, ps, polygon)
    if nv < 3:
        return
    g = np.zeros(2, np.complex128)
    for i in range(nv):
        g += polygon[i] / nv
    q = 0
    for i in range(nv):
        a, b = polygon[i], polygon[(i + 1) % nv]
        tri = 0.5 * ((a[0] - g[0]) * (b[1] - g[1]) - (b[0] - g[0]) * (a[1] - g[1]))
        if tri.real < 0.0:
            tri = -tri
        for r in range(len(rule)):
            p = rule[r, 0] * g + rule[r, 1] * a + rule[r, 2] * b
            if fresh:
                guess[q, 0], guess[q, 1] = _inverse_quad4_2d_numba(p[0].real, p[1].real, ps.real.copy(), 25, 1e-14)
            # Two Newton steps from the converged real root: exact to O(_STEP^2).
            xi, eta = guess[q, 0] + 0.0j, guess[q, 1] + 0.0j
            for _ in range(2):
                _, y, d1, d2, _ = _facet_point(ps, xi, eta)
                r1, r2 = y[0] - p[0], y[1] - p[1]
                det = d1[0] * d2[1] - d1[1] * d2[0]
                xi, eta = xi - (r1 * d2[1] - r2 * d2[0]) / det, eta - (d1[0] * r2 - d1[1] * r1) / det
            Ns, x, d1, d2, _ = _facet_point(xs, xi, eta)
            ns = _cross(d1, d2)
            w = rule[r, 3] * tri * area * np.sqrt(_dot(ns, ns)) / _dot(ns, n)  # plane -> warped facet

            if fresh:
                guess[q, 2], guess[q, 3], _, _ = _project_point_to_quad4_numba(x.real.copy(), xm.real.copy())
            xi, eta = guess[q, 2] + 0.0j, guess[q, 3] + 0.0j
            for _ in range(2):
                _, y, d1, d2, d12 = _facet_point(xm, xi, eta)
                r1, r2 = _dot(y - x, d1), _dot(y - x, d2)
                j11, j22, j12 = _dot(d1, d1), _dot(d2, d2), _dot(d1, d2) + _dot(y - x, d12)
                det = j11 * j22 - j12 * j12
                xi, eta = xi - (r1 * j22 - r2 * j12) / det, eta - (r2 * j11 - r1 * j12) / det
            Nm, y, d1, d2, _ = _facet_point(xm, xi, eta)
            nm = _cross(d1, d2)
            nm = sign * nm / np.sqrt(_dot(nm, nm))
            penetration = _dot(y - x, nm)
            q += 1
            for c in range(4):
                wc = w * Ns[c]
                G[c] += wc * penetration
                for d in range(3):
                    V[c, d] += wc * nm[d]
                    W[c, d] += wc * (x[d] - y[d])
                for k in range(4):
                    mass[c, k] += wc * Ns[k]
                    M[c, k] += wc * Nm[k]
                    for d in range(3):
                        B[c, 3 * k + d] += wc * Ns[k] * nm[d]
                        B[c, 12 + 3 * k + d] -= wc * Nm[k] * nm[d]


@njit(cache=True, parallel=True)
def _pair_values(x, faces, sign, rule):
    """Values of the pair integrals; `faces` is (P, 8), slave nodes then master nodes."""
    P = len(faces)
    mass, G = np.zeros((P, 4, 4)), np.zeros((P, 4))
    B, M, guess = np.zeros((P, 4, 24)), np.zeros((P, 4, 4)), np.zeros((P, 16 * len(rule), 4))
    V, W = np.zeros((P, 4, 3)), np.zeros((P, 4, 3))
    for p in prange(P):
        m, g = np.empty((4, 4), np.complex128), np.empty(4, np.complex128)
        b, c = np.empty((4, 24), np.complex128), np.empty((4, 4), np.complex128)
        z = np.empty((8, 3), np.complex128)
        v, w = np.empty((4, 3), np.complex128), np.empty((4, 3), np.complex128)
        for a in range(8):
            for d in range(3):
                z[a, d] = x[faces[p, a], d]
        _integrate_pair(z[:4], z[4:], sign[p], rule, guess[p], True, m, g, b, c, v, w)
        mass[p], G[p], B[p], M[p], V[p], W[p] = m.real, g.real, b.real, c.real, v.real, w.real
    return mass, G, B, M, V, W, guess


@njit(cache=True, parallel=True)
def _pair_derivatives(x, faces, sign, rule, guess, e, et):
    """Derivatives with respect to the 24 coordinates of each pair (last axis) of mass, G, V, W
    and of the force sum_c e_c B_c + et_c (mass_c, -M_c) at fixed coefficients `e` (P, 4), `et` (P, 4, 3)."""
    P = len(faces)
    dmass, dG, dforce = np.zeros((P, 16, 24)), np.zeros((P, 4, 24)), np.zeros((P, 24, 24))
    dV, dW = np.zeros((P, 12, 24)), np.zeros((P, 12, 24))
    for p in prange(P):
        m, g = np.empty((4, 4), np.complex128), np.empty(4, np.complex128)
        b, c = np.empty((4, 24), np.complex128), np.empty((4, 4), np.complex128)
        z = np.empty((8, 3), np.complex128)
        v, w = np.empty((4, 3), np.complex128), np.empty((4, 3), np.complex128)
        for k in range(24):
            for a in range(8):
                for d in range(3):
                    z[a, d] = x[faces[p, a], d]
            z[k // 3, k % 3] += 1j * _STEP
            _integrate_pair(z[:4], z[4:], sign[p], rule, guess[p], False, m, g, b, c, v, w)
            for a in range(4):
                dG[p, a, k] = g[a].imag / _STEP
                for j in range(4):
                    dmass[p, 4 * a + j, k] = m[a, j].imag / _STEP
                    for d in range(3):
                        dforce[p, 3 * j + d, k] += et[p, a, d] * m[a, j].imag / _STEP
                        dforce[p, 12 + 3 * j + d, k] -= et[p, a, d] * c[a, j].imag / _STEP
                for d in range(3):
                    dV[p, 3 * a + d, k] = v[a, d].imag / _STEP
                    dW[p, 3 * a + d, k] = w[a, d].imag / _STEP
                for j in range(24):
                    dforce[p, j, k] += e[p, a] * b[a, j].imag / _STEP
    return dmass, dG, dV, dW, dforce


def _blocks(values: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape: Tuple[int, int]) -> sp.csr_matrix:
    """Sparse matrix from dense blocks (P, r, c) at row ids (P, r) and column ids (P, c)."""
    r, c = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
    return sp.csr_matrix((values.ravel(), (r.ravel(), c.ravel())), shape=shape)


# ==============================================================================
# 3D Finite Sliding Mortar Contact Class
# ==============================================================================
class FiniteSlidingDualMortar3D:
    """Finite-sliding mortar contact (module docstring), penalty or augmented
    Lagrange.  Facets couple when their outward normals satisfy n_s . n_m < threshold, they
    are closer than `position_tolerance` and share no node (self-contact).  Friction (module
    docstring) needs `commit_friction_state` at every converged state."""

    def __init__(
        self,
        slave_faces: List[Tuple[int, int, int, int]],
        master_faces: List[Tuple[int, int, int, int]],
        nid_to_idx: Dict[int, int],
        coords: np.ndarray,
        penalty_stiffness: float = 1.0e8,
        position_tolerance: float = 2.0,
        augmented_lagrange: bool = False,
        opposing_normal_threshold: float = -0.3,
        mortar_type: str = "DUAL",
        name: str = "FINITE_SLIDING_DUAL_MORTAR_3D",
        master_interior: Optional[Dict[tuple, np.ndarray]] = None,
        augmentation_tolerance: Optional[float] = None,
        friction_coefficient: float = 0.0,
        elastic_slip: Optional[float] = None,
        slip_tolerance: float = 0.005,
    ):
        """`elastic_slip` is the allowable elastic slip (a length); by default `slip_tolerance` times the mean
        edge length of the slave facets (Abaqus *FRICTION, ELASTIC SLIP and SLIP TOLERANCE)."""
        self.master_interior = dict(master_interior or {})
        self.slave_faces = list(slave_faces)
        self.master_faces = list(master_faces)
        if any(len(set(f)) != 4 for f in self.slave_faces + self.master_faces):
            raise NotImplementedError(f"{name}: mortar contact supports four-node facets only (hexahedral elements)")
        self.nid_to_idx = nid_to_idx
        self.coords = np.asarray(coords, dtype=np.float64)
        self.k_contact = float(penalty_stiffness)
        self.position_tolerance = float(position_tolerance)
        self.augmented_lagrange = bool(augmented_lagrange)
        if self.augmented_lagrange and augmentation_tolerance is None:
            augmentation_tolerance = resolve_augmentation_tolerance(
                mean_face_edge_length(self.master_faces, self.coords, nid_to_idx),
                surface_to_surface=True, finite_sliding=True)
        self.augmentation_tolerance = augmentation_tolerance
        self.opposing_normal_threshold = float(opposing_normal_threshold)
        self.mortar_type = str(mortar_type).upper()
        self.name = name

        self._slave_idx = np.array([[nid_to_idx[n] for n in f] for f in self.slave_faces], dtype=np.int64)
        self._master_idx = np.array([[nid_to_idx[n] for n in f] for f in self.master_faces], dtype=np.int64)
        self._slave_nids = sorted(set(nid for face in self.slave_faces for nid in face))
        # One row per slave node, one column per (facet, local node)
        row = {nid: i for i, nid in enumerate(self._slave_nids)}
        rows = [row[nid] for face in self.slave_faces for nid in face]
        self._scatter = sp.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))),
                                      shape=(len(self._slave_nids), len(rows)))
        p = self.coords[self._slave_idx]
        facet_area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
        self._uncovered = 1e-12 * float(facet_area.mean())  # D_a below this: round-off, the node is off the master

        self._lam: Dict[int, float] = {nid: 0.0 for nid in self._slave_nids}
        self.segments: List[Dict[str, Any]] = []
        self.allowed_penetration: Dict[int, float] = {}
        self.frozen_active_nodes: Optional[Set[int]] = None
        self._topology_u: Optional[np.ndarray] = None
        self.mu = float(friction_coefficient)
        self.elastic_slip = float(elastic_slip if elastic_slip is not None else
                                  slip_tolerance * mean_face_edge_length(self.slave_faces, self.coords, nid_to_idx))
        if self.mu < 0.0 or not self.elastic_slip > 0.0:
            raise ValueError(f"{name}: friction needs a coefficient >= 0 and a positive elastic slip, "
                             f"got {self.mu} and {self.elastic_slip}")
        # An edge of the first facet of every slave node: the direction in which its elastic slip is stored
        edge = {nid: (nid_to_idx[nid], nid_to_idx[f[(f.index(nid) + 1) % 4]]) for f in self.slave_faces for nid in f}
        self._edge = np.array([edge[nid] for nid in self._slave_nids])
        self._friction: Dict[str, Any] = {}
        self._output_frame = self._reference_output_frame()
        self.update_contact_topology(np.zeros(self.coords.size))
        self.commit_friction_state(np.zeros(self.coords.size))

    def _update_basis(self, pair_mass: np.ndarray) -> None:
        """Multiplier basis (A, D) of every slave facet on its covered part.  It uses the quadrature
        of the gap integral, so that a uniform gap is reproduced exactly on distorted facets too."""
        mass = np.zeros((len(self.slave_faces), 4, 4))
        np.add.at(mass, self._pairs[:, 0], pair_mass)
        A, self._D_f = dual_transformation(mass)
        self._A_f = np.tile(np.eye(4), (len(mass), 1, 1)) if self.mortar_type == "STANDARD" else A
        self.D_global = dict(zip(self._slave_nids, (self._scatter @ self._D_f.ravel()).tolist()))

    def update_contact_topology(self, u: np.ndarray, force: bool = False) -> None:
        """Facet pairs, their integrals and the multiplier basis at the displacement `u`.

        Never reuses pairs clipped at another displacement: the solver's active-set logic
        would then judge the contact state on stale geometry (deck #06 stalled on that).
        """
        if not force and self._topology_u is not None and np.array_equal(u, self._topology_u):
            return
        x = self.coords + u.reshape(-1, 3)[: len(self.coords)]
        pairs = facet_overlaps(self._slave_idx, self._master_idx, x, search_distance=self.position_tolerance,
                               max_normal_cosine=self.opposing_normal_threshold).pairs
        shared = [bool(set(self.slave_faces[s]).intersection(self.master_faces[m])) for s, m in pairs]
        pairs = pairs[~np.array(shared, dtype=bool)]
        self._x, self._pairs = x, pairs
        self._pair_nodes = np.hstack([self._slave_idx[pairs[:, 0]], self._master_idx[pairs[:, 1]]])
        self._sign = np.array([self._master_orientation(x, s, m) for s, m in pairs], dtype=np.float64)
        self._mass, self._G, self._B, self._M, self._V, self._W, self._guess = _pair_values(
            x, self._pair_nodes, self._sign, _TRI7)
        self.segments = [{"slave_face_idx": int(s), "master_face": self.master_faces[m]} for s, m in pairs]
        self._update_basis(self._mass)
        self._topology_u = np.array(u, dtype=np.float64)

    def _master_orientation(self, x: np.ndarray, s: int, m: int) -> float:
        """+1 when the normal given by the master facet's node order points towards the slave.

        Positions of the reference configuration are only compared with the reference normal:
        against the current one the sign would depend on the rotation of the bodies.
        """
        X_m = self.coords[self._master_idx[m]]
        _, _, n_ref, _ = _quad4_tangents_and_normal_numba(X_m, 0.0, 0.0)
        center = X_m.mean(axis=0)
        interior = self.master_interior.get(tuple(self.master_faces[m]))
        if interior is not None:
            return 1.0 if np.dot(n_ref, center - interior) >= 0.0 else -1.0
        offset = self.coords[self._slave_idx[s]].mean(axis=0) - center
        height = float(np.dot(offset, n_ref))
        if abs(height) > 1e-6 * np.linalg.norm(offset):
            return 1.0 if height > 0.0 else -1.0
        # Flush interface or self-contact of a flat surface: the facets must face each other now.
        _, _, n_s, _ = _quad4_tangents_and_normal_numba(x[self._slave_idx[s]], 0.0, 0.0)
        _, _, n_m, _ = _quad4_tangents_and_normal_numba(x[self._master_idx[m]], 0.0, 0.0)
        return 1.0 if np.dot(n_s, n_m) <= 0.0 else -1.0

    def compute_algebraic_condensation_matrices(
        self,
    ) -> Tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        """D (N_s, N_s diagonal), M (N_s, N_m) and C = D^-1 M of the matching constraint
        D u_s = M u_m, rows and columns in ascending node id."""
        master_nids = sorted(set(nid for face in self.master_faces for nid in face))
        column = {nid: i for i, nid in enumerate(master_nids)}
        cols = np.array([[column[n] for n in f] for f in self.master_faces], dtype=np.int64)
        slave, master = self._pairs[:, 0], self._pairs[:, 1]
        local = _blocks(np.einsum("pac,pcb->pab", self._A_f[slave], self._M),
                        4 * slave[:, None] + np.arange(4), cols[master], (4 * len(self.slave_faces), len(master_nids)))
        d = np.array([self.D_global[nid] for nid in self._slave_nids])
        M = self._scatter @ local
        return (sp.diags(d, format="csr"), M,
                sp.diags(np.where(d > self._uncovered, 1.0 / np.maximum(d, 1e-300), 0.0), format="csr") @ M)

    def _facet_sum(self, pair_values: np.ndarray) -> np.ndarray:
        """Pair integrals (P, 4, ...) summed per (slave facet, local node)."""
        total = np.zeros((len(self.slave_faces),) + pair_values.shape[1:])
        np.add.at(total, self._pairs[:, 0], pair_values)
        return total

    def _nodal(self, facet_values: np.ndarray) -> np.ndarray:
        """int Psi_a (.) dA per slave node from int N_c (.) dA per (slave facet, local node)."""
        weighted = np.einsum("fac,fc...->fa...", self._A_f, facet_values)
        return self._scatter @ weighted.reshape(4 * len(self.slave_faces), -1)

    def penetration(self, u: np.ndarray) -> Dict[int, float]:
        """Weighted penetration num_a / D_a per slave node."""
        self.update_contact_topology(u)
        num = self._nodal(self._facet_sum(self._G)).ravel()
        return {nid: (float(g) / self.D_global[nid] if self.D_global[nid] > self._uncovered else 0.0)
                for nid, g in zip(self._slave_nids, num)}

    def _compute_g_tilde(self, u: np.ndarray) -> Dict[int, float]:
        """Penetration beyond the allowed one."""
        return {nid: g - self.allowed_penetration.get(nid, 0.0) for nid, g in self.penetration(u).items()}

    shrink_uses_largest_penetration = True

    def set_allowed_penetration(self, values: Dict[int, float]) -> None:
        """Penetration tolerated per slave node (*CONTACT INTERFERENCE); absent nodes: 0."""
        self.allowed_penetration = dict(values)

    def reproject_deformed(self, u: np.ndarray) -> None:
        """Recompute pairs and integrals on the deformed mesh."""
        self.update_contact_topology(u, force=True)

    def get_active_set(self, u: np.ndarray) -> frozenset:
        """Return frozenset of slave node IDs that participate in active penetrating contact."""
        g_tilde = self._compute_g_tilde(u)
        active_nodes: Set[int] = set()
        for nid, g in g_tilde.items():
            if self._lam.get(nid, 0.0) + self.k_contact * g > 0.0:
                active_nodes.add(nid)
        if self.frozen_active_nodes is not None:
            active_nodes.update(self.frozen_active_nodes)
        return frozenset(active_nodes)

    # -- friction ---------------------------------------------------------------------------------
    def _pressures(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(g, p): penetration beyond the allowed one and nodal pressure, in the order of the slave nodes."""
        g_tilde = self._compute_g_tilde(u)
        g = np.array([g_tilde[nid] for nid in self._slave_nids])
        p = np.array([self._lam.get(nid, 0.0) for nid in self._slave_nids]) + self.k_contact * g
        frozen = np.isin(self._slave_nids, list(self.frozen_active_nodes or ()))
        return g, np.where(frozen, p, np.maximum(p, 0.0))

    def _slip_operator(self) -> sp.csr_matrix:
        """(D x_s - M x_m) / D per slave node, as a matrix on the nodal positions."""
        slave = self._pairs[:, 0]
        values = np.einsum("pac,pcj->paj", self._A_f[slave], np.concatenate([self._mass, -self._M], axis=2))
        C = self._scatter @ _blocks(values, 4 * slave[:, None] + np.arange(4), self._pair_nodes,
                                    (4 * len(self.slave_faces), len(self.coords)))
        D = self._nodal_area()
        return sp.diags(np.where(D > self._uncovered, 1.0 / np.maximum(D, 1e-300), 0.0)) @ C

    def _nodal_area(self) -> np.ndarray:
        return np.array([self.D_global[nid] for nid in self._slave_nids])

    def _slip_kinematics(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(q, r, edge) per slave node at the current displacement (module docstring)."""
        D = self._nodal_area()
        gap = self._nodal(self._facet_sum(self._W)) / np.where(D > self._uncovered, D, np.inf)[:, None]
        edge = self._x[self._edge[:, 1]] - self._x[self._edge[:, 0]]
        return self._nodal(self._facet_sum(self._V)), self._friction["operator"] @ self._x - gap, edge

    def _trial_slip(self, q, r, edge, g):
        """(s, e1, e2) per slave node, also for complex arguments."""
        state = self._friction
        dot = lambda a, b: np.sum(a * b, axis=1, keepdims=True)
        unit = lambda v: v / np.sqrt(np.where(dot(v, v).real > 0.0, dot(v, v), 1.0))
        n = unit(q)
        e1 = unit(edge - dot(edge, n) * n)
        e2 = np.cross(n, e1)
        landing = (state["g"] < 0.0) & (np.real(g) > 0.0)
        w = np.where(landing, g / np.where(landing, g - state["g"], 1.0), 1.0) * state["covered"]
        slip = state["slip"]
        return slip[:, :1] * e1 + slip[:, 1:] * e2 + w[:, None] * (r - dot(r, n) * n), e1, e2

    def _traction(self, q, r, edge, g, p):
        """Friction traction t_a per slave node, also for complex arguments."""
        s = self._trial_slip(q, r, edge, g)[0]
        square = np.sum(s * s, axis=1)
        sliding = np.real(square) > self.elastic_slip ** 2
        length = np.where(sliding, np.sqrt(np.where(sliding, square, 1.0)), self.elastic_slip)
        return (self.mu * np.where(np.real(p) > 0.0, p, 0.0) / length)[:, None] * s

    def _reference_output_frame(self) -> np.ndarray:
        """(cos, sin) per slave node of the angle from the slave edge to the first output tangent in the
        reference configuration.  The output tangents then rotate with the slave surface."""
        normal = np.zeros((len(self._slave_nids), 3))
        row = {nid: i for i, nid in enumerate(self._slave_nids)}
        rows = np.array([[row[n] for n in f] for f in self.slave_faces])
        np.add.at(normal, rows, -facet_node_areas(self._slave_idx, self.coords))  # the contact normal enters the slave
        out = np.zeros((len(normal), 2))
        for a, (n, (i, j)) in enumerate(zip(normal, self._edge)):
            n = n / np.linalg.norm(n)
            edge = self.coords[j] - self.coords[i]
            e1 = edge - (edge @ n) * n
            e1 /= np.linalg.norm(e1)
            t1 = tangent_frame(n)[0]
            out[a] = t1 @ e1, t1 @ np.cross(n, e1)
        return out

    def _to_output_frame(self, v: np.ndarray) -> np.ndarray:
        """Components (n, 2) on the slave edge frame turned to the output tangents."""
        c, s = self._output_frame.T
        return np.column_stack([c * v[:, 0] + s * v[:, 1], c * v[:, 1] - s * v[:, 0]])

    def nodal_output(self, u: np.ndarray) -> NodalContactOutput:
        """Contact state per slave node (contact.nodal_output)."""
        g, p = self._pressures(u)
        raw = self.penetration(u)
        opening = np.where(self._nodal_area() > self._uncovered, [-raw[n] for n in self._slave_nids], np.nan)
        sliding, shear, slip = np.zeros(len(p), dtype=bool), np.zeros((len(p), 2)), None
        if self.mu > 0.0:
            kinematics = self._slip_kinematics()
            s, e1, e2 = self._trial_slip(*kinematics, g)
            t = self._traction(*kinematics, g, p)
            # a committed sliding node sits exactly on the elastic limit
            sliding = (p > 0.0) & (np.linalg.norm(s, axis=1) >= self.elastic_slip * (1.0 - 1e-9))
            shear = self._to_output_frame(np.column_stack([np.sum(t * e1, axis=1), np.sum(t * e2, axis=1)]))
            slip = self._to_output_frame(self._friction["total_slip"])
        return NodalContactOutput(np.array(self._slave_nids), p, opening, sliding, shear, slip)

    def commit_friction_state(self, u: np.ndarray) -> None:
        """Make `u` the converged state from which the slip of the next increment is measured."""
        if self.mu == 0.0:
            return
        self.update_contact_topology(u)
        g, p = self._pressures(u)
        slip, total = np.zeros((len(g), 2)), np.zeros((len(g), 2))
        if self._friction:
            s, e1, e2 = self._trial_slip(*self._slip_kinematics(), g)
            increment = np.column_stack([np.sum(s * e1, axis=1), np.sum(s * e2, axis=1)]) - self._friction["slip"]
            total = self._friction["total_slip"] + (p > 0.0)[:, None] * increment
            length = np.linalg.norm(s, axis=1)
            s *= ((p > 0.0) * np.minimum(1.0, self.elastic_slip / np.maximum(length, 1e-300)))[:, None]
            slip = np.column_stack([np.sum(s * e1, axis=1), np.sum(s * e2, axis=1)])
        self._friction = {"operator": self._slip_operator(), "covered": self._nodal_area() > self._uncovered,
                          "g": np.where(p > 0.0, 0.0, g), "slip": slip, "total_slip": total}

    def get_friction_state(self, u: np.ndarray) -> frozenset:
        """Slave nodes in contact that slide."""
        if self.mu == 0.0:
            return frozenset()
        g, p = self._pressures(u)
        s = self._trial_slip(*self._slip_kinematics(), g)[0]
        sliding = (p > 0.0) & (np.linalg.norm(s, axis=1) > self.elastic_slip)
        return frozenset(nid for nid, yes in zip(self._slave_nids, sliding) if yes)

    def assemble(
        self,
        u: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
        """Contact force (3 * N_nodes,), tangent d f / d u as (rows, cols, data), and statistics."""
        n_dof = len(u)
        g, p = self._pressures(u)
        closed = p > 0.0
        D = self._nodal_area()

        stats = {
            "max_penetration": float(max(g[closed].max(initial=0.0), 0.0)),
            "n_active": float(closed.sum()),
            "total_normal_force": float(p[closed] @ D[closed]),
            "n_segments": float(len(self.segments)),
            "n_triplets": 0.0,
        }
        if not p.any():
            return (np.zeros(n_dof),
                    (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0)), stats)

        total = self.penetration(u)
        force, K = self._force_and_tangent(p, np.array([total[nid] for nid in self._slave_nids]), g, n_dof)
        stats["n_triplets"] = float(K.nnz)
        return force, (K.row.astype(np.int32), K.col.astype(np.int32), K.data), stats

    def _force_and_tangent(self, p: np.ndarray, penetration: np.ndarray, g: np.ndarray,
                           n_dof: int) -> Tuple[np.ndarray, sp.coo_matrix]:
        """Force and its derivative for the nodal pressures `p` (p != 0: active node).

        e_c = sum_a p_a A_ac are the coefficients of the pressure in the facet shape functions,
        f = -B^T e, and df = -(dB^T e + B^T de).  Friction adds R^T et with et_c = sum_a t_a A_ac
        and R = (mass, -M).
        """
        F = len(self.slave_faces)
        A = self._A_f
        rows4, rows12, rows16 = (np.arange(m * F).reshape(F, m) for m in (4, 12, 16))
        p_facet = (self._scatter.T @ p).reshape(F, 4)
        e = np.einsum("fa,fac->fc", p_facet, A)
        t = self._traction(*self._slip_kinematics(), g, p) if self.mu > 0.0 else np.zeros((len(p), 3))
        t_facet = (self._scatter.T @ t).reshape(F, 4, 3)
        et = np.einsum("fad,fac->fcd", t_facet, A)

        active = np.flatnonzero(np.any(p_facet != 0.0, axis=1)[self._pairs[:, 0]])
        slave = self._pairs[active, 0]
        nodes = self._pair_nodes[active]
        dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(active), 24)
        local = 4 * slave[:, None] + np.arange(4)
        B = _blocks(self._B[active], local, dofs, (4 * F, n_dof))
        force = -(B.T @ e.ravel())

        dmass, dG, dV, dW, dforce = _pair_derivatives(self._x, nodes, self._sign[active], _TRI7,
                                                      self._guess[active], -e[slave], et[slave])
        dG = _blocks(dG, local, dofs, (4 * F, n_dof))
        dmass = _blocks(dmass, rows16[slave], dofs, (16 * F, n_dof))

        # With D_a = sum_d M_ad and A = diag(D) M^-1 (A = I is constant: STANDARD, or a sliver of
        # overlap), the linear maps from dM (16 per facet, entry (b, d)) to dD, to dA I for facet
        # integrals I and to c^T dA for nodal coefficients c.
        moves = np.any(A != np.eye(4), axis=(1, 2))
        eye, one = np.eye(4), np.ones(4)
        Minv = np.where(moves[:, None, None], A, 0.0) / np.where(moves[:, None], self._D_f, 1.0)[:, :, None]

        def facet_map(values: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> sp.csr_matrix:
            return _blocks(values.reshape(rows.shape + (-1,)), rows, columns, (rows.size, columns.size))

        def dA_times(integral: np.ndarray) -> np.ndarray:
            y = np.einsum("fab,fbm->fam", Minv, integral)
            return np.einsum("ab,fam,d->fambd", eye, y, one) - np.einsum("fab,fdm->fambd", A, y)

        def transposed_dA(c: np.ndarray, e: np.ndarray) -> np.ndarray:
            return np.einsum("fbm,fbc,d->fcmbd", c, Minv, one) - np.einsum("fbm,fdc->fcmbd", e, Minv)

        A_sp = facet_map(A, rows4, rows4)
        dD = facet_map(np.broadcast_to(np.einsum("ab,d->abd", eye, one), (F, 4, 4, 4)), rows4, rows16) @ dmass
        D = self._nodal_area()
        slope = np.where((p != 0.0) & (D > self._uncovered), 1.0 / np.maximum(D, 1e-300), 0.0)
        gap_integral = self._facet_sum(self._G)[:, :, None]
        dg = sp.diags(slope) @ self._scatter @ (A_sp @ dG + facet_map(dA_times(gap_integral), rows4, rows16) @ dmass)
        dg = dg - sp.diags(slope * penetration) @ self._scatter @ dD
        de = A_sp.T @ (self._scatter.T @ (self.k_contact * dg))
        de = de + facet_map(transposed_dA(p_facet[:, :, None], e[:, :, None]), rows4, rows16) @ dmass
        K = -(B.T @ de) + _blocks(dforce, dofs, dofs, (n_dof, n_dof))
        if self.mu == 0.0:
            return force, K.tocoo()

        # Friction: t depends on q = int Psi n, r (gap vector and frozen operator), the slave edge and g
        per_axis = lambda m: sp.kron(m, sp.eye(3), format="csr")
        local3 = 3 * local[:, :, None] + np.arange(3)
        scatter, A3 = per_axis(self._scatter), per_axis(A_sp)

        def nodal_derivative(pair_derivative: np.ndarray, integral: np.ndarray) -> sp.csr_matrix:
            d = _blocks(pair_derivative, local3.reshape(len(active), 12), dofs, (12 * F, n_dof))
            return scatter @ (A3 @ d + facet_map(dA_times(integral), rows12, rows16) @ dmass)

        W = self._facet_sum(self._W)
        gap = slope[:, None] * self._nodal(W)
        dgap = per_axis(sp.diags(slope)) @ nodal_derivative(dW, W) - sp.diags(
            (slope[:, None] * gap).ravel()) @ sp.kron(self._scatter, np.ones((3, 1))) @ dD
        n_nodes = len(p)
        positions = sp.eye(3 * len(self.coords), n_dof, format="csr")
        columns = np.arange(n_nodes)
        edge = sp.csr_matrix((np.ones(n_nodes), (columns, self._edge[:, 1])), (n_nodes, len(self.coords))) \
            - sp.csr_matrix((np.ones(n_nodes), (columns, self._edge[:, 0])), (n_nodes, len(self.coords)))
        inputs = (nodal_derivative(dV, self._facet_sum(self._V)),
                  per_axis(self._friction["operator"]) @ positions - dgap, per_axis(edge) @ positions, dg)
        values = [np.asarray(v, dtype=np.complex128) for v in (*self._slip_kinematics(), g)]
        rows3 = np.arange(3 * n_nodes).reshape(n_nodes, 3)
        dt = sp.csr_matrix((3 * n_nodes, n_dof))
        for i, derivative in enumerate(inputs):
            width = values[i].size // n_nodes
            J = np.empty((n_nodes, 3, width))
            for k in range(width):
                moved = [v.copy() for v in values]
                moved[i].reshape(n_nodes, width)[:, k] += 1j * _STEP
                moved_p = p + self.k_contact * (moved[3] - g)
                J[:, :, k] = self._traction(*moved, moved_p).imag / _STEP
            dt = dt + _blocks(J, rows3, np.arange(width * n_nodes).reshape(n_nodes, width),
                              (3 * n_nodes, width * n_nodes)) @ derivative

        R = per_axis(_blocks(np.concatenate([self._mass, -self._M], axis=2)[active], local, nodes,
                             (4 * F, len(self.coords)))) @ positions
        det = A3.T @ (scatter.T @ dt) + facet_map(transposed_dA(t_facet, et), rows12, rows16) @ dmass
        return force + R.T @ et.ravel(), (K + R.T @ det).tocoo()

    def augmentation_residual(self, u: np.ndarray) -> float:
        """Largest multiplier violation as a length (see constraint3d.augmentation)."""
        return max((augmentation_violation(self._lam[nid], g, self.k_contact)
                    for nid, g in self._compute_g_tilde(u).items()), default=0.0)

    def update_augmented_multipliers(self, u: np.ndarray, omega: float = 1.0) -> Dict[str, float]:
        """Called by the solver on accepted iterates only, never from assemble()."""
        if not self.augmented_lagrange:
            return {"max_penetration": 0.0, "max_lambda_change": 0.0}
        return augment_multipliers(self._lam, self._compute_g_tilde(u), self.k_contact, omega)

    def capture_state(self) -> Dict[str, Any]:
        """Multipliers, freeze state and friction history; the rest is a function of the displacement."""
        fan = self.frozen_active_nodes
        return {"_lam": {k: float(v) for k, v in self._lam.items()}, "friction": dict(self._friction),
                "allowed_penetration": dict(self.allowed_penetration),
                "frozen_active_nodes": set(fan) if fan is not None else None}

    def restore_state(self, state: Dict[str, Any]) -> None:
        self._lam = {k: float(v) for k, v in state["_lam"].items()}
        self.allowed_penetration = dict(state.get("allowed_penetration", {}))  # absent in older restart files
        self._friction = dict(state.get("friction", self._friction))
        fan = state["frozen_active_nodes"]
        self.frozen_active_nodes = set(fan) if fan is not None else None
