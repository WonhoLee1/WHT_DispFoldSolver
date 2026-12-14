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

Tangent.  Everything above depends on the displacement through the 24 coordinates of each
facet pair: the clipped polygon, its area, both projections and the normal.  The pair
integrals are therefore evaluated on complex coordinates x + i h e_k, whose imaginary part
is h times the exact derivative for h -> 0 (Squire & Trapp 1998, SIAM Rev. 40, 110-112), and
combined by the chain rule in `assemble`.  The tangent is not symmetric.

References: Puso & Laursen (2004), CMAME 193, 601-629; Popp, Gitterle, Gee & Wall (2010),
IJNME 83, 1428-1465; Wohlmuth (2000), SIAM J. Numer. Anal. 38, 989-1012.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from dispsolver.constraint3d.augmentation import (
    augment_multipliers, augmentation_violation, mean_face_edge_length, resolve_augmentation_tolerance)
from dispsolver.contact.flat_bvh_tree3d import _inverse_quad4_2d_numba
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
def _integrate_pair(xs, xm, sign, rule, guess, fresh, mass, G, B, M):
    """Integrals over the overlap of one facet pair, at complex nodal positions (4, 3):

        mass_ab = int N_a N_b    G_a = int N_a (x_m - x_s) . n    M_ab = int N_a N_b^m
        B_a,jd  = int N_a (N_j, -N_j^m) n_d

    Returns the covered area on the plane of the slave facet center.  `guess` caches the
    natural coordinates of the quadrature points (real part), filled when `fresh`.
    """
    mass[:], G[:], B[:], M[:] = 0.0, 0.0, 0.0, 0.0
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
        return 0.0 * area
    g = np.zeros(2, np.complex128)
    for i in range(nv):
        g += polygon[i] / nv
    covered = 0.0 * area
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
            plane_weight = rule[r, 3] * tri * area
            w = plane_weight * np.sqrt(_dot(ns, ns)) / _dot(ns, n)  # plane -> warped facet
            covered += plane_weight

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
                for k in range(4):
                    mass[c, k] += wc * Ns[k]
                    M[c, k] += wc * Nm[k]
                    for d in range(3):
                        B[c, 3 * k + d] += wc * Ns[k] * nm[d]
                        B[c, 12 + 3 * k + d] -= wc * Nm[k] * nm[d]
    return covered


@njit(cache=True, parallel=True)
def _pair_values(x, faces, sign, rule):
    """Values of the pair integrals; `faces` is (P, 8), slave nodes then master nodes."""
    P = len(faces)
    covered, mass, G = np.zeros(P), np.zeros((P, 4, 4)), np.zeros((P, 4))
    B, M, guess = np.zeros((P, 4, 24)), np.zeros((P, 4, 4)), np.zeros((P, 16 * len(rule), 4))
    for p in prange(P):
        m, g = np.empty((4, 4), np.complex128), np.empty(4, np.complex128)
        b, c = np.empty((4, 24), np.complex128), np.empty((4, 4), np.complex128)
        z = np.empty((8, 3), np.complex128)
        for a in range(8):
            for d in range(3):
                z[a, d] = x[faces[p, a], d]
        covered[p] = _integrate_pair(z[:4], z[4:], sign[p], rule, guess[p], True, m, g, b, c).real
        mass[p], G[p], B[p], M[p] = m.real, g.real, b.real, c.real
    return covered, mass, G, B, M, guess


@njit(cache=True, parallel=True)
def _pair_derivatives(x, faces, sign, rule, guess, e):
    """Derivatives with respect to the 24 coordinates of each pair (last axis) of mass, G
    and of the force sum_c e_c B_c at fixed multiplier coefficients `e` (P, 4)."""
    P = len(faces)
    dmass, dG, dforce = np.zeros((P, 16, 24)), np.zeros((P, 4, 24)), np.zeros((P, 24, 24))
    for p in prange(P):
        m, g = np.empty((4, 4), np.complex128), np.empty(4, np.complex128)
        b, c = np.empty((4, 24), np.complex128), np.empty((4, 4), np.complex128)
        z = np.empty((8, 3), np.complex128)
        for k in range(24):
            for a in range(8):
                for d in range(3):
                    z[a, d] = x[faces[p, a], d]
            z[k // 3, k % 3] += 1j * _STEP
            _integrate_pair(z[:4], z[4:], sign[p], rule, guess[p], False, m, g, b, c)
            for a in range(4):
                dG[p, a, k] = g[a].imag / _STEP
                for j in range(4):
                    dmass[p, 4 * a + j, k] = m[a, j].imag / _STEP
                for j in range(24):
                    dforce[p, j, k] += e[p, a] * b[a, j].imag / _STEP
    return dmass, dG, dforce


def _blocks(values: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape: Tuple[int, int]) -> sp.csr_matrix:
    """Sparse matrix from dense blocks (P, r, c) at row ids (P, r) and column ids (P, c)."""
    r, c = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
    return sp.csr_matrix((values.ravel(), (r.ravel(), c.ravel())), shape=shape)


# ==============================================================================
# 3D Finite Sliding Mortar Contact Class
# ==============================================================================
class FiniteSlidingDualMortar3D:
    """Frictionless finite-sliding mortar contact (module docstring), penalty or augmented
    Lagrange.  Facets couple when their outward normals satisfy n_s . n_m < threshold, they
    are closer than `position_tolerance` and share no node (self-contact)."""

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
    ):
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
        self._build_mortar_basis()

        self._lam: Dict[int, float] = {nid: 0.0 for nid in self._slave_nids}
        self.segments: List[Dict[str, Any]] = []
        self.allowed_penetration: Dict[int, float] = {}
        self.frozen_active_nodes: Optional[Set[int]] = None
        self._topology_u: Optional[np.ndarray] = None

    def _set_basis(self, A: np.ndarray, D: np.ndarray) -> None:
        self._A_f, self._D_f = A, D
        self.D_global = dict(zip(self._slave_nids, (self._scatter @ D.ravel()).tolist()))

    def _build_mortar_basis(self) -> None:
        """Multiplier basis (A, D) of the full facets in the reference configuration."""
        mass = np.zeros((len(self.slave_faces), 4, 4))
        for f_idx, idx in enumerate(self._slave_idx):
            for xi, eta, w_gauss in _GAUSS2X2:
                N = np.array(_quad4_shape_functions(xi, eta))
                _, _, _, dA = _quad4_tangents_and_normal_numba(self.coords[idx], xi, eta)
                mass[f_idx] += np.outer(N, N) * (dA * w_gauss)
        self._full_facet_basis = self._facet_basis(mass)
        self._set_basis(*self._full_facet_basis)

    def _facet_basis(self, mass: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A, D = dual_transformation(mass)
        return (np.tile(np.eye(4), (len(mass), 1, 1)) if self.mortar_type == "STANDARD" else A), D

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
        covered, mass, self._G, self._B, self._M, self._guess = _pair_values(
            x, self._pair_nodes, self._sign, _TRI7)
        self.segments = [{"slave_face_idx": int(s), "master_face": self.master_faces[m]} for s, m in pairs]
        self._use_quadrature_basis(x, mass, covered)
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

    def _use_quadrature_basis(self, x: np.ndarray, mass: np.ndarray, covered: np.ndarray) -> None:
        """Psi and D of fully covered facets come from the quadrature of the gap integral, so
        that a uniform gap is reproduced exactly on distorted facets too.  Partly covered
        facets keep the full-facet basis."""
        facet_mass = np.zeros((len(self.slave_faces), 4, 4))
        covered_area = np.zeros(len(self.slave_faces))
        np.add.at(facet_mass, self._pairs[:, 0], mass)
        np.add.at(covered_area, self._pairs[:, 0], covered)
        p = x[self._slave_idx]
        facet_area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
        self._fully_covered = np.abs(covered_area - facet_area) <= 1e-9 * facet_area
        A, D = self._facet_basis(facet_mass)
        A0, D0 = self._full_facet_basis
        full = self._fully_covered
        self._set_basis(np.where(full[:, None, None], A, A0), np.where(full[:, None], D, D0))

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
                sp.diags(np.where(d > 1e-14, 1.0 / np.maximum(d, 1e-300), 0.0), format="csr") @ M)

    def _facet_gap_integral(self) -> np.ndarray:
        """int N_c penetration dA per (slave facet, local node)."""
        G = np.zeros((len(self.slave_faces), 4))
        np.add.at(G, self._pairs[:, 0], self._G)
        return G

    def penetration(self, u: np.ndarray) -> Dict[int, float]:
        """Weighted penetration num_a / D_a per slave node."""
        self.update_contact_topology(u)
        num = self._scatter @ np.einsum("fac,fc->fa", self._A_f, self._facet_gap_integral()).ravel()
        return {nid: (float(g) / self.D_global[nid] if self.D_global[nid] > 1e-14 else 0.0)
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

    def assemble(
        self,
        u: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
        """Contact force (3 * N_nodes,), tangent d f / d u as (rows, cols, data), and statistics."""
        n_dof = len(u)
        g_tilde = self._compute_g_tilde(u)
        frozen = self.frozen_active_nodes or ()
        p: Dict[int, float] = {}
        for nid, g in g_tilde.items():
            val = self._lam.get(nid, 0.0) + self.k_contact * g
            p[nid] = val if nid in frozen else max(0.0, val)

        max_penetration = 0.0
        n_active = 0
        total_normal_force = 0.0
        for nid, pi in p.items():
            if pi > 0.0:
                n_active += 1
                total_normal_force += pi * self.D_global[nid]
                max_penetration = max(max_penetration, g_tilde[nid])

        stats = {
            "max_penetration": float(max_penetration),
            "n_active": float(n_active),
            "total_normal_force": float(total_normal_force),
            "n_segments": float(len(self.segments)),
            "n_triplets": 0.0,
        }
        if not any(p.values()):
            return (np.zeros(n_dof),
                    (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0)), stats)

        total = self.penetration(u)
        force, K = self._force_and_tangent(np.array([p[nid] for nid in self._slave_nids]),
                                           np.array([total[nid] for nid in self._slave_nids]), n_dof)
        stats["n_triplets"] = float(K.nnz)
        return force, (K.row.astype(np.int32), K.col.astype(np.int32), K.data), stats

    def _force_and_tangent(self, p: np.ndarray, penetration: np.ndarray, n_dof: int) -> Tuple[np.ndarray, sp.coo_matrix]:
        """Force and its derivative for the nodal pressures `p` (p != 0: active node).

        e_c = sum_a p_a A_ac are the coefficients of the pressure in the facet shape
        functions, f = -B^T e, and df = -(dB^T e + B^T de).
        """
        F = len(self.slave_faces)
        A = self._A_f
        p_facet = (self._scatter.T @ p).reshape(F, 4)
        e = np.einsum("fa,fac->fc", p_facet, A)

        active = np.flatnonzero(np.any(p_facet != 0.0, axis=1)[self._pairs[:, 0]])
        slave = self._pairs[active, 0]
        nodes = self._pair_nodes[active]
        dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(active), 24)
        local = 4 * slave[:, None] + np.arange(4)
        B = _blocks(self._B[active], local, dofs, (4 * F, n_dof))
        force = -(B.T @ e.ravel())

        dmass, dG, dforce = _pair_derivatives(self._x, nodes, self._sign[active], _TRI7,
                                              self._guess[active], e[slave])
        dG = _blocks(dG, local, dofs, (4 * F, n_dof))
        dmass = _blocks(dmass, 16 * slave[:, None] + np.arange(16), dofs, (16 * F, n_dof))

        # Linear maps from dM (16 per facet, entry (b, d)) to dD, to dA G and to p^T dA.  Only the
        # basis of fully covered facets moves: D_a = sum_d M_ad, A = diag(D) M^-1.
        full = self._fully_covered.astype(np.float64)
        eye, one = np.eye(4), np.ones(4)
        to_D = np.einsum("f,ab,d->fabd", full, eye, one)
        to_AG, to_pA = np.zeros((F, 4, 4, 4)), np.zeros((F, 4, 4, 4))
        if self.mortar_type != "STANDARD":
            Minv = full[:, None, None] * A / self._D_f[:, :, None]
            g = np.einsum("fab,fb->fa", Minv, self._facet_gap_integral())
            to_AG = np.einsum("ab,fa,d->fabd", eye, g, one) - np.einsum("fab,fd->fabd", A, g)
            to_pA = np.einsum("fb,fbc,d->fcbd", p_facet, Minv, one) - np.einsum("fb,fdc->fcbd", e, Minv)
        rows4 = np.arange(4 * F).reshape(F, 4)
        rows16 = np.arange(16 * F).reshape(F, 16)

        def facet_map(values: np.ndarray, columns: np.ndarray) -> sp.csr_matrix:
            return _blocks(values.reshape(F, 4, -1), rows4, columns, (4 * F, columns.size))

        A_sp = facet_map(A, rows4)
        D = self._scatter @ self._D_f.ravel()
        slope = np.where((p != 0.0) & (D > 1e-14), self.k_contact / np.maximum(D, 1e-300), 0.0)
        dp = sp.diags(slope) @ self._scatter @ (A_sp @ dG + facet_map(to_AG, rows16) @ dmass)
        dp = dp - sp.diags(slope * penetration) @ self._scatter @ (facet_map(to_D, rows16) @ dmass)
        de = A_sp.T @ (self._scatter.T @ dp) + facet_map(to_pA, rows16) @ dmass
        return force, (-(B.T @ de) - _blocks(dforce, dofs, dofs, (n_dof, n_dof))).tocoo()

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
        """Multipliers and freeze state; everything else is a function of the displacement."""
        fan = self.frozen_active_nodes
        return {"_lam": {k: float(v) for k, v in self._lam.items()},
                "allowed_penetration": dict(self.allowed_penetration),
                "frozen_active_nodes": set(fan) if fan is not None else None}

    def restore_state(self, state: Dict[str, Any]) -> None:
        self._lam = {k: float(v) for k, v in state["_lam"].items()}
        self.allowed_penetration = dict(state.get("allowed_penetration", {}))  # absent in older restart files
        fan = state["frozen_active_nodes"]
        self.frozen_active_nodes = set(fan) if fan is not None else None
