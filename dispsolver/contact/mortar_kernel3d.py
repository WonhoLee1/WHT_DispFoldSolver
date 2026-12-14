"""Surface-to-surface mortar geometry kernel: facets + positions -> D, M, weighted gap.

The one place where 3D mortar contact/tie geometry is computed.  For every slave
facet and every master facet facing it within ``search_distance``:

1. project both onto the plane through the slave facet's center, normal to it;
2. clip the master polygon against the slave polygon (Sutherland-Hodgman);
3. fan-triangulate the overlap and integrate with a 7-point (degree 5) rule,
   evaluating both facets' shape functions at the same physical point.

    D_ab = int Phi_a N_b dA     M_ab = int Phi_a N_b^master dA
    gap_a = -n_a . (D_ab x_b - M_ab x_b^master)       (length x area, > 0 open)

Because D and M share their quadrature points, constants and linear fields are
transferred exactly whatever the facet shapes, so action equals reaction.

References: Puso & Laursen (2004), CMAME 193, 601-629 (segment-based mortar);
Popp, Gitterle, Gee & Wall (2010), IJNME 83, 1428-1465 (dual basis, weighted gap);
Cichosz & Bischoff (2011), CMAME 200, 1317-1332 (dual basis on the covered part).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from dispsolver.contact.flat_bvh_tree3d import (
    FlatBVHTree3D, _inverse_quad4_2d_numba, _quad4_shape_funcs_2d_numba,
    sutherland_hodgman_clip_quad4_numba)

# 7-point, degree-5 triangle rule (Radon/Dunavant): barycentric coordinates, weight.  The
# dual basis needs int N_a N_b (degree 4 on a rectangle) exactly; a 3-point rule is not enough.
_A1, _B1 = (6.0 + np.sqrt(15.0)) / 21.0, (9.0 - 2.0 * np.sqrt(15.0)) / 21.0
_A2, _B2 = (6.0 - np.sqrt(15.0)) / 21.0, (9.0 + 2.0 * np.sqrt(15.0)) / 21.0
_W1, _W2 = (155.0 + np.sqrt(15.0)) / 1200.0, (155.0 - np.sqrt(15.0)) / 1200.0
_TRI7 = np.array([
    [1 / 3, 1 / 3, 1 / 3, 9.0 / 40.0],
    [_B1, _A1, _A1, _W1], [_A1, _B1, _A1, _W1], [_A1, _A1, _B1, _W1],
    [_B2, _A2, _A2, _W2], [_A2, _B2, _A2, _W2], [_A2, _A2, _B2, _W2],
])


# Above this condition number the facet mass matrix cannot be inverted meaningfully (the
# covered part is a sliver); the dual basis is then replaced by the lumped standard one.
_MAX_FACET_CONDITION = 1.0e10


@dataclass(frozen=True)
class FacetOverlaps:
    """Overlap polygon and quadrature of every coupled (slave facet, master facet) pair.

    Natural coordinates are those of the slave facet; a triangle (a, b, c) uses the
    coordinates of the collapsed quadrilateral (a, b, c, c).
    """
    pairs: np.ndarray       # (P, 2) facet indices
    n_vertices: np.ndarray  # (P,)
    vertices: np.ndarray    # (P, 16, 2) polygon corners in slave natural coordinates
    q_pair: np.ndarray      # (Q,) row of `pairs`; grouped by pair, ascending
    q_weight: np.ndarray    # (Q,) area on the plane of the slave facet center
    q_natural: np.ndarray   # (Q, 2)
    q_slave: np.ndarray     # (Q, 4) slave shape functions
    q_master: np.ndarray    # (Q, 4) master shape functions at the same point of the plane


@dataclass(frozen=True)
class MortarCoupling:
    """Mortar operators; rows follow `slave_nodes`, columns of M follow `master_nodes`."""
    slave_nodes: np.ndarray   # (S,) indices into x
    master_nodes: np.ndarray  # (Q,) indices into x
    D: csr_matrix             # (S, S), diagonal for the dual basis
    M: csr_matrix             # (S, Q)
    normals: np.ndarray       # (S, 3) area-averaged outward slave normals
    gap: np.ndarray           # (S,) weighted gap
    area: float               # covered slave area

    @property
    def weight(self) -> np.ndarray:
        """Tributary covered area of each slave node (row sum of D); gap / weight is a length."""
        return np.asarray(self.D.sum(axis=1)).ravel()


def _face_array(faces: Sequence[Sequence[int]]) -> np.ndarray:
    """(F, 4) connectivity; triangles (3 nodes, or a quad repeating its last node) end in -1."""
    out = np.full((len(faces), 4), -1, dtype=np.int64)
    for i, face in enumerate(faces):
        nodes = [int(n) for n in face]
        if len(nodes) == 4 and nodes[2] == nodes[3]:
            nodes = nodes[:3]
        if len(nodes) not in (3, 4) or len(set(nodes)) != len(nodes):
            raise ValueError(f"contact facet {tuple(face)} is neither a triangle nor a quadrilateral")
        out[i, :len(nodes)] = nodes
    return out


def _area_vectors(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Facet area vectors; for a quad also the direction of its center normal."""
    tri = faces[:, 3] < 0
    p = x[faces]
    quad = 0.5 * np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    return np.where(tri[:, None], 0.5 * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), quad)


@njit(cache=True)
def _natural(px, py, poly, n):
    """Natural coordinates of a point of the plane in a planar triangle/quad."""
    if n == 4:
        return _inverse_quad4_2d_numba(px, py, poly, 25, 1e-14)
    ax, ay = poly[1, 0] - poly[0, 0], poly[1, 1] - poly[0, 1]
    bx, by = poly[2, 0] - poly[0, 0], poly[2, 1] - poly[0, 1]
    det = ax * by - ay * bx
    N1 = ((px - poly[0, 0]) * by - (py - poly[0, 1]) * bx) / det
    N2 = (ax * (py - poly[0, 1]) - ay * (px - poly[0, 0])) / det
    edge = 1.0 - N2
    return (2.0 * N1 - edge) / edge if edge > 1e-14 else 0.0, 2.0 * N2 - 1.0


@njit(cache=True)
def _shape(xi, eta, n):
    N = _quad4_shape_funcs_2d_numba(xi, eta)
    if n == 3:
        N[2] += N[3]
        N[3] = 0.0
    return N


@njit(cache=True)
def _overlap_pairs(x, slave_faces, master_faces, area_vectors, pairs, search_distance, rule):
    """Overlap polygon (slave natural coordinates) and quadrature points of every pair."""
    n_pairs, n_rule = len(pairs), len(rule)
    n_vertices = np.zeros(n_pairs, np.int64)
    vertices = np.zeros((n_pairs, 16, 2))
    q_pair = np.empty(0, np.int64)
    q_weight, q_natural = np.empty(0), np.empty((0, 2))
    q_slave, q_master = np.empty((0, 4)), np.empty((0, 4))
    ps, pm = np.zeros((4, 2)), np.zeros((4, 2))
    hs, hm = np.zeros(4), np.zeros(4)
    cx, cy = np.empty(16), np.empty(16)
    polygons = np.zeros((n_pairs, 16, 2))
    centers = np.zeros((n_pairs, 2))
    for phase in range(2):  # 0: clip and count, 1: integrate into arrays of the exact size
        if phase == 1:
            total = np.sum(n_vertices) * n_rule
            q_pair = np.empty(total, np.int64)
            q_weight, q_natural = np.empty(total), np.empty((total, 2))
            q_slave, q_master = np.empty((total, 4)), np.empty((total, 4))
            q = 0
        for p in range(n_pairs):
            if phase == 1 and n_vertices[p] == 0:
                continue
            fs, fm = slave_faces[pairs[p, 0]], master_faces[pairs[p, 1]]
            ns, nm = (3 if fs[3] < 0 else 4), (3 if fm[3] < 0 else 4)
            av = area_vectors[pairs[p, 0]]
            facet_area = np.sqrt(np.sum(av * av))
            n = av / facet_area
            h = np.sqrt(facet_area)  # work in facet-sized units: the tolerances below are relative
            origin = np.zeros(3)
            for a in range(ns):
                origin += x[fs[a]] / ns
            t1 = x[fs[1]] - x[fs[0]]
            t1 = t1 - np.sum(t1 * n) * n
            t1 = t1 / np.sqrt(np.sum(t1 * t1))
            t2 = np.array([n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]])
            for a in range(ns):
                d = (x[fs[a]] - origin) / h
                ps[a, 0], ps[a, 1], hs[a] = np.sum(d * t1), np.sum(d * t2), np.sum(d * n)
            for a in range(nm):
                d = (x[fm[a]] - origin) / h
                pm[a, 0], pm[a, 1], hm[a] = np.sum(d * t1), np.sum(d * t2), np.sum(d * n)

            if phase == 0:
                nv = sutherland_hodgman_clip_quad4_numba(pm[:, 0], pm[:, 1], nm, ps[:, 0], ps[:, 1], ns, cx, cy)
                if nv < 3:
                    continue
                gx, gy = np.mean(cx[:nv]), np.mean(cy[:nv])
                twice_area = 0.0
                for i in range(nv):
                    j = i + 1 if i + 1 < nv else 0
                    twice_area += abs((cx[i] - gx) * (cy[j] - gy) - (cx[j] - gx) * (cy[i] - gy))
                if twice_area <= 0.0:
                    continue
                xi_s, eta_s = _natural(gx, gy, ps, ns)
                xi_m, eta_m = _natural(gx, gy, pm, nm)
                height = (np.sum(_shape(xi_m, eta_m, nm)[:nm] * hm[:nm])
                          - np.sum(_shape(xi_s, eta_s, ns)[:ns] * hs[:ns]))
                if abs(height) * h > search_distance:
                    continue
                n_vertices[p] = nv
                centers[p, 0], centers[p, 1] = gx, gy
                for i in range(nv):
                    polygons[p, i, 0], polygons[p, i, 1] = cx[i], cy[i]
                    vertices[p, i, 0], vertices[p, i, 1] = _natural(cx[i], cy[i], ps, ns)
                continue

            nv, gx, gy = n_vertices[p], centers[p, 0], centers[p, 1]
            for i in range(nv):
                j = i + 1 if i + 1 < nv else 0
                ax, ay = polygons[p, i, 0], polygons[p, i, 1]
                bx, by = polygons[p, j, 0], polygons[p, j, 1]
                tri = 0.5 * abs((ax - gx) * (by - gy) - (bx - gx) * (ay - gy))
                for g in range(n_rule):
                    px = rule[g, 0] * gx + rule[g, 1] * ax + rule[g, 2] * bx
                    py = rule[g, 0] * gy + rule[g, 1] * ay + rule[g, 2] * by
                    xi_s, eta_s = _natural(px, py, ps, ns)
                    xi_m, eta_m = _natural(px, py, pm, nm)
                    q_pair[q], q_weight[q] = p, rule[g, 3] * tri * facet_area
                    q_natural[q, 0], q_natural[q, 1] = xi_s, eta_s
                    q_slave[q], q_master[q] = _shape(xi_s, eta_s, ns), _shape(xi_m, eta_m, nm)
                    q += 1
    return n_vertices, vertices, q_pair, q_weight, q_natural, q_slave, q_master


def _candidate_pairs(x: np.ndarray, slave: np.ndarray, master: np.ndarray, reach: float) -> np.ndarray:
    if not np.isfinite(reach):
        return np.stack(np.meshgrid(np.arange(len(slave)), np.arange(len(master)), indexing="ij"), -1).reshape(-1, 2)
    tree_s = FlatBVHTree3D(slave, x, skin=reach)
    tree_m = FlatBVHTree3D(master, x)
    capacity = 64 * (len(slave) + len(master))
    while True:
        pairs = tree_s.query_pairs_against(tree_m, max_pairs=capacity)
        if len(pairs) < capacity:  # a full buffer means pairs were dropped
            return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        capacity *= 4


def facet_overlaps(slave_faces: Sequence[Sequence[int]], master_faces: Sequence[Sequence[int]],
                   x: np.ndarray, *, search_distance: float,
                   max_normal_cosine: Optional[float] = 0.0) -> FacetOverlaps:
    """Overlaps of two surfaces at the nodal positions `x` (n, 3).

    Only facets whose outward normals satisfy n_slave . n_master < `max_normal_cosine` couple
    (None: any orientation).  `search_distance` bounds the gap along the slave normal and may
    be infinite.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    slave, master = _face_array(slave_faces), _face_array(master_faces)
    av_s = _area_vectors(x, slave)
    pairs = _candidate_pairs(x, slave, master, float(search_distance))
    if max_normal_cosine is not None:
        n_s = av_s / np.linalg.norm(av_s, axis=1)[:, None]
        n_m = _area_vectors(x, master)
        n_m = n_m / np.linalg.norm(n_m, axis=1)[:, None]
        pairs = pairs[np.einsum("ij,ij->i", n_s[pairs[:, 0]], n_m[pairs[:, 1]]) < max_normal_cosine]
    n_vertices, vertices, q_pair, *quadrature = _overlap_pairs(
        x, slave, master, av_s, pairs, float(search_distance), _TRI7)
    hit = n_vertices > 0
    return FacetOverlaps(pairs[hit], n_vertices[hit], vertices[hit], (np.cumsum(hit) - 1)[q_pair], *quadrature)


def dual_transformation(facet_mass: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(A, D) with Phi = A N biorthogonal on each facet: int Phi_a N_b = delta_ab D_a.

    `facet_mass` is int N_a N_b per facet, (F, 4, 4); a triangle has a zero 4th row/column.
    Facets whose mass is singular (covered by a sliver at most) get the lumped standard
    basis, A = I, which keeps the force balance but not biorthogonality.
    """
    D = facet_mass.sum(axis=2)
    A = np.tile(np.eye(4), (len(facet_mass), 1, 1))
    covered = np.flatnonzero(D.sum(axis=1) > 0.0)
    if len(covered):
        m = facet_mass[covered]
        scale = np.trace(m, axis1=1, axis2=2)[:, None]
        unit = m / scale[:, :, None]
        unit[:, 3, 3] += m[:, 3, 3] == 0.0
        regular = np.linalg.cond(unit) < _MAX_FACET_CONDITION
        A[covered[regular]] = (D[covered] / scale)[regular][:, :, None] * np.linalg.inv(unit[regular])
    return A, D


def mortar_coupling(slave_faces: Sequence[Sequence[int]], master_faces: Sequence[Sequence[int]],
                    x: np.ndarray, *, search_distance: float, basis: str = "DUAL") -> MortarCoupling:
    """Mortar operators between two surfaces at the nodal positions `x` (n, 3).

    Facets are tuples of row indices into `x`, ordered so that their normal points out of
    the body; only facets facing each other couple.  `basis` is the multiplier basis: DUAL
    (biorthogonal, diagonal D) or STANDARD (the facet shape functions).
    """
    if basis not in ("DUAL", "STANDARD"):
        raise ValueError(f"basis must be 'DUAL' or 'STANDARD', got {basis!r}")
    x = np.ascontiguousarray(x, dtype=np.float64)
    slave, master = _face_array(slave_faces), _face_array(master_faces)
    slave_nodes, master_nodes = np.unique(slave[slave >= 0]), np.unique(master[master >= 0])

    av_s = _area_vectors(x, slave)
    normals = np.zeros_like(x)
    for k in range(4):
        used = slave[:, k] >= 0
        np.add.at(normals, slave[used, k], av_s[used])
    normals = normals[slave_nodes]
    normals /= np.linalg.norm(normals, axis=1)[:, None]

    ov = facet_overlaps(slave_faces, master_faces, x, search_distance=search_distance)
    pairs = ov.pairs
    facet_mass = np.zeros((len(slave), 4, 4))
    np.add.at(facet_mass, pairs[ov.q_pair, 0], np.einsum("q,qa,qb->qab", ov.q_weight, ov.q_slave, ov.q_slave))
    cross = np.zeros((len(pairs), 4, 4))
    np.add.at(cross, ov.q_pair, np.einsum("q,qa,qb->qab", ov.q_weight, ov.q_slave, ov.q_master))
    covered = np.unique(pairs[:, 0])
    facet_D = facet_mass
    if basis == "DUAL":
        A, D_lumped = dual_transformation(facet_mass)
        facet_D = D_lumped[:, :, None] * np.eye(4)
        cross = np.einsum("pab,pbc->pac", A[pairs[:, 0]], cross)

    def assemble(values, rows, cols, row_nodes, col_nodes) -> csr_matrix:
        r, c = np.broadcast_arrays(rows[:, :, None], cols[:, None, :])
        ok = (r >= 0) & (c >= 0)
        return csr_matrix((values[ok], (np.searchsorted(row_nodes, r[ok]), np.searchsorted(col_nodes, c[ok]))),
                          shape=(len(row_nodes), len(col_nodes)))

    D = assemble(facet_D[covered], slave[covered], slave[covered], slave_nodes, slave_nodes)
    M = assemble(cross, slave[pairs[:, 0]], master[pairs[:, 1]], slave_nodes, master_nodes)
    if basis == "DUAL":
        D.eliminate_zeros()
    gap = -np.einsum("ij,ij->i", normals, D @ x[slave_nodes] - M @ x[master_nodes])
    return MortarCoupling(slave_nodes, master_nodes, D, M, normals, gap, float(ov.q_weight.sum()))
