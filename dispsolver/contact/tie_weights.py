"""*TIE coefficients: every secondary node as a weighted mean of main nodes, u_s = W u_m.

Surface-to-surface (the Abaqus/Standard default): W = D^-1 M of the dual mortar kernel
(``mortar_kernel3d``), which averages the main surface over the secondary facets around the node.
Node-to-surface: the main shape functions at the closest point of the main surface.  Rows of W sum to 1.

Abaqus semantics (Constraints guide, "Mesh Tie Constraints"):
- default position tolerance: 10 % (surface-to-surface) or 5 % (node-to-surface) of the typical main
  facet diagonal;
- a node is tied if it lies within the tolerance, or (surface-to-surface) if it belongs to a secondary
  facet "a significant portion" of which is within the tolerance at less than 30 degrees to the main
  surface.  Abaqus gives no number for that portion: here it is half of the facet area;
- a node past the edge of the main surface by more than the tolerance stays free, even if its facet is tied.

2D surfaces are segment chains. They are extruded into quadrilaterals so that the one 3D kernel serves both
dimensions: the dual basis of a product mesh is the product of the dual bases, hence summing the two layers
of main nodes gives the 2D weights. For axisymmetric bodies the extrusion height is proportional to the
radius, which puts the circumference into the area element.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from dispsolver.contact.general_contact3d import _project_point_to_tri3
from dispsolver.contact.general_contact_numba import _project_point_to_quad4_numba
from dispsolver.contact.mortar_kernel3d import _area_vectors, _face_array, facet_overlaps, mortar_coupling

_MIN_COVERED_FRACTION = 0.5
_MAX_FACET_ANGLE = np.deg2rad(30.0)
_ROUNDOFF = 1.0e-6     # of the facet diagonal: coordinates closer than this count as coincident


def typical_diagonal(faces: Sequence[Sequence[int]], x: np.ndarray) -> float:
    """Mean largest corner-to-corner distance of the facets (a segment: its length)."""
    return float(np.mean([max(np.linalg.norm(x[a] - x[b]) for a in f for b in f) for f in faces]))


def _extrude(faces, x, axisymmetric: bool):
    """Segments (a, b) -> quads (a, b, b', a') with the same outward normal; node k' is row n + k."""
    n = len(x)
    z = x[:, 0] / np.abs(x[:, 0]).max() if axisymmetric else np.ones(n)
    z = z * typical_diagonal(faces, x)
    return ([(a, b, b + n, a + n) for a, b in faces],
            np.vstack([np.column_stack([x, np.zeros(n)]), np.column_stack([x, z])]))


def _closest_point(p: np.ndarray, faces: np.ndarray, x: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """(distance, nodes, weights) of the point of the surface closest to ``p`` (inside a facet or on an edge)."""
    corners = x[np.where(faces < 0, faces[:, :1], faces)]
    center = corners.mean(axis=1)
    radius = np.linalg.norm(corners - center[:, None], axis=2).max(axis=1)
    d = np.linalg.norm(center - p, axis=1)
    best = (np.inf, None, None)
    for f in np.flatnonzero(d - radius <= (d + radius).min()):     # no other facet can hold the closest point
        nodes = faces[f][faces[f] >= 0]
        q, h = (x[nodes] - center[f]) / radius[f], (p - center[f]) / radius[f]
        if len(nodes) == 4:
            xi, eta = _project_point_to_quad4_numba(h, q, 25, 1e-14)[:2]
            w = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
            inside = max(abs(xi), abs(eta)) <= 1.0
        else:
            w = np.array(_project_point_to_tri3(h, *q)[:3])
            inside = w.min() >= 0.0
        if inside:
            trials = [w]
        else:
            trials = []
            for a in range(len(nodes)):
                b = (a + 1) % len(nodes)
                e = q[b] - q[a]
                t = np.clip(np.dot(h - q[a], e) / np.dot(e, e), 0.0, 1.0)
                w = np.zeros(len(nodes))
                w[a], w[b] = 1.0 - t, t
                trials.append(w)
        for w in trials:
            dist = radius[f] * float(np.linalg.norm(w @ q - h))
            if dist < best[0]:
                best = (dist, nodes, w)
    return best


def _facets_on_main(slave: np.ndarray, master: np.ndarray, x: np.ndarray, distance: float):
    """(tied as a whole, partly off the main surface) per secondary facet (see the module docstring)."""
    ov = facet_overlaps(slave, master, x, search_distance=distance)
    av_s, av_m = _area_vectors(x, slave), _area_vectors(x, master)
    area = np.linalg.norm(av_s, axis=1)
    cosine = -np.einsum("pi,pi->p", av_s[ov.pairs[:, 0]], av_m[ov.pairs[:, 1]])
    cosine /= area[ov.pairs[:, 0]] * np.linalg.norm(av_m[ov.pairs[:, 1]], axis=1)
    facet = ov.pairs[ov.q_pair, 0]
    near = np.where((cosine > np.cos(_MAX_FACET_ANGLE))[ov.q_pair], ov.q_weight, 0.0)
    covered = np.bincount(facet, ov.q_weight, len(slave)) / area
    # more than fully covered: two sheets of the main surface face the facet; its nodes take the closest one
    tied = (np.bincount(facet, near, len(slave)) / area >= _MIN_COVERED_FRACTION) & (covered <= 1.0 + _ROUNDOFF)
    return tied, covered < 1.0 - _ROUNDOFF


def _overhang(p: np.ndarray, nodes: np.ndarray, w: np.ndarray, x: np.ndarray) -> float:
    """Distance of ``p`` past the edge of the main surface: from its closest point ``w``, along the facet."""
    c = x[nodes]
    n = np.cross(c[2] - c[0], c[-1] - c[1])
    d = p - w @ c
    return float(np.linalg.norm(d - np.dot(d, n) / np.dot(n, n) * n))


def tie_weights(slave_faces: Optional[Sequence[Sequence[int]]], master_faces: Sequence[Sequence[int]],
                slave_nodes: np.ndarray, x: np.ndarray, *, tolerance: Optional[float] = None,
                surface_to_surface: bool = True, tie_all: bool = False, axisymmetric: bool = False,
                ) -> Tuple[np.ndarray, csr_matrix, float]:
    """``(tied, W, tolerance)``: which of ``slave_nodes`` are tied, their weights on all rows of ``x``, and the
    position tolerance used (``tolerance=None``: the Abaqus default).

    Facets index ``x`` (n, dim) and are ordered with outward normals. ``slave_faces=None`` is a node-based
    secondary surface (node-to-surface). ``tie_all`` ties every node whatever its distance (TIED NSET).
    """
    n = len(x)
    s2s = surface_to_surface and slave_faces is not None
    diagonal = typical_diagonal(master_faces, x)
    if tolerance is None:
        tolerance = (0.10 if s2s else 0.05) * diagonal
    reach = max(tolerance, _ROUNDOFF * diagonal)
    if x.shape[1] == 2:
        master_faces, x3 = _extrude(master_faces, x, axisymmetric)
        if s2s:
            slave_faces = _extrude(slave_faces, x, axisymmetric)[0]
    else:
        x3 = x
    master = _face_array(master_faces)
    closest = {}
    if tie_all:
        closest = {int(a): _closest_point(x3[a], master, x3) for a in slave_nodes}
        reach = max(reach, 2.0 * max(c[0] for c in closest.values()))      # the facets around these nodes

    mortar_row, W_mortar = {}, None
    if s2s:
        slave = _face_array(slave_faces)
        on_main, partial = _facets_on_main(slave, master, x3, reach)
        at_edge = set(slave[on_main & partial].ravel().tolist())
        if on_main.any():
            mc = mortar_coupling([f[f >= 0] for f in slave[on_main]], master_faces, x3, search_distance=reach)
            W_mortar = mc.M.multiply(1.0 / mc.D.diagonal()[:, None]).tocsr()
            mortar_row = {int(a): i for i, a in enumerate(mc.slave_nodes)}

    tied = np.zeros(len(slave_nodes), dtype=bool)
    rows, cols, vals = [], [], []
    for a in slave_nodes:
        a = int(a)
        if a in mortar_row:
            r = W_mortar.getrow(mortar_row[a])
            nodes, w = mc.master_nodes[r.indices], r.data
            if a in at_edge and not tie_all:
                _, near_nodes, near_w = _closest_point(x3[a], master, x3)
                if _overhang(x3[a], near_nodes, near_w, x3) > reach:
                    continue
        else:
            dist, nodes, w = closest[a] if a in closest else _closest_point(x3[a], master, x3)
            if dist > reach:
                continue
        k = int(np.searchsorted(slave_nodes, a))
        tied[k] = True
        rows += [k] * len(nodes)
        cols += (nodes % n).tolist()                                       # main nodes of both layers add up
        vals += w.tolist()
    W = csr_matrix((vals, (rows, cols)), shape=(len(slave_nodes), n))[tied]
    W.data[np.abs(W.data) < 1e-12] = 0.0                                   # a round-off weight is not a main node
    W.eliminate_zeros()
    W = W.multiply(1.0 / np.asarray(W.sum(axis=1))).tocsr()
    return tied, W, reach
