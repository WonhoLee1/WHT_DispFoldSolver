"""Nodal contact output: the contract between the contact classes and the CPRESS/COPEN/CSTATUS/CSHEAR/CSLIP
fields (output.contact_fields).

A contact class reports its state with ``nodal_output(u) -> NodalContactOutput``.  Definitions (Abaqus
Analysis User's Guide, "About Contact Pairs in Abaqus/Standard"):

- pressure: force per area, compression positive.  Classes whose constraint is a nodal force divide by the
  slave area of the node (`SlaveArea`): reference area in small sliding, current area in finite sliding, and
  1.0 for a slave surface given as nodes only (the Abaqus default of a node-based surface).
- opening: clearance, negative when overclosed; NaN where no main surface faces the node.
- shear: friction stress in the direction of the slip, on the local tangents of `tangent_frame`.
- slip: relative motion summed over the increments in contact; NaN where the class does not track it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class NodalContactOutput:
    """Contact state of the slave nodes of one constraint (module docstring)."""

    node_ids: np.ndarray                 # (n,)
    pressure: np.ndarray                 # (n,)
    opening: np.ndarray                  # (n,)
    sliding: np.ndarray                  # (n,) bool, friction at its limit
    shear: Optional[np.ndarray] = None   # (n, dim - 1); None: not available
    slip: Optional[np.ndarray] = None    # (n, dim - 1); None: not available


def tangent_frame(n: np.ndarray) -> np.ndarray:
    """(dim - 1, dim) local tangents of a unit normal.  3D: the global 1-axis projected on the surface (the
    3-axis when the normal is within 0.1 degrees of it) and n x t1; 2D: the normal turned by +90 degrees."""
    if len(n) == 2:
        return np.array([[-n[1], n[0]]])
    axis = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < np.cos(np.radians(0.1)) else np.array([0.0, 0.0, 1.0])
    t1 = axis - (axis @ n) * n
    t1 /= np.linalg.norm(t1)
    return np.array([t1, np.cross(n, t1)])


def facet_node_areas(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """int N_a n dA per facet and node (F, k, dim) of two-node segments, triangles or bilinear quads."""
    p = x[nodes]
    k, dim = p.shape[1:]
    if k == 2:
        d = p[:, 1] - p[:, 0]
        return np.repeat(0.5 * np.stack([d[:, 1], -d[:, 0]], axis=1)[:, None], 2, axis=1)
    if k == 3:
        return np.repeat(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, None] / 6.0, 3, axis=1)
    if k != 4:
        raise NotImplementedError(f"contact facets with {k} nodes")
    corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    out = np.zeros((len(p), 4, dim))
    for xi, eta in corner / np.sqrt(3.0):
        N = 0.25 * (1 + xi * corner[:, 0]) * (1 + eta * corner[:, 1])
        t_xi = np.einsum("a,fai->fi", 0.25 * corner[:, 0] * (1 + eta * corner[:, 1]), p)
        t_eta = np.einsum("a,fai->fi", 0.25 * corner[:, 1] * (1 + xi * corner[:, 0]), p)
        out += N[None, :, None] * np.cross(t_xi, t_eta)[:, None]
    return out


def _by_size(faces: Sequence[Sequence[int]], nid_to_idx: Dict[int, int]):
    """Facets as arrays of node indices, one array per number of nodes."""
    groups: Dict[int, list] = {}
    for f in faces:
        ids = list(dict.fromkeys(f))  # a collapsed quad is a triangle
        groups.setdefault(len(ids), []).append([nid_to_idx[n] for n in ids])
    return [np.array(g, dtype=np.int64) for g in groups.values()]


def _by_size_with_thickness(faces: Sequence[Sequence[int]], nid_to_idx: Dict[int, int], thickness: Any):
    """Facets as arrays of node indices plus optional per-facet 2D thickness arrays, grouped by node count."""
    if isinstance(thickness, (int, float, np.floating, np.integer)):
        t_val = float(thickness)
        if not np.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"SlaveArea thickness must be positive, got {thickness!r}")
        t_list = [t_val] * len(faces)
    else:
        t_list = [float(v) for v in thickness]
        if len(t_list) != len(faces):
            raise ValueError(f"SlaveArea thickness length ({len(t_list)}) != faces length ({len(faces)})")
        for v in t_list:
            if not np.isfinite(v) or v <= 0.0:
                raise ValueError(f"SlaveArea thickness values must be positive, got {v!r}")
    groups: Dict[int, list] = {}
    t_groups: Dict[int, list] = {}
    for f, tv in zip(faces, t_list):
        ids = list(dict.fromkeys(f))  # a collapsed quad is a triangle
        k = len(ids)
        groups.setdefault(k, []).append([nid_to_idx[n] for n in ids])
        t_groups.setdefault(k, []).append(tv)
    out = []
    for k, g in groups.items():
        ts = t_groups[k]
        t_arr = np.array(ts, dtype=np.float64) if (k == 2 and any(abs(v - 1.0) > 1e-15 for v in ts)) else None
        out.append((np.array(g, dtype=np.int64), t_arr))
    return out


def _moved(coords: np.ndarray, u: np.ndarray) -> np.ndarray:
    x = np.asarray(coords, dtype=float)
    return x + np.asarray(u)[: x.size].reshape(x.shape)


class SlaveArea:
    """Slave surface area attributed to each node."""

    def __init__(
        self,
        faces: Sequence[Sequence[int]],
        nid_to_idx: Dict[int, int],
        coords: np.ndarray,
        current: bool,
        thickness: Any = 1.0,
    ):
        self._groups_with_t = _by_size_with_thickness(faces, nid_to_idx, thickness)
        self._groups = [g for g, _ in self._groups_with_t]
        self._coords, self._current = coords, bool(current)
        self._reference: Optional[np.ndarray] = None  # the constant areas of small sliding, from the first call

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """Area per node index; 0 for nodes of no facet."""
        if self._reference is not None:
            return self._reference
        x = _moved(self._coords, u) if self._current else np.asarray(self._coords, dtype=float)
        area = np.zeros(len(x))
        for nodes, t_arr in self._groups_with_t:
            nodal_mag = np.linalg.norm(facet_node_areas(nodes, x), axis=2)
            if t_arr is not None:
                nodal_mag = nodal_mag * t_arr[:, None]
            np.add.at(area, nodes, nodal_mag)
        if not self._current:
            area.flags.writeable = False
            self._reference = area
        return area

    def area_gradients(self, u: np.ndarray) -> Dict[int, Dict[int, np.ndarray]]:
        """Exact derivative d(A_s)/d(x_v) per slave node index `s` and vertex `v`.

        Empty dict when `self._current` is False (SMALL sliding uses constant reference areas).
        """
        grads: Dict[int, Dict[int, np.ndarray]] = {}
        if not self._current:
            return grads
        x = _moved(self._coords, u)
        for nodes, t_arr in self._groups_with_t:
            k = nodes.shape[1]
            pairs = np.stack([np.repeat(nodes, k, axis=1), np.tile(nodes, (1, k))], axis=2).reshape(-1, 2)
            unique, where = np.unique(pairs, axis=0, return_inverse=True)
            total = np.zeros((len(unique), x.shape[1]))
            g_facets = _facet_area_gradients(nodes, x)
            if t_arr is not None:
                g_facets = g_facets * t_arr[:, None, None, None]
            np.add.at(total, where.ravel(), g_facets.reshape(-1, x.shape[1]))
            for (s, v), g in zip(unique.tolist(), total):
                row = grads.setdefault(s, {})
                row[v] = row[v] + g if v in row else g
        return grads


def _facet_area_gradients(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """d|A_a|/dx_m per facet (F, k, k, dim), A_a = facet_node_areas; 0 where A_a vanishes."""
    p = x[nodes]
    k = p.shape[1]
    if k == 2:
        d = p[:, 1] - p[:, 0]
        g = 0.5 * d * _inverse(np.linalg.norm(d, axis=1))[:, None]
        return np.repeat(np.stack([-g, g], axis=1)[:, None], 2, axis=1)
    a = facet_node_areas(nodes, x)  # refuses other facets
    unit = a * _inverse(np.linalg.norm(a, axis=2))[..., None]
    if k == 3:
        e1, e2, n = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], unit[:, 0]
        g = np.stack([np.cross(e1 - e2, n), np.cross(e2, n), np.cross(-e1, n)], axis=1) / 6.0
        return np.repeat(g[:, None], 3, axis=1)
    corner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    out = np.zeros((len(p), 4, 4, 3))
    for xi, eta in corner / np.sqrt(3.0):
        N = 0.25 * (1 + xi * corner[:, 0]) * (1 + eta * corner[:, 1])
        d_xi = 0.25 * corner[:, 0] * (1 + eta * corner[:, 1])
        d_eta = 0.25 * corner[:, 1] * (1 + xi * corner[:, 0])
        c_xi = np.cross(np.einsum("m,fmi->fi", d_xi, p)[:, None], unit)
        c_eta = np.cross(np.einsum("m,fmi->fi", d_eta, p)[:, None], unit)
        out += N[None, :, None, None] * (d_xi[:, None] * c_eta[:, :, None] - d_eta[:, None] * c_xi[:, :, None])
    return out


def _inverse(length: np.ndarray) -> np.ndarray:
    return np.divide(1.0, length, out=np.zeros_like(length), where=length >= 1e-14)


def area_change_triplets(gradient: Dict[int, np.ndarray], dofs: np.ndarray, force_per_area: np.ndarray):
    """(rows, cols, data) of -d f/d u from the change of a node's area: ``gradient`` is one entry of
    SlaveArea.area_gradients and ``force_per_area`` the derivative of the force on ``dofs``, sign included."""
    vertices = np.fromiter(gradient, dtype=np.int64, count=len(gradient))
    g = np.array(list(gradient.values()))
    dim = g.shape[1]
    block = force_per_area[None, :, None] * g[:, None, :]
    cols = np.broadcast_to((dim * vertices[:, None] + np.arange(dim))[:, None, :], block.shape)
    rows = np.broadcast_to(np.asarray(dofs)[None, :, None], block.shape)
    keep = block != 0.0
    return rows[keep].tolist(), cols[keep].tolist(), block[keep].tolist()


def nodal_pressure_areas(constraint: Any, u: np.ndarray) -> Optional[np.ndarray]:
    """Tributary slave nodal areas when `constraint.law` is a pressure soft law and `slave_area` is set."""
    from dispsolver.constraint3d.pressure_overclosure import is_pressure_soft_law

    if not is_pressure_soft_law(getattr(constraint, "law", None)):
        return None
    slave_area = getattr(constraint, "slave_area", None)
    if slave_area is None:
        return None
    return slave_area(u)


def node_area_value(areas: Optional[np.ndarray], idx: int) -> float:
    """Positive tributary area at node index `idx`, or unit area 1.0 fallback."""
    if areas is not None and areas[idx] > 0.0:
        return float(areas[idx])
    return 1.0


def from_spring_forces(constraint: Any, u: np.ndarray, node_ids: Sequence[int], force: np.ndarray,
                       opening: np.ndarray, sliding: np.ndarray, shear_force: np.ndarray,
                       slip: Optional[np.ndarray] = None) -> NodalContactOutput:
    """Output of a class that applies one force per slave node (``constraint.slave_area``: SlaveArea or None)."""
    ids = np.asarray(node_ids, dtype=np.int64)
    area = np.ones(len(ids))
    slave_area = getattr(constraint, "slave_area", None)
    if slave_area is not None and len(ids):
        area = slave_area(u)[[constraint.nid_to_idx[n] for n in node_ids]]
        area = np.where(area > 0.0, area, 1.0)
    return NodalContactOutput(ids, force / area, opening, sliding, shear_force / area[:, None], slip)


def from_nodal_force(faces: Sequence[Sequence[int]], closed: Dict[Tuple[int, ...], np.ndarray], nid_to_idx: Dict[int, int],
                     coords: np.ndarray, u: np.ndarray, internal_force: np.ndarray,
                     sliding: Collection[int] = (), thickness: float = 1.0) -> NodalContactOutput:
    """Output, at the nodes of `faces`, of a class that integrates tractions without nodal pressures: the
    assembled (internal) force of each node over the area of its closed facets.  Exact for a uniform pressure.

    closed: the facets with a closed contact point, each with the normal of the opposite surface there (it
    points to the facet, so it tells the outward side whatever the node order).  sliding: node numbers whose
    friction is at its limit."""
    t_val = float(thickness)
    if not np.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"from_nodal_force thickness must be positive, got {thickness!r}")
    x = _moved(coords, u)
    f = np.asarray(internal_force)[: x.size].reshape(x.shape)
    area = np.zeros_like(x)
    for face, normal in closed.items():
        nodes, = _by_size([face], nid_to_idx)
        a = facet_node_areas(nodes, x)[0]
        if nodes.shape[1] == 2 and t_val != 1.0:
            a = a * t_val
        np.add.at(area, nodes[0], -np.sign(a.sum(axis=0) @ normal) * a)
    ids = np.array(sorted({n for face in faces for n in face}), dtype=np.int64)
    idx = np.array([nid_to_idx[n] for n in ids], dtype=np.int64)
    A = np.linalg.norm(area[idx], axis=1)
    n = area[idx] / np.where(A > 0.0, A, 1.0)[:, None]
    traction = f[idx] / np.where(A > 0.0, A, np.inf)[:, None]
    pressure = np.einsum("ai,ai->a", traction, n)
    shear = np.zeros((len(ids), x.shape[1] - 1))
    for a in np.flatnonzero(pressure > 0.0):  # the contact normal points into the body
        shear[a] = tangent_frame(-n[a]) @ traction[a]
    return NodalContactOutput(ids, pressure, np.full(len(ids), np.nan), np.isin(ids, list(sliding)), shear)
