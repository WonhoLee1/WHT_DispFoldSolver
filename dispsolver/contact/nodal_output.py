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
from typing import Any, Dict, Optional, Sequence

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


def _moved(coords: np.ndarray, u: np.ndarray) -> np.ndarray:
    x = np.asarray(coords, dtype=float)
    return x + np.asarray(u)[: x.size].reshape(x.shape)


class SlaveArea:
    """Slave surface area attributed to each node."""

    def __init__(self, faces: Sequence[Sequence[int]], nid_to_idx: Dict[int, int], coords: np.ndarray, current: bool):
        self._groups, self._coords, self._current = _by_size(faces, nid_to_idx), coords, bool(current)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """Area per node index; 0 for nodes of no facet."""
        x = _moved(self._coords, u) if self._current else np.asarray(self._coords, dtype=float)
        area = np.zeros(len(x))
        for nodes in self._groups:
            np.add.at(area, nodes, np.linalg.norm(facet_node_areas(nodes, x), axis=2))
        return area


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


def from_nodal_force(faces: Sequence[Sequence[int]], nid_to_idx: Dict[int, int], coords: np.ndarray, u: np.ndarray,
                     internal_force: np.ndarray, friction: bool = False) -> NodalContactOutput:
    """Output of a class that integrates tractions without nodal pressures: the assembled (internal) force of
    each node over the area of its facets that face the force.  Exact for a uniform pressure."""
    x = _moved(coords, u)
    dim = x.shape[1]
    f = np.asarray(internal_force)[: x.size].reshape(x.shape)
    size = np.linalg.norm(f, axis=1)
    area = np.zeros_like(x)
    for nodes in _by_size(faces, nid_to_idx):
        a = facet_node_areas(nodes, x)
        along = np.einsum("fai,fai->fa", a, f[nodes])
        facing = np.abs(along) > 0.5 * np.linalg.norm(a, axis=2) * size[nodes]
        np.add.at(area, nodes, np.where(facing, np.sign(along), 0.0)[:, :, None] * a)
    ids = np.array(sorted({n for face in faces for n in face}), dtype=np.int64)
    idx = np.array([nid_to_idx[n] for n in ids], dtype=np.int64)
    A = np.linalg.norm(area[idx], axis=1)
    n = area[idx] / np.where(A > 0.0, A, 1.0)[:, None]
    traction = f[idx] / np.where(A > 0.0, A, np.inf)[:, None]
    pressure = np.einsum("ai,ai->a", traction, n)
    shear = np.zeros((len(ids), dim - 1))
    if friction:
        for a in np.flatnonzero(pressure > 0.0):  # the contact normal points into the body
            shear[a] = tangent_frame(-n[a]) @ traction[a]
    return NodalContactOutput(ids, pressure, np.full(len(ids), np.nan), np.zeros(len(ids), dtype=bool), shear)
