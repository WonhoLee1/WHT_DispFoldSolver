"""Finite-sliding 2D mortar contact with Coulomb friction, evaluated by the 3D class.

Every segment is extruded by h, the mean slave segment length, into a quadrilateral whose two layers move
together: u3 = P u2 with zero out-of-plane displacement.  The strip of `FiniteSlidingDualMortar3D`
(formulation and references there) then gives, scaled by the out-of-plane `thickness` t,

    f2 = P^T f3 * (t / h),    K2 = P^T K3 P * (t / h),

and K2 is the exact derivative of f2 because P, h and t are constant.  The dual basis of a product mesh is the
product of the dual bases, so both layers carry equal nodal pressures and the result does not depend on h.
Pressures (CPRESS) are thickness-independent; forces scale with t (t=1.0 reproduces per-unit-thickness).
Plane strain and plane stress only: an axisymmetric surface would need a height proportional to the radius.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from dispsolver.constraint3d.augmentation import mean_face_edge_length, resolve_augmentation_tolerance
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from dispsolver.contact.nodal_output import NodalContactOutput, facet_node_areas, tangent_frame


class FiniteSlidingMortar2D:
    """Finite-sliding mortar contact between chains of two-node segments (module docstring).

    Segments are ordered with their body on the left, as the faces of counter-clockwise elements are.
    Arguments and contract are those of `FiniteSlidingDualMortar3D`; displacements, forces and node ids are
    those of the 2D mesh, forces scaled by the out-of-plane thickness.
    """

    shrink_uses_largest_penetration = FiniteSlidingDualMortar3D.shrink_uses_largest_penetration

    def __init__(
        self,
        slave_segments: List[Tuple[int, int]],
        master_segments: List[Tuple[int, int]],
        nid_to_idx: Dict[int, int],
        coords: np.ndarray,
        penalty_stiffness: float = 1.0e8,
        *,
        augmented_lagrange: bool = False,
        augmentation_tolerance: Optional[float] = None,
        master_interior: Optional[Dict[tuple, np.ndarray]] = None,
        thickness: float = 1.0,
        name: str = "FINITE_SLIDING_MORTAR_2D",
        **options: Any,
    ):
        """`options`: position_tolerance, opposing_normal_threshold, mortar_type, friction_coefficient,
        elastic_slip and slip_tolerance of the 3D class."""
        t_val = float(thickness)
        if not np.isfinite(t_val) or t_val <= 0.0:
            raise ValueError(f"{name}: thickness must be positive, got {thickness!r}")
        self.thickness = t_val
        self.name = name
        self.slave_segments = [tuple(s) for s in slave_segments]
        self.master_segments = [tuple(s) for s in master_segments]
        if any(len(s) != 2 or s[0] == s[1] for s in self.slave_segments + self.master_segments):
            raise NotImplementedError(f"{name}: 2D mortar contact supports two-node segments only")
        self.nid_to_idx = nid_to_idx
        self.coords = np.asarray(coords, dtype=np.float64)
        n = self._n = len(self.coords)
        self._height = mean_face_edge_length(self.slave_segments, self.coords, nid_to_idx)
        # Node k of the mesh is k and k + offset in the strip, rows i and i + n
        self._offset = max(nid_to_idx) - min(nid_to_idx) + 1
        self._slave_nids = sorted({k for s in self.slave_segments for k in s})
        if augmented_lagrange and augmentation_tolerance is None:  # the strip would mix its height into the length
            augmentation_tolerance = resolve_augmentation_tolerance(
                mean_face_edge_length(self.master_segments, self.coords, nid_to_idx),
                surface_to_surface=True, finite_sliding=True)
        self._strip = FiniteSlidingDualMortar3D(
            slave_faces=[self._quad(s) for s in self.slave_segments],
            master_faces=[self._quad(s) for s in self.master_segments],
            nid_to_idx={**nid_to_idx, **{k + self._offset: i + n for k, i in nid_to_idx.items()}},
            coords=np.vstack([np.column_stack([self.coords, np.full(n, z)]) for z in (0.0, self._height)]),
            penalty_stiffness=penalty_stiffness, augmented_lagrange=augmented_lagrange,
            augmentation_tolerance=augmentation_tolerance, name=name,
            master_interior={self._quad(s): np.array([*p[:2], 0.5 * self._height])
                             for s, p in (master_interior or {}).items()},
            **options)
        self._output_tangent = self._reference_output_tangent()

    def _quad(self, segment: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """The strip facet of a segment, with the same outward normal."""
        a, b = segment
        return a, b, b + self._offset, a + self._offset

    def _lift(self, u: np.ndarray) -> np.ndarray:
        """Displacements of the strip."""
        v = np.zeros((2, self._n, 3))
        v[:, :, :2] = np.asarray(u, dtype=np.float64)[: 2 * self._n].reshape(self._n, 2)
        return v.ravel()

    def _both_layers(self, nodes: Iterable[int]) -> Set[int]:
        return {k + shift for k in nodes for shift in (0, self._offset)}

    def _in_mesh(self, nodes: Iterable[int]) -> Set[int]:
        """Mesh nodes of which at least one layer is in `nodes`."""
        nodes = set(nodes)
        return {k for k in self._slave_nids if k in nodes or k + self._offset in nodes}

    def _reference_output_tangent(self) -> np.ndarray:
        """(n, 2) per slave node: the 2D output tangent on the two output tangents of the strip.  Both frames
        turn with the surface, so the components in the reference configuration hold throughout."""
        normal = dict.fromkeys(self._slave_nids, 0.0)
        rows = np.array([[self.nid_to_idx[k] for k in s] for s in self.slave_segments])
        for segment, areas in zip(self.slave_segments, facet_node_areas(rows, self.coords)):
            for k, area in zip(segment, areas):
                normal[k] = normal[k] - area  # the contact normal enters the slave
        out = []
        for k in self._slave_nids:
            n = normal[k] / np.linalg.norm(normal[k])
            out.append(tangent_frame(np.array([*n, 0.0])) @ [*tangent_frame(n)[0], 0.0])
        return np.array(out)

    # -- settings and state shared with the strip ---------------------------------------------------
    @property
    def mu(self) -> float:
        return self._strip.mu

    @property
    def elastic_slip(self) -> float:
        return self._strip.elastic_slip

    @property
    def k_contact(self) -> float:
        return self._strip.k_contact

    @property
    def mortar_type(self) -> str:
        return self._strip.mortar_type

    @property
    def augmented_lagrange(self) -> bool:
        return self._strip.augmented_lagrange

    @property
    def augmentation_tolerance(self) -> Optional[float]:
        return self._strip.augmentation_tolerance

    @property
    def frozen_active_nodes(self) -> Optional[Set[int]]:
        frozen = self._strip.frozen_active_nodes
        return None if frozen is None else self._in_mesh(frozen)

    @frozen_active_nodes.setter
    def frozen_active_nodes(self, nodes: Optional[Iterable[int]]) -> None:
        self._strip.frozen_active_nodes = None if nodes is None else self._both_layers(nodes)

    def set_allowed_penetration(self, values: Dict[int, float]) -> None:
        """Penetration tolerated per slave node (*CONTACT INTERFERENCE); absent nodes: 0."""
        self._strip.set_allowed_penetration({k + shift: v for k, v in values.items() for shift in (0, self._offset)})

    def capture_state(self) -> Dict[str, Any]:
        return self._strip.capture_state()

    def restore_state(self, state: Dict[str, Any]) -> None:
        self._strip.restore_state(state)

    # -- evaluation ---------------------------------------------------------------------------------
    def assemble(self, u: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
        """Contact force (len(u),), tangent d f / d u as (rows, cols, data), and statistics."""
        f3, (rows, cols, data), stats = self._strip.assemble(self._lift(u))
        n = self._n
        scale = self.thickness / self._height
        force = np.zeros(len(u))
        force[: 2 * n] = f3.reshape(2, n, 3)[:, :, :2].sum(axis=0).ravel() * scale
        plane = (rows % 3 < 2) & (cols % 3 < 2)
        rows, cols = (2 * (i // 3 % n) + i % 3 for i in (rows[plane], cols[plane]))
        K = sp.csr_matrix((data[plane] * scale, (rows, cols)), shape=(len(u), len(u))).tocoo()  # adds up the layers
        stats = {**stats, "n_active": 0.5 * stats["n_active"], "n_triplets": float(K.nnz),
                 "total_normal_force": stats["total_normal_force"] * scale}
        return force, (K.row.astype(np.int32), K.col.astype(np.int32), K.data), stats

    def penetration(self, u: np.ndarray) -> Dict[int, float]:
        """Weighted penetration per slave node."""
        values = self._strip.penetration(self._lift(u))
        return {k: values[k] for k in self._slave_nids}

    def reproject_deformed(self, u: np.ndarray) -> None:
        self._strip.reproject_deformed(self._lift(u))

    def get_active_set(self, u: np.ndarray) -> frozenset:
        """Slave nodes in contact."""
        return frozenset(self._in_mesh(self._strip.get_active_set(self._lift(u))))

    def get_friction_state(self, u: np.ndarray) -> frozenset:
        """Slave nodes in contact that slide."""
        return frozenset(self._in_mesh(self._strip.get_friction_state(self._lift(u))))

    def commit_friction_state(self, u: np.ndarray) -> None:
        """Make `u` the converged state from which the slip of the next increment is measured."""
        self._strip.commit_friction_state(self._lift(u))

    def augmentation_residual(self, u: np.ndarray) -> float:
        return self._strip.augmentation_residual(self._lift(u))

    def update_augmented_multipliers(self, u: np.ndarray, omega: float = 1.0) -> Dict[str, float]:
        return self._strip.update_augmented_multipliers(self._lift(u), omega)

    def nodal_output(self, u: np.ndarray) -> NodalContactOutput:
        """Contact state per slave node (contact.nodal_output)."""
        out = self._strip.nodal_output(self._lift(u))
        row = {int(k): i for i, k in enumerate(out.node_ids)}
        at = [row[k] for k in self._slave_nids]
        tangential = lambda v: None if v is None else np.sum(v[at] * self._output_tangent, axis=1, keepdims=True)
        return NodalContactOutput(np.array(self._slave_nids), out.pressure[at], out.opening[at], out.sliding[at],
                                  tangential(out.shear), tangential(out.slip))
