"""
surface_contact2d.py
====================
Penalty-based 2D Node-to-Analytical-Rigid-Line Contact Constraint.

Frictionless, hard / soft, small-sliding, node-to-surface penalty contact
between deformable 2D slave nodes and a flat analytical rigid line.
Pure SPD variational formulation compatible with Intel oneMKL PARDISO.
"""

from __future__ import annotations
from typing import Any, List, Tuple, Dict, Optional, Set
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from dispsolver.contact.nodal_output import (
    NodalContactOutput,
    from_spring_forces,
    nodal_pressure_areas,
    node_area_value,
)
from dispsolver.constraint3d.augmentation import (
    augment_multipliers,
    augmentation_violation,
    mean_nearest_spacing,
    resolve_augmentation_tolerance,
)
from dispsolver.constraint3d.pressure_overclosure import HardLaw


class SurfaceContactConstraint2D:
    """Penalty-based node-to-analytical-rigid-line frictionless contact in 2D.

    Parameters
    ----------
    slave_node_ids : list of int
        Node IDs of the deformable body's candidate contact surface.
    rigid_line_point : (2,) ndarray
        A point on the rigid line.
    rigid_line_normal : (2,) ndarray
        UNIT normal of the rigid line, pointing toward the deformable body
        (a slave node has penetrated once (x - point) . normal < 0).
    nid_to_idx : dict
        Mapping from global node ID to solver node index (0-indexed).
    coords : ndarray of shape (n_nodes, 2)
        Initial (reference) 2D coordinates of all nodes in the mesh.
    penalty_stiffness : float
        Penalty stiffness k_contact [force/length].
    strain_free_adjust : bool
        If True, adjust initial penetration to zero.
    name : str
        Constraint name.
    """

    def __init__(
        self,
        slave_node_ids: List[int],
        rigid_line_point: np.ndarray,
        rigid_line_normal: np.ndarray,
        nid_to_idx: Dict[int, int],
        coords: np.ndarray,
        penalty_stiffness: float = 1.0e8,
        strain_free_adjust: bool = False,
        stabilization_coefficient: float = 0.0,
        augmented_lagrange: bool = False,
        law: Optional[Any] = None,
        chatter_stabilization: bool = False,
        hysteresis_band: float = 0.0,
        friction_coefficient: float = 0.0,
        reference_node: Optional[Any] = None,
        ref_idx: Optional[int] = None,
        name: str = "Contact2D",
        augmentation_tolerance: Optional[float] = None,
    ):
        for option, value in (("friction", friction_coefficient), ("contact stabilization", stabilization_coefficient),
                              ("chatter stabilization", chatter_stabilization)):
            if value:
                raise NotImplementedError(f"{name}: {option} is not implemented for 2D contact with a rigid line")
        self.name = name
        self.slave_node_ids = list(slave_node_ids)
        self.nid_to_idx = dict(nid_to_idx)
        self.coords = np.asarray(coords, dtype=np.float64)[:, :2]
        self.point = np.asarray(rigid_line_point, dtype=np.float64)[:2]
        self.point_init = self.point.copy()
        n_raw = np.asarray(rigid_line_normal, dtype=np.float64)[:2]
        norm_n = np.linalg.norm(n_raw)
        self.normal = n_raw / norm_n if norm_n > 1e-12 else np.array([0.0, 1.0], dtype=np.float64)

        self.reference_node = reference_node
        self.ref_idx = ref_idx
        if self.ref_idx is None and reference_node is not None:
            if reference_node in self.nid_to_idx:
                self.ref_idx = self.nid_to_idx[reference_node]
            elif isinstance(reference_node, str) and reference_node.isdigit() and int(reference_node) in self.nid_to_idx:
                self.ref_idx = self.nid_to_idx[int(reference_node)]

        self.penalty_stiffness = float(penalty_stiffness)
        self.strain_free_adjust = bool(strain_free_adjust)
        self.augmented_lagrange = bool(augmented_lagrange)
        if self.augmented_lagrange and augmentation_tolerance is None:
            x = np.asarray(coords)[[self.nid_to_idx[n] for n in self.slave_node_ids], :2]
            augmentation_tolerance = resolve_augmentation_tolerance(
                mean_nearest_spacing(x, f"SurfaceContactConstraint2D '{name}'"))
        self.augmentation_tolerance = augmentation_tolerance
        self.law = law if law is not None else HardLaw(self.penalty_stiffness)

        # Store initial coordinates
        self.ref_coords = {}
        for nid in self.slave_node_ids:
            if nid in self.nid_to_idx:
                idx = self.nid_to_idx[nid]
                self.ref_coords[nid] = coords[idx, :2].copy()

        # Strain-free initial adjustment if initial penetration exists
        self.initial_offsets = {nid: 0.0 for nid in self.slave_node_ids}
        if self.strain_free_adjust:
            for nid, X0 in self.ref_coords.items():
                g0 = float(np.dot(X0 - self.point, self.normal))
                if g0 < 0.0:
                    self.initial_offsets[nid] = -g0

        # Multiplier storage for Augmented Lagrangian
        self._lam = {nid: 0.0 for nid in self.slave_node_ids}
        self.frozen_active_nodes: Optional[Set[int]] = None

    def _get_current_plane_point(self, u: np.ndarray) -> np.ndarray:
        if self.ref_idx is not None and len(u) > 2 * self.ref_idx + 1:
            u_ref = u[2 * self.ref_idx : 2 * self.ref_idx + 2]
            return self.point_init + u_ref
        return self.point

    def _penetrations(self, u: np.ndarray) -> Dict[int, float]:
        curr_pt = self._get_current_plane_point(u)
        out = {}
        for nid, X0 in self.ref_coords.items():
            idx = self.nid_to_idx[nid]
            out[nid] = -float(np.dot(X0 + u[2 * idx: 2 * idx + 2] - curr_pt, self.normal)) - self.initial_offsets[nid]
        return out

    def _force(self, nid: int, pen: float, area: float = 1.0) -> Tuple[float, float]:
        """(force, stiffness) of a slave node; (0, 0) when open. A node frozen by the solver's chatter
        control stays closed: a multiplier update alone must not open it before u has followed."""
        if self.augmented_lagrange:
            f = self._lam[nid] + self.penalty_stiffness * pen
            frozen = nid in (self.frozen_active_nodes or ())
            return (f, self.penalty_stiffness) if f > 0.0 or frozen else (0.0, 0.0)
        p, dp = self.law.evaluate(pen)
        return p * area, dp * area

    def nodal_output(self, u: np.ndarray) -> NodalContactOutput:
        """Contact state per slave node (contact.nodal_output)."""
        pen = self._penetrations(u)
        areas = nodal_pressure_areas(self, u)
        force = np.array([
            self._force(nid, g, node_area_value(areas, self.nid_to_idx[nid]))[0]
            for nid, g in pen.items()
        ])
        return from_spring_forces(self, u, list(pen), force, -np.array(list(pen.values())),
                                  np.zeros(len(pen), dtype=bool), np.zeros((len(pen), 1)))

    def get_active_set(self, u: np.ndarray) -> frozenset:
        """Slave node IDs that carry a contact force (Severe Discontinuity Iteration tracking)."""
        return frozenset(nid for nid, pen in self._penetrations(u).items() if any(self._force(nid, pen)))

    def assemble(self, u: np.ndarray) -> Tuple[csr_matrix, np.ndarray, Dict[str, Any]]:
        """Assemble contact stiffness and contact internal force vector for 2D system.

        Returns
        -------
        K_c : csr_matrix
            Sparse contact tangent stiffness (num_dofs, num_dofs).
        f_c : ndarray
            Contact force vector (num_dofs,).
        stats : dict
            Contact diagnostics (active_count, max_penetration, etc.).
        """
        n_dofs = len(u)
        n_nodes = n_dofs // 2

        rows: List[int] = []
        cols: List[int] = []
        data: List[float] = []
        f_c = np.zeros(n_dofs, dtype=np.float64)

        nx, ny = self.normal[0], self.normal[1]
        nn_T = np.array([
            [nx * nx, nx * ny],
            [ny * nx, ny * ny]
        ], dtype=np.float64)

        active_count = 0
        max_pen = 0.0
        total_normal_force = 0.0

        has_ref = (self.ref_idx is not None and (2 * self.ref_idx + 1 < n_dofs))
        areas = nodal_pressure_areas(self, u)
        area_grads = (
            self.slave_area.area_gradients(u)
            if (areas is not None and getattr(self.slave_area, "_current", False))
            else {}
        )

        for nid, pen in self._penetrations(u).items():
            idx = self.nid_to_idx[nid]
            area = node_area_value(areas, idx)
            f_mag, k_pen = self._force(nid, pen, area)
            if f_mag or k_pen:  # zero stiffness with a force: a flat part of a tabular law
                active_count += 1
                max_pen = max(max_pen, pen)

                total_normal_force += f_mag

                # Contact force pushes outward in +normal direction on slave node
                # f_int = f_int_elem - f_contact, so opposing internal force is -f_contact
                f_c[2 * idx + 0] -= f_mag * nx
                f_c[2 * idx + 1] -= f_mag * ny

                # Newton's 3rd Law: equal and opposite force on the rigid reference node
                if has_ref:
                    f_c[2 * self.ref_idx + 0] += f_mag * nx
                    f_c[2 * self.ref_idx + 1] += f_mag * ny

                # Contact tangent stiffness K_node = k_pen * (n x n^T)
                for a in range(2):
                    for b in range(2):
                        val = k_pen * nn_T[a, b]
                        # Slave diagonal block
                        rows.append(2 * idx + a)
                        cols.append(2 * idx + b)
                        data.append(val)

                        if has_ref:
                            # Reference diagonal block
                            rows.append(2 * self.ref_idx + a)
                            cols.append(2 * self.ref_idx + b)
                            data.append(val)

                            # Coupling cross-terms: d(f_slave)/d(u_ref) and d(f_ref)/d(u_slave)
                            rows.append(2 * idx + a)
                            cols.append(2 * self.ref_idx + b)
                            data.append(-val)

                            rows.append(2 * self.ref_idx + a)
                            cols.append(2 * idx + b)
                            data.append(-val)

                if area_grads and area > 0.0:
                    p_raw = f_mag / area
                    if p_raw != 0.0:
                        for m_idx, g_vec in area_grads.get(idx, {}).items():
                            for a in range(2):
                                n_a = nx if a == 0 else ny
                                for b in range(2):
                                    val = -p_raw * n_a * g_vec[b]
                                    if val != 0.0:
                                        rows.append(2 * idx + a)
                                        cols.append(2 * m_idx + b)
                                        data.append(val)
                                        if has_ref:
                                            rows.append(2 * self.ref_idx + a)
                                            cols.append(2 * m_idx + b)
                                            data.append(-val)

        stats = {
            "active_count": active_count,
            "max_penetration": max_pen,
            "total_normal_force": total_normal_force,
        }
        return (
            f_c,
            (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32), np.array(data, dtype=np.float64)),
            stats,
        )

    def augmentation_residual(self, u: np.ndarray) -> float:
        """Largest multiplier violation as a length (see constraint3d.augmentation)."""
        return max((augmentation_violation(self._lam[nid], pen, self.penalty_stiffness)
                    for nid, pen in self._penetrations(u).items()), default=0.0)

    def update_augmented_multipliers(self, u: np.ndarray, omega: float = 1.0) -> Dict[str, float]:
        """Called by the solver on accepted iterates only, never from assemble()."""
        if not self.augmented_lagrange:
            return {"max_penetration": 0.0, "max_lambda_change": 0.0}
        return augment_multipliers(self._lam, self._penetrations(u), self.penalty_stiffness, omega)

    def capture_state(self) -> Dict[str, Any]:
        """Capture internal multiplier and freeze state for rollback/restart."""
        fan = self.frozen_active_nodes
        return {
            "_lam": {k: float(v) for k, v in self._lam.items()},
            "frozen_active_nodes": set(fan) if fan is not None else None,
        }

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore internal multiplier and freeze state."""
        if not isinstance(state, dict):
            return
        if state.get("_lam") is not None:
            self._lam = {k: float(v) for k, v in state["_lam"].items()}
        if "frozen_active_nodes" in state:
            fan = state["frozen_active_nodes"]
            self.frozen_active_nodes = set(fan) if fan is not None else None

