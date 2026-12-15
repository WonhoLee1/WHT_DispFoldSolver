"""
dual_mortar_clipping3d.py
=========================
Stage B Sutherland-Hodgman Polygon Clipping and Dual Mortar integration
for non-matching (dissimilar mesh density) 3D contact surfaces.

Theoretical Foundations:
1. Facet overlap and quadrature: contact/mortar_kernel3d.py (shared by all mortar classes).
2. Wohlmuth Bi-Orthogonal Dual Basis (Psi_i):
   - Local diagonal metric condensation D_f = diag(M_f 1), A_f = D_f M_f^-1.
   - Exact satisfaction of the contact patch test on non-conforming, non-matching meshes.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import scipy.sparse as sp

from dispsolver.constraint3d.surface_contact3d_s2s import (
    _quad4_shape_functions,
    _quad4_normal,
)
from dispsolver.contact.nodal_output import NodalContactOutput
from dispsolver.constraint3d.surface_tie3d import _project_point_to_quad4
from dispsolver.constraint3d.augmentation import (
    augment_multipliers, augmentation_violation, mean_face_edge_length, resolve_augmentation_tolerance)
from dispsolver.contact.mortar_kernel3d import dual_transformation, facet_overlaps


class DualMortarClippedContactConstraint3D:
    """Stage B Dual-Mortar Surface-to-Surface Contact with Sutherland-Hodgman Polygon Clipping.

    Supports arbitrary non-matching (coarse-on-fine, non-conforming) meshes
    with exact patch test consistency and symmetric diagonal static condensation.
    """

    def __init__(
        self,
        slave_faces: List[Tuple[int, int, int, int]],
        master_faces: List[Tuple[int, int, int, int]],
        nid_to_idx: Dict[int, int],
        coords: np.ndarray,
        penalty_stiffness: float = 1.0e8,
        position_tolerance: float = 2.0,
        augmented_lagrange: bool = False,
        mortar_type: str = "DUAL",
        name: str = "DUAL_MORTAR_CLIPPED_3D",
        master_interior: Optional[Dict[tuple, np.ndarray]] = None,
        augmentation_tolerance: Optional[float] = None,
    ):
        self.master_interior = dict(master_interior or {})
        self.slave_faces = list(slave_faces)
        self.master_faces = list(master_faces)
        if any(len(f) != 4 for f in self.slave_faces + self.master_faces):
            raise NotImplementedError(f"{name}: mortar contact supports four-node facets only (hexahedral elements)")
        self.nid_to_idx = nid_to_idx
        self.coords = coords
        self.k_contact = float(penalty_stiffness)
        self.position_tolerance = float(position_tolerance)
        self.augmented_lagrange = bool(augmented_lagrange)
        self.allowed_penetration: Dict[int, float] = {}
        self.frozen_active_nodes: Optional[set] = None
        if self.augmented_lagrange and augmentation_tolerance is None:
            augmentation_tolerance = resolve_augmentation_tolerance(
                mean_face_edge_length(self.master_faces, self.coords, nid_to_idx),
                surface_to_surface=True, finite_sliding=False)
        self.augmentation_tolerance = augmentation_tolerance
        self.mortar_type = str(mortar_type).upper()
        self.name = name

        # Clipped segments (fixed: small sliding), then per slave face the basis Psi = A_f N
        # and D_f = int Psi over the covered part of the face:
        #    - DUAL:     Wohlmuth bi-orthogonal dual basis: A_f = diag(D_f) @ inv(M_f)
        #    - STANDARD: Standard primal shape functions:   A_f = I_{4x4}
        self.segments: List[Dict[str, Any]] = []
        self._build_clipped_pairs()
        self._A_f: Dict[int, np.ndarray] = {}
        self.D_global: Dict[int, float] = {}
        self._build_mortar_basis()

        all_slave_nids = sorted(set(nid for face in self.slave_faces for nid in face))
        self._lam: Dict[int, float] = {nid: 0.0 for nid in all_slave_nids}
        self._collect_quadrature()

    def _build_mortar_basis(self) -> None:
        facet_mass = np.zeros((len(self.slave_faces), 4, 4))
        for seg in self.segments:
            for qp in seg["quad_points"]:
                N = np.array(_quad4_shape_functions(qp["xi_s"], qp["eta_s"]))
                facet_mass[seg["slave_face_idx"]] += qp["w"] * np.outer(N, N)
        A, D = dual_transformation(facet_mass)
        if self.mortar_type == "STANDARD":
            A = np.tile(np.eye(4), (len(facet_mass), 1, 1))
        self._A_f = dict(enumerate(A))
        for face, D_f in zip(self.slave_faces, D):
            for nid, d in zip(face, D_f):
                self.D_global[nid] = self.D_global.get(nid, 0.0) + float(d)

    def _build_clipped_pairs(self) -> None:
        x = np.asarray(self.coords, dtype=np.float64)
        overlaps = facet_overlaps(
            [[self.nid_to_idx[n] for n in f] for f in self.slave_faces],
            [[self.nid_to_idx[n] for n in f] for f in self.master_faces],
            x, search_distance=np.inf, max_normal_cosine=None)
        starts = np.searchsorted(overlaps.q_pair, np.arange(len(overlaps.pairs) + 1))
        for p, (sf_idx, mf_idx) in enumerate(overlaps.pairs):
            m_face = self.master_faces[mf_idx]
            sq = x[[self.nid_to_idx[n] for n in self.slave_faces[sf_idx]]]
            mq = x[[self.nid_to_idx[n] for n in m_face]]
            n_center = _quad4_normal(*sq, 0.0, 0.0)

            # Contact normal: away from the master body when it is known, else toward the
            # side the slave face starts on (an initial overclosure then reads as open).
            n_m = _quad4_normal(*mq, 0.0, 0.0)
            interior = self.master_interior.get(tuple(m_face))
            side = mq.mean(axis=0) - interior if interior is not None else sq.mean(axis=0) - mq.mean(axis=0)
            sign = 1.0 if float(np.dot(side, n_m)) >= 0.0 else -1.0

            quad_points = []
            for q in range(starts[p], starts[p + 1]):
                xi_s, eta_s = (float(v) for v in overlaps.q_natural[q])
                xs_qp = np.array(_quad4_shape_functions(xi_s, eta_s)) @ sq
                xi_m, eta_m, _, _ = _project_point_to_quad4(xs_qp, *mq)
                quad_points.append({
                    # plane area -> area on the (possibly warped) facet
                    "w": float(overlaps.q_weight[q] / np.dot(_quad4_normal(*sq, xi_s, eta_s), n_center)),
                    "xi_s": xi_s, "eta_s": eta_s,
                    "xi_m": xi_m, "eta_m": eta_m,
                    "sign": sign,
                    "n": sign * _quad4_normal(*mq, xi_m, eta_m),
                })
            self.segments.append({"slave_face_idx": int(sf_idx), "master_face": m_face, "quad_points": quad_points})

    def bind_solver(self, solver: Any, dt: float = 1.0) -> None:
        """Small sliding: the contact plane rotates with the master surface
        under NLGEOM (Abaqus); without NLGEOM it stays in the reference
        configuration. This class used the reference normal in both cases,
        so a large rigid rotation of the contact pair was not objective."""
        self.mode = "small" if bool(getattr(solver, "nlgeom", True)) else "linear"

    def _collect_quadrature(self) -> None:
        """Arrays over all quadrature points q; everything here is fixed by the reference configuration."""
        points = [(seg, qp) for seg in self.segments for qp in seg["quad_points"]]
        n_q = len(points)
        self._slave_nids = sorted(self.D_global)
        row = {nid: i for i, nid in enumerate(self._slave_nids)}
        self._D = np.array([self.D_global[nid] for nid in self._slave_nids])
        faces = [self.slave_faces[seg["slave_face_idx"]] for seg, _ in points]
        # x_slave - x_master = sum_a N_qa x_a over the four slave and the four master nodes
        self._q_nodes = np.array([[self.nid_to_idx[n] for n in (*face, *seg["master_face"])]
                                  for face, (seg, _) in zip(faces, points)], dtype=np.int64).reshape(n_q, 8)
        Ns = np.array([_quad4_shape_functions(qp["xi_s"], qp["eta_s"]) for _, qp in points]).reshape(n_q, 4)
        Nm = np.array([_quad4_shape_functions(qp["xi_m"], qp["eta_m"]) for _, qp in points]).reshape(n_q, 4)
        self._q_N = np.hstack([Ns, -Nm])
        xi, eta = np.array([(qp["xi_m"], qp["eta_m"]) for _, qp in points]).reshape(n_q, 2).T
        self._q_dN = 0.25 * np.stack([
            np.stack([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)], axis=1),
            np.stack([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi], axis=1)])
        self._q_sign = np.array([qp["sign"] for _, qp in points])
        self._q_n0 = np.array([qp["n"] for _, qp in points]).reshape(n_q, 3)
        # sum_q weight * Psi_a(q) (.)_q per slave node a
        weighted_psi = np.array([qp["w"] * (self._A_f[seg["slave_face_idx"]] @ N)
                                 for (seg, qp), N in zip(points, Ns)]).reshape(n_q, 4)
        self._integrate = sp.csr_matrix(
            (weighted_psi.ravel(), (np.array([row[n] for face in faces for n in face], dtype=np.int64),
                                    np.repeat(np.arange(n_q), 4))), shape=(len(self._slave_nids), n_q))

    def _positions(self, u: np.ndarray) -> np.ndarray:
        """Current positions (q, 4 slave + 4 master nodes, 3); u may carry further DOFs behind the solid nodes."""
        return np.asarray(self.coords, dtype=float)[self._q_nodes] + np.asarray(u)[
            3 * self._q_nodes[:, :, None] + np.arange(3)]

    def _quadrature_state(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Penetration (q), contact normal (q, 3) and its derivative (q, i, master node, j).

        Under NLGEOM the normal is that of the current master facet; without it the contact
        plane stays in the reference configuration and the derivative is None."""
        x = self._positions(u)
        n, dn = self._q_n0, None
        if getattr(self, "mode", "linear") == "small":
            t_xi, t_eta = np.einsum("dqb,qbi->dqi", self._q_dN, x[:, 4:])
            m = np.cross(t_xi, t_eta)
            length = np.linalg.norm(m, axis=1)
            n = self._q_sign[:, None] * m / length[:, None]
            # dm = v_b x dx_b with v_b = dN_b/deta t_xi - dN_b/dxi t_eta, then dn = (I - n n^T) dm / |m|
            v = self._q_dN[1][:, :, None] * t_xi[:, None] - self._q_dN[0][:, :, None] * t_eta[:, None]
            dm = np.cross(v[:, :, None, :], np.eye(3)[None, None])  # (q, b, j, i)
            dm -= np.einsum("qbjk,qk,qi->qbji", dm, n, n)
            dn = np.einsum("qbji,q->qibj", dm, self._q_sign / length)
        penetration = -np.einsum("qa,qai,qi->q", self._q_N, x, n)
        return penetration, n, dn

    def _compute_g_tilde(self, u: np.ndarray) -> Dict[int, float]:
        """Penetration beyond the allowed one."""
        return {nid: g - self.allowed_penetration.get(nid, 0.0) for nid, g in self.penetration(u).items()}

    def set_allowed_penetration(self, values: Dict[int, float]) -> None:
        """Penetration tolerated per slave node (*CONTACT INTERFERENCE); absent nodes: 0."""
        self.allowed_penetration = dict(values)

    def penetration(self, u: np.ndarray) -> Dict[int, float]:
        """Weighted penetration per slave node."""
        num = self._integrate @ self._quadrature_state(u)[0]
        return {nid: float(g / D) if D != 0.0 else 0.0 for nid, g, D in zip(self._slave_nids, num, self._D)}

    def _pressures(self, g_tilde: Dict[int, float]) -> Dict[int, float]:
        """Nodal pressure; a node frozen by the solver's chatter control stays closed, also in tension."""
        frozen = self.frozen_active_nodes or ()
        p = {nid: self._lam[nid] + self.k_contact * g for nid, g in g_tilde.items()}
        return {nid: v if nid in frozen else max(0.0, v) for nid, v in p.items()}

    def nodal_output(self, u: np.ndarray) -> NodalContactOutput:
        """Contact state per slave node (contact.nodal_output)."""
        p, g = self._pressures(self._compute_g_tilde(u)), self.penetration(u)
        ids = np.array(self._slave_nids)
        return NodalContactOutput(ids, np.array([p[n] for n in self._slave_nids]),
                                  np.where(self._D != 0.0, [-g[n] for n in self._slave_nids], np.nan),
                                  np.zeros(len(ids), dtype=bool), np.zeros((len(ids), 2)))

    def get_active_set(self, u: np.ndarray) -> frozenset:
        """Closed slave nodes: tells the solver when a contact status changes."""
        p = self._pressures(self._compute_g_tilde(u))
        return frozenset(nid for nid, v in p.items() if v > 0.0).union(self.frozen_active_nodes or ())

    def assemble(self, u: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
        n_dof = len(u)
        g_tilde = self._compute_g_tilde(u)
        p = self._pressures(g_tilde)

        max_penetration = 0.0
        n_active = 0
        total_normal_force = 0.0
        for nid, pi in p.items():
            if pi > 0.0:
                n_active += 1
                total_normal_force += pi * self.D_global[nid]
                if g_tilde[nid] > max_penetration:
                    max_penetration = g_tilde[nid]

        _, n, dn = self._quadrature_state(u)
        n_q = len(n)
        pressure = np.array([p[nid] for nid in self._slave_nids])
        lam_q = self._integrate.T @ pressure  # quadrature weight included
        dofs = 3 * self._q_nodes[:, :, None] + np.arange(3)
        columns = np.repeat(np.arange(n_q), 24)
        f_contact = np.zeros(n_dof)
        np.add.at(f_contact, dofs, -np.einsum("qa,qi,q->qai", self._q_N, n, lam_q))

        # d(force) = -N_a (n dlam + lam dn);  dlam = integrate^T (k / D) integrate d(penetration)
        N_n = sp.csr_matrix((np.einsum("qa,qi->qai", self._q_N, n).ravel(), (dofs.ravel(), columns)),
                            shape=(n_dof, n_q))
        d_penetration = -N_n.T
        if dn is not None:
            x = self._positions(u)
            r_dn = np.einsum("qa,qai,qibj->qbj", self._q_N, x, dn)
            d_penetration = d_penetration - sp.csr_matrix(
                (r_dn.ravel(), (np.repeat(np.arange(n_q), 12), dofs[:, 4:].ravel())), shape=(n_q, n_dof))
        active = (pressure != 0.0) & (self._D != 0.0)
        slope = np.zeros(len(pressure))
        slope[active] = self.k_contact / self._D[active]
        K = -(N_n @ (self._integrate.T @ (sp.diags(slope) @ (self._integrate @ d_penetration)))).tocoo()
        rows, cols, data = [K.row], [K.col], [K.data]
        if dn is not None:
            loaded = np.flatnonzero(lam_q)
            block = -np.einsum("qa,q,qibj->qaibj", self._q_N[loaded], lam_q[loaded], dn[loaded])
            shape = block.shape
            rows.append(np.broadcast_to(dofs[loaded][:, :, :, None, None], shape).ravel())
            cols.append(np.broadcast_to(dofs[loaded][:, None, None, 4:, :], shape).ravel())
            data.append(block.ravel())

        stats = {
            "max_penetration": float(max_penetration),
            "n_active": float(n_active),
            "total_normal_force": float(total_normal_force),
            "n_clipped_segments": float(len(self.segments)),
        }
        return f_contact, (np.concatenate(rows).astype(np.int32), np.concatenate(cols).astype(np.int32), np.concatenate(data)), stats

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
        """Capture internal multiplier and freeze state for rollback/restart."""
        fan = self.frozen_active_nodes
        return {
            "_lam": {k: float(v) for k, v in self._lam.items()},
            "allowed_penetration": dict(self.allowed_penetration),
            "frozen_active_nodes": set(fan) if fan is not None else None,
        }

    def restore_state(self, state: Dict[str, Any]) -> None:
        """Restore internal multiplier and freeze state."""
        if not isinstance(state, dict):
            return
        if state.get("_lam") is not None:
            self._lam = {k: float(v) for k, v in state["_lam"].items()}
        self.allowed_penetration = dict(state.get("allowed_penetration", {}))  # absent in older restart files
        if "frozen_active_nodes" in state:
            fan = state["frozen_active_nodes"]
            self.frozen_active_nodes = set(fan) if fan is not None else None

