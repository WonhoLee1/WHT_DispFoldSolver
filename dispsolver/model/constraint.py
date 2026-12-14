"""Constraint definitions for commercial CAE model hierarchy (Abaqus parity).

Provides:
- RigidBody: Reference Point (RP) based kinematic rigid body constraint.
- Tie: Surface-to-surface or node-to-surface tie constraint.
- Coupling: KinematicCoupling (RBE2) and DistributingCoupling (RBE3).
- MPC: Multi-Point Constraint (PIN, BEAM, LINK, EQUATION).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union, List, Dict, Any, Sequence, Tuple
import numpy as np


@dataclass
class Constraint:
    """Base class for all constraints in CAE model hierarchy."""
    name: str


@dataclass
class AssemblableConstraint(Constraint):
    """Base class for constraints that assemble stiffness and forces directly (Interface Segregation)."""
    def assemble(self, u_vec: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], bool]:
        """Compute the internal force vector, stiffness matrix (COO format), and error flag."""
        raise NotImplementedError("assemble must be implemented by subclasses.")
        
    def reproject_deformed(self, u_vec: np.ndarray) -> None:
        """Optional hook to update internal geometric state using deformed coordinates."""
        pass


@dataclass
class RigidBody(Constraint):
    """Rigid body constraint (*RIGID BODY in Abaqus).
    
    Couples an entire set of nodes/elements to a Reference Point (RP).
    The motion of all slaved nodes is governed purely by the rigid translation
    and rotation of the RP:
        u_s = u_RP + theta_RP x (X_s - X_RP)
    """
    ref_point: Union[str, int, Sequence[float], Any]  # Node ID, RP set name, coords, or GeneralSet
    tie_nodes: Optional[Union[str, Any]] = None       # Slaved node set name or GeneralSet
    pin_nodes: Optional[Union[str, Any]] = None       # Pin node set (translational coupling only)
    body_elements: Optional[Union[str, Any]] = None   # Elements belonging to rigid body
    is_analytic: bool = False

    # Solver side: the slaves are ELIMINATED exactly (solver/elimination.py), never penalised:
    #   u_s = u_RP + (R(theta_RP) - I) (X_s - X_RP)      R = exp([theta]x) with NLGEOM, theta x r without
    # so a slave reaction lands on the reference node (RF, CM at the RP).
    supports_dof_map = True  # indexes global DOFs through DofMap
    _rp_idx: Optional[int] = field(default=None, repr=False)
    _slave_indices: Optional[np.ndarray] = field(default=None, repr=False)
    _tie_indices: Optional[np.ndarray] = field(default=None, repr=False)
    _coords: Optional[np.ndarray] = field(default=None, repr=False)
    _dim: int = field(default=3, repr=False)
    _dof_map: Any = field(default=None, repr=False)
    _nlgeom: bool = field(default=False, repr=False)
    _bind_error: Optional[Exception] = field(default=None, repr=False)

    def bind(self, nid_to_idx: dict, global_nsets: dict, node_local_to_global: dict, dim: int,
             global_elsets: dict = None, elem_conn_0based: np.ndarray = None, sys: Any = None,
             coords: Optional[np.ndarray] = None, dof_map: Any = None) -> bool:
        """Resolve the reference node and the slave nodes through ``model.regions``.

        A reference that does not resolve raises RegionError (the assembler reports it). Every
        other refusal is kept in ``_bind_error`` and raised by ``elimination`` at the first solve,
        because the assembler swallows any other exception raised here as "references do not
        resolve", which would hide the real reason."""
        from types import SimpleNamespace
        from dispsolver.model.regions import describe, make_view, resolve_elem_region, resolve_node_region, resolve_single_node
        if sys is None:
            sys = make_view(nid_to_idx, global_nsets, node_local_to_global, global_elsets)
        view = SimpleNamespace(**vars(sys))
        view.elem_conn_0based = elem_conn_0based if elem_conn_0based is not None else np.zeros((0, 0), dtype=np.int64)
        w = describe(self, f"constraint {self.name}")
        self._bind_error = None
        if self.ref_point is None or (isinstance(self.ref_point, str) and not self.ref_point.strip()):
            self._bind_error = ValueError(f"{w}: a rigid body needs a reference node (REF NODE)")
            return True
        if not isinstance(self.ref_point, (str, int, np.integer)):
            self._bind_error = NotImplementedError(
                f"{w}: the reference point must be a node number or a one-node set name, got {self.ref_point!r}")
            return True
        ref_str = str(self.ref_point).strip()
        rp_idx = resolve_single_node(view, ref_str, what=f"{w} reference node")
        self._rp_idx = rp_idx
        self._dim = int(dim)
        self._dof_map = dof_map
        self._coords = None if coords is None else np.asarray(coords, dtype=np.float64)[:, :dim].copy()
        self._slave_indices = np.zeros(0, dtype=np.int64)
        self._tie_indices = np.zeros(0, dtype=np.int64)

        for label, region in (("TIE NSET", self.tie_nodes), ("PIN NSET", self.pin_nodes), ("ELSET", self.body_elements)):
            if region is not None and not isinstance(region, str):
                self._bind_error = NotImplementedError(
                    f"{w}: {label} must be given as a set name, got {type(region).__name__}")
                return True
        tie, pin, elem_nodes = [], [], []
        if self.tie_nodes is not None:
            tie = resolve_node_region(view, self.tie_nodes, what=f"{w} TIE NSET").ravel().tolist()
        if self.pin_nodes is not None:
            pin = resolve_node_region(view, self.pin_nodes, what=f"{w} PIN NSET").ravel().tolist()
        if self.body_elements is not None:
            conn = np.asarray(view.elem_conn_0based)
            eidx = resolve_elem_region(view, self.body_elements, what=f"{w} ELSET")
            nodes = np.unique(conn[eidx].ravel()) if len(eidx) else np.zeros(0, dtype=np.int64)
            elem_nodes = [int(n) for n in nodes if n >= 0]
        slaves = sorted({int(n) for n in tie + pin + elem_nodes} - {rp_idx})
        self._slave_indices = np.asarray(slaves, dtype=np.int64)
        self._tie_indices = np.asarray(sorted({int(n) for n in tie + elem_nodes} - {rp_idx}), dtype=np.int64)
        return True

    def bind_solver(self, solver: Any, dt: float = 0.0) -> None:
        """Synchronize geometric nonlinearity mode from the host solver."""
        self._nlgeom = bool(getattr(solver, "nlgeom", False))

    def _gdof(self, node_idx: int, label: int) -> int:
        if self._dof_map is not None:
            return int(self._dof_map.global_dof(node_idx, label, strict=False))
        return int(node_idx) * self._dim + (label - 1) if 1 <= label <= self._dim else -1

    def _rp_dofs(self) -> Tuple[List[int], List[int]]:
        """Global DOFs of the reference node: (translations, rotations)."""
        rot_labels = (6,) if self._dim == 2 else (4, 5, 6)
        return ([self._gdof(self._rp_idx, d) for d in range(1, self._dim + 1)],
                [self._gdof(self._rp_idx, d) for d in rot_labels])

    def stiffened_dofs(self) -> List[int]:
        """The reference node's DOFs: the condensed tangent stiffens all of them (see ``rotation_levers``)."""
        if self._rp_idx is None:
            return []
        t, r = self._rp_dofs()
        return [d for d in t + r if d >= 0]

    def rotation_levers(self) -> List[tuple]:
        """``(global rotational DOF, lever arm)`` pairs for the moment scale of the convergence test."""
        if self._rp_idx is None or self._coords is None or self._slave_indices is None or not len(self._slave_indices):
            return []
        lever = float(np.max(np.linalg.norm(self._coords[self._slave_indices] - self._coords[self._rp_idx], axis=1)))
        return [(d, lever) for d in self._rp_dofs()[1] if d >= 0]

    def assemble(self, u_vec: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], bool]:
        """No force and no stiffness of its own: the constraint is enforced by elimination, not by a penalty."""
        return (np.zeros(len(u_vec), dtype=np.float64),
                (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)), False)

    def elimination(self, u_vec: np.ndarray):
        """``EliminationTerms`` of the slave translations at ``u_vec`` (see solver/elimination.py)."""
        import scipy.sparse as sp
        from dispsolver.solver.elimination import EliminationTerms
        from dispsolver.solver.rigid_motion import _E, rotation_2d, rotation_3d_derivatives

        if self._bind_error is not None:
            raise self._bind_error
        if self._rp_idx is None:
            raise RuntimeError(f"rigid body {self.name!r} was not bound to a model")
        if self.is_analytic:
            raise NotImplementedError(
                f"rigid body {self.name!r}: ANALYTICAL SURFACE bodies are not implemented; give ELSET, TIE NSET or PIN NSET")
        if not len(self._slave_indices):
            raise NotImplementedError(
                f"rigid body {self.name!r} has no slave nodes (ELSET / TIE NSET / PIN NSET resolve to nothing); "
                f"a body defined only by an analytical surface is not implemented")
        if self._coords is None:
            raise RuntimeError(f"rigid body {self.name!r} was bound without coordinates")
        dim = self._dim
        t_dofs, r_dofs = self._rp_dofs()
        if min(t_dofs + r_dofs) < 0:
            raise NotImplementedError(
                f"rigid body {self.name!r}: reference node has no rotational degrees of freedom in this model")
        if self._dof_map is not None:
            rot = (4, 5, 6) if dim == 3 else (6,)
            bad = [int(n) for n in self._tie_indices if any(self._gdof(int(n), lab) >= 0 for lab in rot)]
            if bad:
                raise NotImplementedError(
                    f"rigid body {self.name!r}: TIE NSET / ELSET nodes carrying rotational DOFs (shell/beam nodes, "
                    f"or reference nodes of other constraints) are not implemented; use PIN NSET for their translations")

        n = len(u_vec)
        slaves = self._slave_indices
        m = dim * len(slaves)
        slave_dofs = np.array([self._gdof(int(s), d) for s in slaves for d in range(1, dim + 1)], dtype=np.int64)
        r = self._coords[slaves] - self._coords[self._rp_idx]                      # (ns, dim) lever arms
        u_rp = np.asarray(u_vec)[t_dofs]
        theta = np.asarray(u_vec)[r_dofs]
        nl = bool(self._nlgeom)
        ns = len(slaves)
        rows, cols, vals = [], [], []

        def _put(row_block: np.ndarray, col: int, comp_vals: np.ndarray) -> None:
            rows.extend(row_block.tolist())
            cols.extend([col] * len(row_block))
            vals.extend(comp_vals.tolist())

        row_of = lambda k: np.arange(ns) * dim + k                                 # rows of component k of every slave
        for k in range(dim):                                                       # d u_s,k / d u_RP,k = 1
            _put(row_of(k), t_dofs[k], np.ones(ns))

        if dim == 2:
            th = float(theta[0])
            if nl:
                R = rotation_2d(th)
                c, s = np.cos(th), np.sin(th)
                dR = np.array([[-s, -c], [c, -s]])
                values = u_rp[None, :] + r @ (R - np.eye(2)).T
                d_theta = r @ dR.T                                                 # (ns, 2): d u_s / d theta
            else:
                values = u_rp[None, :] + th * np.stack([-r[:, 1], r[:, 0]], axis=1)
                d_theta = np.stack([-r[:, 1], r[:, 0]], axis=1)
            for k in range(2):
                _put(row_of(k), r_dofs[0], d_theta[:, k])
            curvature = None
            if nl:
                R_, r_ = R, r

                def curvature(f_slave: np.ndarray, _R=R_, _r=r_) -> sp.spmatrix:
                    f = np.asarray(f_slave).reshape(-1, 2)
                    val = -float(np.einsum("sk,sk->", f, _r @ _R.T))               # sum f . d2g/dth2, d2g/dth2 = -R r
                    return sp.csr_matrix(([val], ([r_dofs[0]], [r_dofs[0]])), shape=(n, n))
        else:
            if nl:
                R, dR, d2R = rotation_3d_derivatives(theta)
            else:                                                                  # small rotation: R - I = [theta]x
                dR = _E
                R = np.eye(3) + np.tensordot(theta, _E, axes=(0, 0))
            values = u_rp[None, :] + r @ (R - np.eye(3)).T
            for j in range(3):
                d_col = r @ dR[j].T                                                # (ns, 3): d u_s / d theta_j
                for k in range(3):
                    _put(row_of(k), r_dofs[j], d_col[:, k])
            curvature = None
            if nl:
                def curvature(f_slave: np.ndarray, _d2R=d2R, _r=r) -> sp.spmatrix:
                    f = np.asarray(f_slave).reshape(-1, 3)
                    Q = f.T @ _r                                                   # sum_s f_s r_s^T
                    H = np.einsum("ijab,ab->ij", _d2R, Q)
                    rr, cc = np.meshgrid(r_dofs, r_dofs, indexing="ij")
                    return sp.csr_matrix((H.ravel(), (rr.ravel(), cc.ravel())), shape=(n, n))

        jac = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
        return EliminationTerms(slave_dofs=slave_dofs, values=np.asarray(values).reshape(-1), jac=jac,
                                curvature=curvature)

    def get_slave_node_ids(self, model: Any = None) -> List[int]:
        """Resolve slaved node IDs from tie_nodes, pin_nodes, or body_elements."""
        nodes: List[int] = []
        if self.tie_nodes is not None:
            if hasattr(self.tie_nodes, "get_nodes"):
                nodes.extend(self.tie_nodes.get_nodes(include_elements=True))
            elif isinstance(self.tie_nodes, (list, tuple, np.ndarray, set)):
                nodes.extend(list(self.tie_nodes))
            elif isinstance(self.tie_nodes, str) and model is not None:
                # Try finding set in model/assembly
                s = model.get_set(self.tie_nodes) if hasattr(model, "get_set") else None
                if s is not None and hasattr(s, "get_nodes"):
                    nodes.extend(s.get_nodes(include_elements=True))
        if self.pin_nodes is not None:
            if hasattr(self.pin_nodes, "get_nodes"):
                nodes.extend(self.pin_nodes.get_nodes(include_elements=True))
            elif isinstance(self.pin_nodes, (list, tuple, np.ndarray, set)):
                nodes.extend(list(self.pin_nodes))
        if self.body_elements is not None:
            if hasattr(self.body_elements, "get_nodes"):
                nodes.extend(self.body_elements.get_nodes(include_elements=True))
            elif isinstance(self.body_elements, (list, tuple, np.ndarray, set)):
                nodes.extend(list(self.body_elements))
            elif isinstance(self.body_elements, str) and model is not None:
                s = model.get_set(self.body_elements) if hasattr(model, "get_set") else None
                if s is not None and hasattr(s, "get_nodes"):
                    nodes.extend(s.get_nodes(include_elements=True))
        return sorted(list(set(int(n) for n in nodes)))


@dataclass
class Tie(Constraint):
    """Surface-to-surface or node-to-surface tie constraint (*TIE in Abaqus).
    
    Fuses two surfaces/sets together so that relative displacement is zero.
    Follows modern Abaqus/CAE standard terminology: 'main' and 'secondary'
    (with full backward compatibility for legacy 'master' and 'slave').

    The secondary nodes are ELIMINATED exactly (solver/elimination.py): u_s = W u_m with the weights of
    contact/tie_weights.py, fixed for the whole analysis. ``bind`` moves the tied nodes to X_s = W X_m
    (ADJUST=YES, the Abaqus default): strain free, because it happens before the elements see the mesh, and
    the condition for fixed weights to follow a finite rotation. Solid elements with linear facets only: no
    rotational DOFs and no thickness, so NO ROTATION / NO THICKNESS change nothing.
    """
    main: Optional[Union[str, Any]] = None
    secondary: Optional[Union[str, Any]] = None
    master: Optional[Union[str, Any]] = None
    slave: Optional[Union[str, Any]] = None
    position_tolerance: Optional[float] = None
    adjust: bool = True
    tie_rotations: bool = True
    constraint_enforcement: str = "SURFACE_TO_SURFACE"  # "NODE_TO_SURFACE" or "SURFACE_TO_SURFACE"
    tied_nset: Optional[str] = None                      # ties these secondary nodes whatever their distance

    supports_dof_map = True  # indexes global DOFs through DofMap
    _slave_dofs: Optional[np.ndarray] = field(default=None, repr=False)
    _jac: Any = field(default=None, repr=False)
    _bind_error: Optional[Exception] = field(default=None, repr=False)

    def __post_init__(self):
        if self.main is None and self.master is not None:
            self.main = self.master
        elif self.master is None and self.main is not None:
            self.master = self.main

        if self.secondary is None and self.slave is not None:
            self.secondary = self.slave
        elif self.slave is None and self.secondary is not None:
            self.slave = self.secondary

        if self.main is None or self.secondary is None:
            raise ValueError("Tie constraint requires both 'main' (or 'master') and 'secondary' (or 'slave').")
        self.constraint_enforcement = str(self.constraint_enforcement).upper().replace(" ", "_")
        if self.constraint_enforcement not in ("SURFACE_TO_SURFACE", "NODE_TO_SURFACE"):
            raise ValueError(f"tie {self.name!r}: TYPE must be SURFACE TO SURFACE or NODE TO SURFACE, "
                             f"got {self.constraint_enforcement}")
        if self.position_tolerance is not None and self.tied_nset is not None:
            raise ValueError(f"tie {self.name!r}: POSITION TOLERANCE and TIED NSET are mutually exclusive")
        if self.position_tolerance is not None and not self.position_tolerance >= 0.0:
            raise ValueError(f"tie {self.name!r}: POSITION TOLERANCE must be a distance >= 0, got {self.position_tolerance}")

    # no force of its own: enforced by elimination, like the rigid body
    assemble = RigidBody.assemble

    def bind(self, nid_to_idx: dict, global_nsets: dict, node_local_to_global: dict, dim: int,
             global_elsets: dict = None, elem_conn_0based: np.ndarray = None, sys: Any = None,
             coords: Optional[np.ndarray] = None, dof_map: Any = None, model: Any = None) -> bool:
        """Compute the weights and, with ADJUST=YES, move the tied nodes IN PLACE in ``coords`` (the array the
        solver mesh is built from). Errors are raised by ``elimination``, as in RigidBody.bind."""
        from dispsolver.model.regions import RegionError
        self._bind_error = None
        try:
            self._bind_surfaces(sys, np.asarray(elem_conn_0based), coords, dof_map, model)
        except RegionError:
            raise
        except Exception as exc:
            self._bind_error = exc
        return True

    def _facets(self, region: Any, sys: Any, conn: np.ndarray, coords: np.ndarray, model: Any):
        """(facets as tuples of node indices with outward normals, axisymmetric?) of an element-based surface,
        or (None, False) when ``region`` is not one."""
        from dispsolver.loads.integration import (
            _2D_QUAD_EDGES, _2D_TRI_EDGES, _C3D4_FACES, _C3D6_FACES, _C3D8_FACES, _classify_element)
        from dispsolver.model.interaction import _part_surface_owner
        from dispsolver.model.step_plan import _surface_faces
        faces = _surface_faces(region, sys, model)
        if faces is None and "." not in str(region) and model is not None:
            owner = _part_surface_owner(region, model)                  # bare name of the only instance's surface
            faces = _surface_faces(f"{owner[0]}.{region}", sys, model) if owner else None
        if faces is None:
            return None, False
        tables = ({"CPE4": _2D_QUAD_EDGES, "CAX4": _2D_QUAD_EDGES, "CPE3": _2D_TRI_EDGES} if coords.shape[1] == 2
                  else {"C3D8": _C3D8_FACES, "C3D6": _C3D6_FACES, "C3D4": _C3D4_FACES})
        out, kinds = [], set()
        for gid, fid in faces:
            etype, nodes = sys.elem_types[gid - 1], conn[gid - 1]
            nodes = nodes[nodes >= 0]
            kind = _classify_element(etype, len(nodes))
            if kind not in tables:
                raise NotImplementedError(
                    f"tie {self.name!r}: surface {region!r} lies on {etype} elements; only solid elements with linear "
                    f"facets can be tied (a quadratic facet's mid-side nodes would stay untied)")
            facet = nodes[tables[kind][int(fid)]]
            t = coords[facet[1]] - coords[facet[0]]
            normal = np.array([t[1], -t[0]]) if len(t) == 2 else np.cross(t, coords[facet[2]] - coords[facet[0]])
            outward = np.dot(normal, coords[facet].mean(axis=0) - coords[nodes].mean(axis=0)) > 0.0
            out.append(tuple(int(n) for n in (facet if outward else facet[::-1])))
            kinds.add(kind)
        return out, "CAX4" in kinds

    def _bind_surfaces(self, sys: Any, conn: np.ndarray, coords: np.ndarray, dof_map: Any, model: Any) -> None:
        import warnings
        import scipy.sparse as sp
        from dispsolver.contact.tie_weights import tie_weights, typical_diagonal
        from dispsolver.model.regions import resolve_node_region
        w = f"tie {self.name!r}"
        main, axisymmetric = self._facets(self.main, sys, conn, coords, model)
        if main is None:
            raise NotImplementedError(f"{w}: the main surface {self.main!r} is not element-based (*SURFACE, TYPE=ELEMENT); "
                                      f"node-based main surfaces are not implemented")
        secondary, _ = self._facets(self.secondary, sys, conn, coords, model)
        candidates = (np.unique(np.concatenate(secondary)) if secondary is not None
                      else resolve_node_region(sys, self.secondary, what=f"{w} secondary surface"))
        if self.tied_nset is not None:
            chosen = np.unique(resolve_node_region(sys, self.tied_nset, what=f"{w} TIED NSET"))
            if not np.isin(chosen, candidates).all():
                raise ValueError(f"{w}: TIED NSET {self.tied_nset!r} holds nodes that are not on the secondary surface")
            candidates = chosen
        # nodes shared by the two surfaces are already connected: Abaqus drops them from the secondary surface
        candidates = np.setdiff1d(candidates, np.concatenate(main))
        if not len(candidates):
            raise ValueError(f"{w}: no secondary node to tie (all of them are shared with the main surface)")
        rotating = np.union1d(candidates, np.concatenate(main))
        if any(len(dof_map.active_labels(n)) > dof_map.dim for n in rotating):
            raise NotImplementedError(f"{w}: surface nodes with rotational DOFs are not implemented")
        tied, W, tolerance = tie_weights(
            secondary, main, candidates, coords, tolerance=self.position_tolerance, axisymmetric=axisymmetric,
            surface_to_surface=self.constraint_enforcement == "SURFACE_TO_SURFACE", tie_all=self.tied_nset is not None)
        if not tied.any():
            raise ValueError(f"{w}: no secondary node lies within the position tolerance {tolerance:.4g} of the main surface")
        slaves, free = candidates[tied], candidates[~tied]
        if len(free):
            label = {sys.nid_to_idx[g]: f"{inst}.{n}" for (inst, n), g in sys.node_local_to_global.items()}
            warnings.warn(f"{w}: {len(free)} of {len(candidates)} secondary nodes are outside the position tolerance "
                          f"{tolerance:.4g}: not tied, they stay free: " + ", ".join(label[i] for i in free[:20])
                          + (", ..." if len(free) > 20 else ""))
        offset = np.linalg.norm(W @ coords - coords[slaves], axis=1)
        if self.adjust:
            coords[slaves] = W @ coords
        elif offset.max() > 1e-6 * typical_diagonal(main, coords):
            raise NotImplementedError(
                f"{w}: ADJUST=NO with secondary nodes off the main surface (up to {offset.max():.4g}) needs an offset that "
                f"rotates with the main surface, which is not implemented: close the gap or use ADJUST=YES")
        dim = coords.shape[1]
        rows = W.tocoo()
        transl = dof_map.transl_dofs
        self._slave_dofs = transl[slaves].ravel()
        self._jac = sp.csr_matrix(
            (np.repeat(rows.data, dim),
             ((rows.row[:, None] * dim + np.arange(dim)).ravel(), transl[rows.col].ravel())),
            shape=(len(slaves) * dim, dof_map.num_dofs))

    def elimination(self, u_vec: np.ndarray):
        """``EliminationTerms`` of the tied nodes: u_s = W u_m (see solver/elimination.py)."""
        from dispsolver.solver.elimination import EliminationTerms
        if self._bind_error is not None:
            raise self._bind_error
        if self._jac is None:
            raise RuntimeError(f"tie {self.name!r} was not bound to a model")
        return EliminationTerms(slave_dofs=self._slave_dofs, values=self._jac @ np.asarray(u_vec), jac=self._jac, mean=True)


@dataclass
class Coupling(AssemblableConstraint):
    """Coupling constraint (*COUPLING in Abaqus).
    
    Couples a group of slave nodes to a Reference Point (RP).
    - KINEMATIC: All coupled nodes follow the RP as a rigid body (RBE2).
    - DISTRIBUTING: Coupled nodes follow the weighted average motion of the RP
      without artificial stiffening of the coupled surface (RBE3).
    """
    supports_dof_map = True  # indexes global DOFs through DofMap
    ref_point: Union[str, int, Sequence[float], Any] = None
    surface: Union[str, Any] = None  # Coupled surface/node set
    coupling_type: str = "KINEMATIC"  # "KINEMATIC" or "DISTRIBUTING"
    influence_radius: Optional[float] = None
    u1: bool = True
    u2: bool = True
    u3: bool = True
    ur1: bool = True
    ur2: bool = True
    ur3: bool = True
    weighting_method: str = "UNIFORM"  # "UNIFORM", "LINEAR", "QUADRATIC"
    penalty_stiffness: float = 1e7
    _rp_idx: Optional[int] = field(default=None, repr=False)
    _slave_indices: List[int] = field(default_factory=list, repr=False)
    _dim: int = field(default=2, repr=False)
    _bound: bool = field(default=False, repr=False)
    _dof_map: Any = field(default=None, repr=False)
    _rp_coords: Optional[np.ndarray] = field(default=None, repr=False)
    _slave_coords: Optional[np.ndarray] = field(default=None, repr=False)
    _rp_ur3_dof: int = field(default=-1, repr=False)
    _nlgeom: bool = field(default=False, repr=False)

    def bind(self, nid_to_idx: dict, global_nsets: dict, node_local_to_global: dict, dim: int,
             global_elsets: dict = None, elem_conn_0based: np.ndarray = None, sys: Any = None,
             coords: Optional[np.ndarray] = None, dof_map: Any = None) -> bool:
        """Resolve the reference node and the coupled node set through
        ``model.regions`` (the BC/load name rules). Raises RegionError for a
        reference that does not resolve or is ambiguous; returns False only
        when the coupled set is empty."""
        from dispsolver.model.regions import describe, make_view, resolve_node_region, resolve_single_node
        if sys is None:
            sys = make_view(nid_to_idx, global_nsets, node_local_to_global, global_elsets)
        w = describe(self, f"constraint {self.name}")
        ref_str = str(self.ref_point).strip() if self.ref_point is not None else ""
        if not ref_str:
            return False
        rp_idx = resolve_single_node(sys, ref_str, what=f"{w} reference node")

        slave_indices = []
        surf_str = str(self.surface).strip() if self.surface is not None else ""
        if surf_str:
            arr = resolve_node_region(sys, surf_str, what=f"{w} surface")
            for raw_id in np.asarray(arr).ravel().tolist():
                s_idx = int(raw_id)
                if s_idx != rp_idx and s_idx not in slave_indices:
                    slave_indices.append(s_idx)

        if len(slave_indices) == 0:
            self._bound = False
            return False

        self._rp_idx = rp_idx
        self._slave_indices = slave_indices
        self._dim = dim
        self._dof_map = dof_map
        if coords is not None:
            c_arr = np.asarray(coords, dtype=np.float64)
            self._rp_coords = c_arr[rp_idx, :dim].copy()
            self._slave_coords = c_arr[slave_indices, :dim].copy()
        else:
            self._rp_coords = None
            self._slave_coords = None
        if dof_map is not None and dim == 2 and self.uses_rp_rotation(dim):
            self._rp_ur3_dof = dof_map.global_dof(rp_idx, 6, strict=False)
        else:
            self._rp_ur3_dof = -1
        self._bound = True
        return True

    def uses_rp_rotation(self, dim: int) -> bool:
        """Whether the reference node needs its rotational DOF(s).

        2D: the rotation carries rigid-body motion to the coupled translations
        (kinematic) and the lever arm of an off-centroid reference node
        (distributing), whether or not DOF 6 is listed on the data line. 3D has
        no rotational kinematics yet; the labels are declared and held at zero.
        """
        if dim != 2:
            return True
        if str(self.coupling_type).upper() == "KINEMATIC":
            return bool(self.u1 or self.u2)
        return bool(self.u1 or self.u2 or self.ur3)

    def rotation_levers(self) -> List[tuple]:
        """``(global rotational DOF, lever arm)`` pairs for the moment scale."""
        if self._rp_ur3_dof < 0 or self._rp_coords is None or self._slave_coords is None:
            return []
        return [(int(self._rp_ur3_dof),
                 float(np.max(np.linalg.norm(self._slave_coords - self._rp_coords, axis=1))))]

    def _assemble_distributing_2d(self, u_vec: np.ndarray, k: float, add_eq, rows_l, cols_l, data_l) -> None:
        """RBE3 with a reference node anywhere relative to the coupled nodes.

        With xb the slave centroid, rho = xb - X_rp and r_i = X_i - xb:
            e_t = mean(u_s) - u_rp - (R(th) - I) rho        (translation)
            e_r = (S cos th - C sin th) / Ip                (fitted rotation - th)
        S = <r x u>, C = Ip + <r . u>, Ip = <|r|^2>; linearised when NLGEOM is off.
        """
        s_idx = self._slave_indices
        n_s = len(s_idx)
        sx = [self._gdof(i, 1) for i in s_idx]
        sy = [self._gdof(i, 2) for i in s_idx]
        rpx, rpy, th = self._gdof(self._rp_idx, 1), self._gdof(self._rp_idx, 2), int(self._rp_ur3_dof)
        nl = bool(self._nlgeom)
        theta = float(u_vec[th])
        c, s = (np.cos(theta), np.sin(theta)) if nl else (1.0, 0.0)
        xb = self._slave_coords.mean(axis=0)
        r = self._slave_coords - xb
        rho = xb - self._rp_coords
        w = 1.0 / n_s
        Ip = w * float(np.sum(r ** 2))
        ux, uy = u_vec[sx], u_vec[sy]
        q = np.array([c * rho[0] - s * rho[1], s * rho[0] + c * rho[1]])
        shift = q - rho if nl else theta * np.array([-rho[1], rho[0]])
        ex = float(ux.mean() - u_vec[rpx] - shift[0])
        ey = float(uy.mean() - u_vec[rpy] - shift[1])

        def _add(i: int, j: int, val: float) -> None:
            rows_l.append(i)
            cols_l.append(j)
            data_l.append(val)

        if self.u1:
            add_eq(sx + [rpx, th], [w] * n_s + [-1.0, float(q[1])], ex, k)
        if self.u2:
            add_eq(sy + [rpy, th], [w] * n_s + [-1.0, -float(q[0])], ey, k)
        if nl:
            _add(th, th, k * ((ex * q[0] if self.u1 else 0.0) + (ey * q[1] if self.u2 else 0.0)))

        size = float(np.max(np.ptp(np.vstack([self._slave_coords, self._rp_coords]), axis=0)))
        if Ip <= (1e-9 * size) ** 2:
            return
        px = c * r[:, 0] - s * r[:, 1]
        py = s * r[:, 0] + c * r[:, 1]
        S = w * float(r[:, 0] @ uy - r[:, 1] @ ux)
        C = Ip + w * float(r[:, 0] @ ux + r[:, 1] @ uy)
        er = (c * S - s * C) / Ip if nl else S / Ip - theta
        g_th = -(s * S + c * C) / Ip if nl else -1.0
        kr = k * Ip  # e_r is in radians: scale the penalty to a moment stiffness
        add_eq(sx + sy + [th], [*(-(w / Ip) * py), *((w / Ip) * px), g_th], er, kr)
        if nl:
            a = kr * er
            for i in range(n_s):
                for d, v in ((sx[i], -a * (w / Ip) * px[i]), (sy[i], -a * (w / Ip) * py[i])):
                    _add(d, th, v)
                    _add(th, d, v)
            _add(th, th, -a * er)

    def bind_solver(self, solver: Any, dt: float = 0.0) -> None:
        """Synchronize geometric nonlinearity mode from the host solver."""
        self._nlgeom = bool(getattr(solver, "nlgeom", False))

    def _gdof(self, node_idx: int, label: int) -> int:
        if self._dof_map is not None:
            return int(self._dof_map.global_dof(node_idx, label, strict=False))
        if 1 <= label <= self._dim:
            return int(node_idx) * self._dim + (label - 1)
        return -1

    def assemble(self, u_vec: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], bool]:
        """Penalty assembly of kinematic (RBE2) or distributing (RBE3) coupling."""
        n_dof = len(u_vec)
        f_c = np.zeros(n_dof, dtype=np.float64)
        if not getattr(self, "_bound", False) or not hasattr(self, "_rp_idx") or self._rp_idx is None:
            return f_c, (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)), False

        k = float(getattr(self, "penalty_stiffness", 1e7))
        dim = self._dim
        rp_idx = self._rp_idx
        slave_indices = self._slave_indices
        n_s = len(slave_indices)
        if n_s == 0:
            return f_c, (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)), False

        rows_l, cols_l, data_l = [], [], []

        def _add_linear_eq(dofs_eq: List[int], coeffs_eq: List[float], res_val: float, k_eq: float) -> None:
            for d_i, c_i in zip(dofs_eq, coeffs_eq):
                f_c[d_i] += k_eq * res_val * c_i
            for i, d_i in enumerate(dofs_eq):
                for j, d_j in enumerate(dofs_eq):
                    rows_l.append(d_i)
                    cols_l.append(d_j)
                    data_l.append(k_eq * coeffs_eq[i] * coeffs_eq[j])

        dof_flags = (self.u1, self.u2, self.u3)[:dim]

        if str(self.coupling_type).upper() == "KINEMATIC":
            has_2d_rot = (dim == 2 and self._rp_ur3_dof >= 0 and self._rp_coords is not None
                          and self._slave_coords is not None)
            if has_2d_rot:
                dof_th = int(self._rp_ur3_dof)
                theta = float(u_vec[dof_th])
                cos_t = float(np.cos(theta))
                sin_t = float(np.sin(theta))
                dof_rpx = self._gdof(rp_idx, 1)
                dof_rpy = self._gdof(rp_idx, 2)
                X_rp = self._rp_coords

                for loc_i, s_idx in enumerate(slave_indices):
                    dof_sx = self._gdof(s_idx, 1)
                    dof_sy = self._gdof(s_idx, 2)
                    if min(dof_rpx, dof_rpy, dof_sx, dof_sy) < 0 or max(dof_rpx, dof_rpy, dof_sx, dof_sy, dof_th) >= n_dof:
                        continue
                    rx = float(self._slave_coords[loc_i, 0] - X_rp[0])
                    ry = float(self._slave_coords[loc_i, 1] - X_rp[1])
                    if self._nlgeom:
                        rot_x = rx * cos_t - ry * sin_t
                        rot_y = rx * sin_t + ry * cos_t
                        ex = (float(u_vec[dof_sx]) - float(u_vec[dof_rpx])) - (rot_x - rx) if self.u1 else 0.0
                        ey = (float(u_vec[dof_sy]) - float(u_vec[dof_rpy])) - (rot_y - ry) if self.u2 else 0.0
                        # Partial derivatives of constraint residual e = (u_s - u_rp) - (R(theta) - I)r
                        # d(rot_x)/dtheta = -rot_y -> -d(rot_x)/dtheta = +rot_y
                        # d(rot_y)/dtheta = +rot_x -> -d(rot_y)/dtheta = -rot_x
                        if self.u1:
                            _add_linear_eq([dof_sx, dof_rpx, dof_th], [1.0, -1.0, rot_y], ex, k)
                            rows_l.append(dof_th)
                            cols_l.append(dof_th)
                            data_l.append(k * ex * rot_x)
                        if self.u2:
                            _add_linear_eq([dof_sy, dof_rpy, dof_th], [1.0, -1.0, -rot_x], ey, k)
                            rows_l.append(dof_th)
                            cols_l.append(dof_th)
                            data_l.append(k * ey * rot_y)
                    else:
                        ex = (float(u_vec[dof_sx]) - float(u_vec[dof_rpx])) + ry * theta if self.u1 else 0.0
                        ey = (float(u_vec[dof_sy]) - float(u_vec[dof_rpy])) - rx * theta if self.u2 else 0.0
                        if self.u1:
                            _add_linear_eq([dof_sx, dof_rpx, dof_th], [1.0, -1.0, ry], ex, k)
                        if self.u2:
                            _add_linear_eq([dof_sy, dof_rpy, dof_th], [1.0, -1.0, -rx], ey, k)
            else:
                for s_idx in slave_indices:
                    for d in range(dim):
                        if not dof_flags[d]:
                            continue
                        dof_rp = self._gdof(rp_idx, d + 1)
                        dof_s = self._gdof(s_idx, d + 1)
                        if dof_rp < 0 or dof_s < 0 or dof_s >= n_dof or dof_rp >= n_dof:
                            continue
                        diff = float(u_vec[dof_s] - u_vec[dof_rp])
                        _add_linear_eq([dof_s, dof_rp], [1.0, -1.0], diff, k)

        elif (dim == 2 and self._rp_ur3_dof >= 0 and self._rp_ur3_dof < n_dof
              and self._rp_coords is not None and self._slave_coords is not None):
            self._assemble_distributing_2d(u_vec, k, _add_linear_eq, rows_l, cols_l, data_l)
        else:
            for d in range(dim):
                if not dof_flags[d]:
                    continue
                dof_rp = self._gdof(rp_idx, d + 1)
                if dof_rp < 0 or dof_rp >= n_dof:
                    continue
                s_dofs = [self._gdof(s_idx, d + 1) for s_idx in slave_indices]
                s_dofs = [gd for gd in s_dofs if 0 <= gd < n_dof]
                if not s_dofs:
                    continue
                w_eff = 1.0 / len(s_dofs)
                dofs = s_dofs + [dof_rp]
                coeffs = [w_eff] * len(s_dofs) + [-1.0]
                r = sum(c_i * float(u_vec[d_i]) for d_i, c_i in zip(dofs, coeffs))
                _add_linear_eq(dofs, coeffs, r, k)

        return f_c, (np.array(rows_l, dtype=np.int32), np.array(cols_l, dtype=np.int32), np.array(data_l, dtype=np.float64)), False


@dataclass
class KinematicCoupling(Coupling):
    """Convenience class for Kinematic Coupling (rigid coupling, RBE2)."""
    coupling_type: str = "KINEMATIC"


@dataclass
class DistributingCoupling(Coupling):
    """Convenience class for Distributing Coupling (weighted average coupling, RBE3)."""
    coupling_type: str = "DISTRIBUTING"


@dataclass
class EquationConstraint(AssemblableConstraint):
    """Linear equation constraint (*EQUATION in Abaqus).

    Enforces sum(coeff_i * u_dof_i) = constant via penalty method.
    Terms are stored as part-local (node_id, dof_0based, coeff) triples;
    global DOF indices resolve at build time through bind(), since the
    flattened node mapping only exists after assembly.
    """
    supports_dof_map = True  # indexes global DOFs through DofMap
    terms: List[Tuple[int, int, float]] = field(default_factory=list)
    constant: float = 0.0
    penalty_stiffness: float = 1e9
    pair_index: Optional[int] = None
    _dofs: List[int] = field(default_factory=list, repr=False)
    _coeffs: List[float] = field(default_factory=list, repr=False)
    _bound: bool = field(default=False, repr=False)

    def bind(self, nid_to_idx, global_nsets, node_local_to_global, dim: int,
             global_elsets: dict = None, elem_conn_0based: np.ndarray = None, sys: Any = None,
             dof_map: Any = None) -> bool:
        """Resolve each term's node or node set through ``model.regions``.
        A set term contributes every node of the set, or -- when ``pair_index``
        is set (an equation generated from node sets, one per set position) --
        only the pair_index-th node in the set's stored order. Raises
        RegionError on an unresolved / ambiguous reference, and InactiveDofError
        when targeting an inactive DOF under a ``dof_map``."""
        from dispsolver.model.regions import describe, make_view, resolve_node_region
        if sys is None:
            sys = make_view(nid_to_idx, global_nsets, node_local_to_global, global_elsets)
        w = describe(self, f"equation {self.name}")
        dofs: List[int] = []
        coeffs: List[float] = []
        for ref, dof, coeff in self.terms:
            dof_i = int(dof)
            if dof_map is None and (dof_i < 0 or dof_i >= dim):
                return False
            idxs = [int(i) for i in resolve_node_region(sys, str(ref), what=f"{w} term {ref!r}").tolist()]
            if self.pair_index is not None and len(idxs) > 1:
                if self.pair_index >= len(idxs):
                    return False
                idxs = [idxs[self.pair_index]]
            label = dof_i + 1
            for idx in idxs:
                if dof_map is not None:
                    dofs.append(int(dof_map.global_dof(idx, label, strict=True)))
                else:
                    dofs.append(idx * dim + dof_i)
                coeffs.append(float(coeff))
        if not dofs:
            return False
        self._dofs = dofs
        self._coeffs = coeffs
        self._bound = True
        return True

    def assemble(self, u_vec: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray], bool]:
        """Penalty assembly of the linear equation residual."""
        n_dof = len(u_vec)
        f_c = np.zeros(n_dof, dtype=np.float64)
        if not self._bound or not self._dofs:
            return f_c, (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
                         np.zeros(0, dtype=np.float64)), False
        k = float(self.penalty_stiffness)
        r = float(sum(c * u_vec[d] for d, c in zip(self._dofs, self._coeffs)) - self.constant)
        for d, c in zip(self._dofs, self._coeffs):
            f_c[d] += k * r * c
        n = len(self._dofs)
        rows = np.zeros(n * n, dtype=np.int32)
        cols = np.zeros(n * n, dtype=np.int32)
        data = np.zeros(n * n, dtype=np.float64)
        pos = 0
        for i in range(n):
            for j in range(n):
                rows[pos] = self._dofs[i]
                cols[pos] = self._dofs[j]
                data[pos] = k * self._coeffs[i] * self._coeffs[j]
                pos += 1
        return f_c, (rows, cols, data), False


@dataclass
class MPC(Constraint):
    """Multi-Point Constraint (*MPC in Abaqus).
    
    Enforces kinematic relations between discrete nodes.
    Supported types:
    - PIN: Spherical hinge (relative displacement=0, relative rotation free).
    - BEAM: Rigid beam connection (displacements and rotations matched).
    - LINK: Pin-jointed rod (distance between two nodes remains constant).
    - SLIDER: Node constrained to slide along a line/surface.
    - EQUATION: Linear algebraic multi-freedom constraint sum(A_i * u_i) = C.
    """
    mpc_type: str  # "PIN", "BEAM", "LINK", "SLIDER", "EQUATION"
    first_point: Union[str, int, Any]
    second_point: Optional[Union[str, int, Any]] = None
    dofs: Optional[List[int]] = None
    coefficients: Optional[List[float]] = None
    constant: float = 0.0
