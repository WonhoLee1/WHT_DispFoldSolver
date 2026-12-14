"""Variable DOF CSR mapping (`DofMap`) following Abaqus standard DOF labels.

Standard DOF labels:
    1, 2, 3  -> translational displacements (U1, U2, U3)
    4, 5, 6  -> rotational DOFs (UR1, UR2, UR3)
    11       -> thermal temperature (NT11)

Uniform solid-only models expose ``is_uniform_translational == True`` so
solvers retain zero-copy, zero-overhead fast paths without fake diagonal-1
rotation padding.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, List, Sequence, Tuple
import numpy as np


DOF_FORCE: Tuple[int, ...] = (1, 2, 3)
DOF_MOMENT: Tuple[int, ...] = (4, 5, 6)
DOF_THERMAL: Tuple[int, ...] = (11,)

_FIELD_LABELS: Dict[str, Tuple[int, ...]] = {
    "force": DOF_FORCE,
    "moment": DOF_MOMENT,
    "thermal": DOF_THERMAL,
}


class InactiveDofError(ValueError):
    """Raised when a model references a DOF label not active on a node."""


class DofMap:
    """Node-major Compressed Sparse Row (CSR) table of active global DOFs."""

    def __init__(
        self,
        n_nodes: int,
        dim: int,
        node_dof_ptr: np.ndarray,
        node_dof_labels: np.ndarray,
    ) -> None:
        self.n_nodes = int(n_nodes)
        self.dim = int(dim)
        self.node_dof_ptr = np.asarray(node_dof_ptr, dtype=np.int32)
        self.node_dof_labels = np.asarray(node_dof_labels, dtype=np.int32)
        self.num_dofs = int(self.node_dof_ptr[-1]) if len(self.node_dof_ptr) > 0 else 0

        transl = np.full((self.n_nodes, self.dim), -1, dtype=np.int64)
        uniform = self.num_dofs == self.n_nodes * self.dim
        expected_labels = list(range(1, self.dim + 1))

        for n in range(self.n_nodes):
            p0 = int(self.node_dof_ptr[n])
            p1 = int(self.node_dof_ptr[n + 1])
            labs = self.node_dof_labels[p0:p1]
            if uniform and (p1 - p0 != self.dim or labs.tolist() != expected_labels):
                uniform = False
            for off, lab in enumerate(labs.tolist()):
                if 1 <= lab <= self.dim:
                    transl[n, lab - 1] = p0 + off

        self.transl_dofs: np.ndarray = transl
        self.is_uniform_translational: bool = bool(uniform)

        self._valid_transl_mask = self.transl_dofs >= 0
        self._valid_transl_global = self.transl_dofs[self._valid_transl_mask]
        self._valid_transl_flat = np.nonzero(self._valid_transl_mask.ravel())[0].astype(np.int64)
        self._field_masks: Dict[str, np.ndarray] = {}
        # filled by the assembly once constraints are bound
        self.inert_dofs: np.ndarray = np.zeros(0, dtype=np.int64)  # rotations without stiffness
        self.rot_lever: np.ndarray = np.zeros(self.num_dofs)        # lever arm per rotational DOF

    @classmethod
    def uniform(cls, n_nodes: int, dim: int) -> "DofMap":
        """Construct a uniform translational-only CSR map matching legacy ``dim * n_nodes``."""
        n = int(n_nodes)
        d = int(dim)
        ptr = np.arange(0, (n + 1) * d, d, dtype=np.int32)
        if len(ptr) != n + 1:
            ptr = np.linspace(0, n * d, n + 1, dtype=np.int32)
        labels = np.tile(np.arange(1, d + 1, dtype=np.int32), n) if n > 0 else np.zeros(0, dtype=np.int32)
        return cls(n, d, ptr, labels)

    @classmethod
    def from_active_sets(
        cls,
        n_nodes: int,
        dim: int,
        active_per_node: Sequence[Iterable[int]],
    ) -> "DofMap":
        """Build a node-major sorted CSR DofMap from per-node active label collections."""
        n = int(n_nodes)
        d = int(dim)
        if len(active_per_node) != n:
            raise ValueError(f"active_per_node length {len(active_per_node)} != n_nodes {n}")

        ptr = np.zeros(n + 1, dtype=np.int32)
        flat_labels = []
        for idx, raw in enumerate(active_per_node):
            sorted_labs = sorted({int(lab) for lab in raw})
            flat_labels.extend(sorted_labs)
            ptr[idx + 1] = ptr[idx] + len(sorted_labs)

        labels = np.asarray(flat_labels, dtype=np.int32)
        return cls(n, d, ptr, labels)

    def active_labels(self, node_idx: int) -> Tuple[int, ...]:
        """Return active Abaqus DOF labels on 0-based ``node_idx``."""
        idx = int(node_idx)
        p0 = int(self.node_dof_ptr[idx])
        p1 = int(self.node_dof_ptr[idx + 1])
        return tuple(int(x) for x in self.node_dof_labels[p0:p1])

    def has_dof(self, node_idx: int, label: int) -> bool:
        """Return True iff Abaqus DOF ``label`` is active on ``node_idx``."""
        return self.global_dof(node_idx, label, strict=False) >= 0

    def global_dof(self, node_idx: int, label: int, *, strict: bool = True) -> int:
        """Look up 0-based global DOF index for ``(node_idx, label)``."""
        idx = int(node_idx)
        if idx < 0 or idx >= self.n_nodes:
            if strict:
                raise IndexError(f"node index {idx} out of range [0, {self.n_nodes})")
            return -1
        lab = int(label)
        p0 = int(self.node_dof_ptr[idx])
        p1 = int(self.node_dof_ptr[idx + 1])
        for off in range(p1 - p0):
            if int(self.node_dof_labels[p0 + off]) == lab:
                return p0 + off
        if strict:
            raise InactiveDofError(
                f"node index {idx} does not have active DOF {lab} "
                f"(active DOFs: {self.active_labels(idx)})"
            )
        return -1

    def field_mask(self, field: str) -> np.ndarray:
        """Return boolean mask over global DOFs belonging to ``force``, ``moment``, or ``thermal``."""
        key = str(field).lower()
        if key not in _FIELD_LABELS:
            raise ValueError(f"unknown physical field {field!r}; expected one of {tuple(_FIELD_LABELS)}")
        cached = self._field_masks.get(key)
        if cached is not None:
            return cached
        labs = _FIELD_LABELS[key]
        mask = np.isin(self.node_dof_labels, labs)
        mask.setflags(write=False)
        self._field_masks[key] = mask
        return mask

    def set_translational(self, u: np.ndarray, u_transl: np.ndarray) -> np.ndarray:
        """Copy of ``u`` with its translational slots taken from ``u_transl`` (inverse of gather)."""
        out = np.array(u, dtype=np.float64)
        out[self._valid_transl_global] = np.asarray(u_transl)[self._valid_transl_flat]
        return out

    def gather_translational(self, u: np.ndarray) -> np.ndarray:
        """Extract contiguous ``(n_nodes * dim,)`` translational vector (zero-copy when uniform)."""
        u_arr = np.asarray(u, dtype=np.float64)
        if self.is_uniform_translational:
            return u_arr
        out = np.zeros(self.n_nodes * self.dim, dtype=np.float64)
        if self._valid_transl_flat.size > 0:
            out[self._valid_transl_flat] = u_arr[self._valid_transl_global]
        return out

    def scatter_translational_add(self, f_global: np.ndarray, f_transl: np.ndarray) -> None:
        """Accumulate contiguous ``(n_nodes * dim,)`` translational forces into ``f_global``."""
        if self.is_uniform_translational:
            f_global += f_transl
            return
        if self._valid_transl_flat.size > 0:
            f_global[self._valid_transl_global] += f_transl[self._valid_transl_flat]

    def expand_nodal_coords(self, coords: np.ndarray) -> np.ndarray:
        """Map nodal reference coordinates ``(n_nodes, dim)`` onto global DOF positions (0 elsewhere)."""
        c_arr = np.asarray(coords, dtype=np.float64)
        if self.is_uniform_translational:
            return c_arr[:, : self.dim].ravel()
        out = np.zeros(self.num_dofs, dtype=np.float64)
        if self._valid_transl_flat.size > 0:
            c_flat = c_arr[:, : self.dim].ravel()
            out[self._valid_transl_global] = c_flat[self._valid_transl_flat]
        return out


def resolve_bc_targets(dof_map: DofMap, node_indices: Iterable[int], bc: Any, dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Global ``(dofs, values)`` prescribed by a displacement BC on 0-based nodes.

    A named BC (``named_type`` = ENCASTRE, PINNED, ...) constrains only the DOFs
    a node actually has; an explicitly listed DOF that is inactive on a node
    raises ``InactiveDofError``.
    """
    if hasattr(bc, "explicit_dof_values"):
        dof_vals = bc.explicit_dof_values()
    else:
        attrs = list(enumerate(("u1", "u2", "u3")[:dim], 1)) + [(4, "ur1"), (5, "ur2"), (6, "ur3")]
        dof_vals = [(label, getattr(bc, attr)) for label, attr in attrs
                    if getattr(bc, attr, None) is not None]
    strict = getattr(bc, "named_type", None) is None
    dofs: List[int] = []
    values: List[float] = []
    for n_idx in node_indices:
        for label, val in dof_vals:
            gd = dof_map.global_dof(int(n_idx), label, strict=strict)
            if gd >= 0:
                dofs.append(gd)
                values.append(float(val))
    return np.array(dofs, dtype=np.int64), np.array(values, dtype=np.float64)


def refuse_inert_rotation(dof_map: DofMap, gdof: int, value: float) -> None:
    """A nonzero rotation or moment on a DOF with no stiffness would be lost."""
    if value != 0.0 and gdof in dof_map.inert_dofs:
        raise NotImplementedError(
            f"global DOF {int(gdof)} is a rotation DOF without stiffness (3D coupling rotation is "
            f"not implemented, or the coupled nodes give no lever arm): nonzero value {value!r} refused")


def inert_rotations_to_hold(dof_map: DofMap, dofs: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Check prescribed ``(dofs, values)`` against the unstiffened rotations and
    return those left free, which the caller must hold at zero."""
    inert = dof_map.inert_dofs
    if inert.size == 0:
        return inert
    for gd, val in zip(dofs, values):
        refuse_inert_rotation(dof_map, int(gd), float(val))
    held = np.setdiff1d(inert, dofs)
    if held.size:
        warnings.warn("coupling is translation-only for these reference-node rotations: "
                      f"holding global DOFs {held.tolist()} at zero", UserWarning, stacklevel=2)
    return held


def constraint_u(dof_map: DofMap, constraint: Any, u: np.ndarray) -> np.ndarray:
    """The displacement vector in the numbering ``constraint`` uses: the global one if it declares
    ``supports_dof_map``, else the translations alone at ``dim * node + d``."""
    return u if getattr(constraint, "supports_dof_map", False) else dof_map.gather_translational(u)


def constraint_to_global(dof_map: DofMap, constraint: Any, f: np.ndarray, rows: Any, cols: Any):
    """(force, rows, cols) assembled from ``constraint_u`` in global DOF numbering."""
    if dof_map.is_uniform_translational or getattr(constraint, "supports_dof_map", False):
        return f, rows, cols
    to_global = dof_map.transl_dofs.ravel()
    rows, cols = to_global[np.asarray(rows, dtype=np.int64)], to_global[np.asarray(cols, dtype=np.int64)]
    loaded = np.flatnonzero(f)
    if np.any(rows < 0) or np.any(cols < 0) or np.any(to_global[loaded] < 0):
        raise ValueError(f"{type(constraint).__name__} acts on a node that has no translational DOF")
    f_global = np.zeros(dof_map.num_dofs)
    f_global[to_global[loaded]] = f[loaded]
    return f_global, rows, cols
