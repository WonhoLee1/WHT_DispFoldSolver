"""Shared Newton-Raphson convergence criteria, nodal scaling, and SDI helpers.

Provides dimension-agnostic (2D/3D) Abaqus-aligned convergence gates so
DynamicSolver2D and DynamicSolver3D enforce identical equilibrium standards
without displacement-only false convergence.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Set, Tuple
import numpy as np


def compute_roundoff_floor(K_g: Any, X_flat: np.ndarray, u: np.ndarray) -> float:
    """Compute floating-point residual floor scaling as ~eps * |K| * |X + u|.

    Parameters
    ----------
    K_g : sparse matrix
        Global tangent stiffness matrix (before Dirichlet elimination).
    X_flat : np.ndarray
        Flattened nodal reference coordinates matching ``u.shape``.
    u : np.ndarray
        Current displacement vector.
    """
    if K_g is None or K_g.shape[0] == 0:
        return 0.0
    kd = float(np.max(np.abs(K_g.diagonal())))
    x_cur = float(np.max(np.abs(X_flat + u))) if u.size > 0 else 0.0
    return float(1e3 * np.finfo(np.float64).eps * kd * max(x_cur, 1.0e-300))


def compute_force_scale(
    f_int: np.ndarray,
    f_ext: np.ndarray,
    free_dof_mask: np.ndarray,
    inertia_norm: float = 0.0,
) -> float:
    """Compute global flux scale ``q`` from active loads, reactions, and inertia.

    Parameters
    ----------
    f_int : np.ndarray
        Global internal resisting force vector.
    f_ext : np.ndarray
        Global external force vector.
    free_dof_mask : np.ndarray
        Boolean mask (True on free DOFs, False on prescribed Dirichlet DOFs).
    inertia_norm : float
        Norm of dynamic inertia contribution when running HHT/Newmark.
    """
    f_ext_free = float(np.linalg.norm(f_ext[free_dof_mask])) if np.any(free_dof_mask) else 0.0
    reaction = float(np.linalg.norm(f_int[~free_dof_mask])) if not free_dof_mask.all() else 0.0
    return max(f_ext_free, reaction, float(inertia_norm))


def local_nodal_residual_ok(
    residual: np.ndarray,
    f_node_mag: Optional[np.ndarray],
    f_ext: np.ndarray,
    free_dof_mask: np.ndarray,
    dim: int,
    r_tol: float,
    r_zero: float,
    eps_alpha: float = 1e-5,
) -> bool:
    """Verify frame-invariant Euclidean nodal residual equilibrium against local flux.

    Prevents stiff layers (e.g. E=4000 MPa) from masking un-equilibrated soft
    layers (e.g. PSA E~0.04 MPa) under global norm scaling by checking every node's
    free-DOF residual norm against its own summed element/external/contact nodal
    force magnitudes:

        ||r_{n,free}||_2 <= R_n * max(s_n, eps_alpha * q_node_avg) + r_zero

    Parameters
    ----------
    residual : np.ndarray
        Global residual ``f_ext - f_int``.
    f_node_mag : Optional[np.ndarray]
        Per-node accumulated force magnitudes ``sum_e ||f^e_n||_2 + ||f_c,n||_2``.
        When None, returns True (check unavailable).
    f_ext : np.ndarray
        Global external force vector.
    free_dof_mask : np.ndarray
        Boolean mask of free DOFs.
    dim : int
        Translational DOFs per node (2 or 3).
    r_tol : float
        Relative residual tolerance ``R_n`` (or ``R_p`` for alternative check).
    r_zero : float
        Floating-point roundoff floor from ``compute_roundoff_floor``.
    eps_alpha : float
        Floor fraction of average nonzero nodal scale to guard unloaded nodes.
    """
    if f_node_mag is None:
        return True
    n_nodes = int(f_node_mag.shape[0])
    n_transl = n_nodes * dim
    if n_nodes == 0 or residual.shape[0] < n_transl:
        return True

    r_free_nodal = np.where(free_dof_mask[:n_transl], residual[:n_transl], 0.0).reshape(n_nodes, dim)
    r_node = np.linalg.norm(r_free_nodal, axis=1)

    f_ext_node = np.linalg.norm(f_ext[:n_transl].reshape(n_nodes, dim), axis=1)
    s_node = f_node_mag + f_ext_node
    pos = s_node > 0.0
    q_node_avg = float(np.mean(s_node[pos])) if np.any(pos) else 0.0

    thresh = r_tol * np.maximum(s_node, eps_alpha * q_node_avg) + r_zero
    return bool(np.all(r_node <= thresh))


def effective_field_tolerances(
    solution_controls: Optional[Any],
    has_constraints: bool,
    cutback_count: int = 0,
    iter_count: int = 1,
) -> Tuple[float, float, float, float, str, int]:
    """Resolve active field tolerances ``(R_n, C_n, R_p, C_a, mode, I_P)``.

    Parameters
    ----------
    solution_controls : Optional[SolutionControl]
        Optional step-level SolutionControl configuration.
    has_constraints : bool
        Whether active contact/constraint objects are attached to the solver.
    cutback_count : int
        Number of consecutive cutbacks on the current increment.
    iter_count : int
        Current Newton iteration index (1-based).
    """
    if solution_controls is not None:
        if hasattr(solution_controls, "tolerance_engine"):
            solution_controls.tolerance_engine.is_active = bool(
                getattr(solution_controls, "adaptive_convergence", False)
            )
        r_n, c_n, r_p, c_a = solution_controls.get_effective_tolerances(
            cutback_count=cutback_count,
            iter_count=iter_count,
            is_stalling=(iter_count >= 6),
        )
        mode = str(getattr(solution_controls, "convergence_check", "STRICT")).upper()
        ti = getattr(solution_controls, "time_incrementation", None)
        i_p = int(getattr(ti, "I_P", 9)) if ti is not None else 9
        return float(r_n), float(c_n), float(r_p), float(c_a), mode, i_p

    r_n = 1e-3 if has_constraints else 5e-3
    return r_n, 1e-2, 2e-2, 1e-3, "STRICT", 9


def extract_active_node_ids(active_set: Any) -> Set[int]:
    """Extract integer node IDs from a contact active-set container."""
    ids: Set[int] = set()
    for item in active_set:
        nid = item if isinstance(item, int) else (item[0] if isinstance(item, tuple) else None)
        if nid is not None:
            ids.add(int(nid))
    return ids


def sdi_update(
    st: Dict[str, Any],
    current_active_set: frozenset,
    constraints: Sequence[Any],
    u_k: np.ndarray,
    freeze_window: Optional[int] = 2,
) -> bool:
    """Update Severe Discontinuity Iteration (SDI) bookkeeping and freeze chattering nodes.

    Parameters
    ----------
    st : Dict[str, Any]
        Mutable SDI state dict with keys ``prev``, ``recent``, ``sdi_iters``, ``equil_iters``.
    current_active_set : frozenset
        Combined active contact node/pair state at ``u_k``.
    constraints : sequence
        Active solver constraint objects.
    u_k : np.ndarray
        Current displacement iterate.
    freeze_window : Optional[int]
        Number of recent states to union when freezing an oscillating active set.
    """
    is_sdi = current_active_set != st["prev"]
    recent = st["recent"]
    is_oscillation = is_sdi and current_active_set in recent[:-1]
    recent.append(current_active_set)
    if len(recent) > 6:
        recent.pop(0)
    if is_sdi:
        st["sdi_iters"] += 1
    if (st["sdi_iters"] >= 3 or is_oscillation) and len(constraints) > 0:
        is_sdi = False
        st["equil_iters"] += 1
        window = recent if freeze_window is None else recent[-freeze_window:]
        for c in constraints:
            if hasattr(c, "get_active_set") and getattr(c, "frozen_active_nodes", None) is None:
                union_nodes: Set[int] = set()
                for s_set in window:
                    union_nodes |= extract_active_node_ids(s_set)
                c_active = c.get_active_set(u_k)
                union_nodes |= extract_active_node_ids(c_active)
                c.frozen_active_nodes = union_nodes if union_nodes else set(c_active)
    elif not is_sdi:
        st["equil_iters"] += 1
    st["prev"] = current_active_set
    return is_sdi
