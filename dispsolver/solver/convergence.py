"""Shared Newton-Raphson convergence criteria, nodal scaling, and SDI helpers.

Provides dimension-agnostic (2D/3D) Abaqus-aligned convergence gates so
DynamicSolver2D and DynamicSolver3D enforce identical equilibrium standards
without displacement-only false convergence.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Set, Tuple
import numpy as np


def compute_roundoff_floor(K_g: Any, X_flat: np.ndarray, u: np.ndarray,
                           transl_mask: Optional[np.ndarray] = None) -> float:
    """Compute floating-point residual floor scaling as ~eps * |K| * |X + u|.

    Parameters
    ----------
    K_g : sparse matrix
        Global tangent stiffness matrix (before Dirichlet elimination).
    X_flat : np.ndarray
        Flattened nodal reference coordinates matching ``u.shape``.
    u : np.ndarray
        Current displacement vector.
    transl_mask : np.ndarray, optional
        Translational DOFs of a mixed model. A rotational diagonal [N.mm] is not
        a force stiffness and would inflate the floor by the lever arm squared.
    """
    if K_g is None or K_g.shape[0] == 0:
        return 0.0
    diag = np.abs(K_g.diagonal())
    x = np.abs(X_flat + u) if u.size > 0 else np.zeros(0)
    if transl_mask is not None:
        diag, x = diag[transl_mask], x[transl_mask]
    kd = float(np.max(diag)) if diag.size else 0.0
    x_cur = float(np.max(x)) if x.size else 0.0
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
    transl_dofs: Optional[np.ndarray] = None,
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
    transl_dofs : Optional[np.ndarray]
        Optional ``(n_nodes, dim)`` table of global translational DOF indices (-1 if inactive).
    """
    if f_node_mag is None:
        return True
    n_nodes = int(f_node_mag.shape[0])
    if n_nodes == 0:
        return True

    if transl_dofs is None:
        n_transl = n_nodes * dim
        if residual.shape[0] < n_transl:
            return True
        r_free_nodal = np.where(free_dof_mask[:n_transl], residual[:n_transl], 0.0).reshape(n_nodes, dim)
        f_ext_nodal = f_ext[:n_transl].reshape(n_nodes, dim)
    else:
        t_arr = np.asarray(transl_dofs, dtype=np.int64)
        valid = (t_arr >= 0) & (t_arr < residual.shape[0])
        safe_idx = np.where(valid, t_arr, 0)
        free_t = free_dof_mask[safe_idx] & valid
        r_free_nodal = np.where(free_t, residual[safe_idx], 0.0)
        f_ext_nodal = np.where(valid, f_ext[safe_idx], 0.0)

    r_node = np.linalg.norm(r_free_nodal, axis=1)
    f_ext_node = np.linalg.norm(f_ext_nodal, axis=1)
    s_node = f_node_mag + f_ext_node
    pos = s_node > 0.0
    q_node_avg = float(np.mean(s_node[pos])) if np.any(pos) else 0.0

    thresh = r_tol * np.maximum(s_node, eps_alpha * q_node_avg) + r_zero
    return bool(np.all(r_node <= thresh))


def field_residual_criteria_ok(
    residual: np.ndarray,
    f_int: np.ndarray,
    f_ext: np.ndarray,
    free_dof_mask: np.ndarray,
    dof_map: Optional[Any],
    r_tol: float,
    r_zero: float,
    inertia_norm: float = 0.0,
    f_node_mag: Optional[np.ndarray] = None,
    eps_alpha: float = 1e-5,
    check_local_nodal: bool = True,
) -> bool:
    """Verify equilibrium residuals per active physical field (force, moment, thermal)."""
    if dof_map is None or getattr(dof_map, "is_uniform_translational", True):
        r_norm = float(np.linalg.norm(residual[free_dof_mask])) if np.any(free_dof_mask) else 0.0
        q = compute_force_scale(f_int, f_ext, free_dof_mask, inertia_norm=inertia_norm)
        if not ((r_norm <= r_tol * q) or (r_norm <= r_zero)):
            return False
        if not check_local_nodal:
            return True
        dim = int(getattr(dof_map, "dim", 2)) if dof_map is not None else 2
        return local_nodal_residual_ok(
            residual=residual,
            f_node_mag=f_node_mag,
            f_ext=f_ext,
            free_dof_mask=free_dof_mask,
            dim=dim,
            r_tol=r_tol,
            r_zero=r_zero,
            eps_alpha=eps_alpha,
        )

    q_force = 0.0
    for field in ("force", "moment", "thermal"):
        fmask = dof_map.field_mask(field)
        ffree = free_dof_mask & fmask
        ffixed = (~free_dof_mask) & fmask
        if field == "force":
            react = float(np.linalg.norm(f_int[ffixed])) if np.any(ffixed) else 0.0
            q_force = max(float(np.linalg.norm(f_ext[ffree])), react, float(inertia_norm))
        if not np.any(ffree):
            continue
        r_f = float(np.linalg.norm(residual[ffree]))
        f_ext_f = float(np.linalg.norm(f_ext[ffree]))
        react_f = float(np.linalg.norm(f_int[ffixed])) if np.any(ffixed) else 0.0
        inert_f = float(inertia_norm) if field == "force" else 0.0
        q_f = max(f_ext_f, react_f, inert_f)
        if field == "moment" and q_f == 0.0:
            # No moment load or reaction to scale by (a free reference node driven by a
            # force): use force scale x lever arm instead of demanding pure roundoff.
            lever = dof_map.rot_lever[ffree]
            tol = np.maximum(max(r_tol * q_force, r_zero) * lever, r_zero)
            if not np.all(np.abs(residual[ffree]) <= tol):
                return False
            continue
        if not ((r_f <= r_tol * q_f) or (r_f <= r_zero)):
            return False

    if not check_local_nodal:
        return True
    return local_nodal_residual_ok(
        residual=residual,
        f_node_mag=f_node_mag,
        f_ext=f_ext,
        free_dof_mask=free_dof_mask,
        dim=int(dof_map.dim),
        r_tol=r_tol,
        r_zero=r_zero,
        eps_alpha=eps_alpha,
        transl_dofs=dof_map.transl_dofs,
    )


def field_correction_ok(
    du: np.ndarray,
    u_inc: np.ndarray,
    free_dof_mask: np.ndarray,
    dof_map: Optional[Any],
    c_tol: float,
    u_zero_floor: float,
) -> bool:
    """Verify Newton displacement/rotation/thermal correction ratios per active physical field."""
    if dof_map is None or getattr(dof_map, "is_uniform_translational", True):
        du_free_max = float(np.max(np.abs(du[free_dof_mask]))) if np.any(free_dof_mask) else 0.0
        du_inc_max = float(np.max(np.abs(u_inc))) if u_inc.size > 0 else 0.0
        return bool((du_free_max <= c_tol * du_inc_max) or (du_free_max <= u_zero_floor))

    for field in ("force", "moment", "thermal"):
        fmask = dof_map.field_mask(field)
        ffree = free_dof_mask & fmask
        if not np.any(ffree):
            continue
        du_f = float(np.max(np.abs(du[ffree])))
        inc_f = float(np.max(np.abs(u_inc[fmask]))) if np.any(fmask) else 0.0
        floor_f = 1e-12 if field == "moment" else u_zero_floor
        if not ((du_f <= c_tol * inc_f) or (du_f <= floor_f)):
            return False
    return True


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
