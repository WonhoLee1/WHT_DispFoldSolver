"""Exact elimination of constrained degrees of freedom, shared by the 2D and 3D solvers.

A constraint that is satisfied exactly (not by a penalty) removes DOFs from the unknowns:

    u_s = g(u_r)                  s = eliminated ("slave") DOFs, r = retained DOFs

The solver then works on the condensed system. With T = dg/du_r (m x n, columns on retained DOFs only)
and the full-size operator P = D_keep + E^T T (identity on retained DOFs, T rows on slave DOFs):

    f_c = P^T f                                    force of the retained DOFs plus the slave forces carried over
    K_c = P^T K P + sum_s f_s d2g_s/du_r^2         "the geometric term": without it Newton is not quadratic
                                                   whenever g is nonlinear (finite rotation) and f_s != 0
    u_s <- g(u_r)                                  recovered exactly after every update

Everything is kept in the FULL numbering (no renumbering, no resizing): the slave rows of ``f_c`` are
zero, those of ``K_c`` are a decoupled diagonal, and the solvers drop the slave DOFs from the free-DOF
mask, so slave residuals (constraint forces, not imbalance) never enter a convergence test. Because
``f_c`` at a retained DOF includes ``T^T f_s``, the reaction of a slave node appears on the retained
DOFs it follows (the RF and CM of a rigid body appear at its reference point).

A load on a slave enters as ``f = f_int - f_ext`` of the slave rows before the condensation: it reaches the
retained DOFs with its current moment arm and load stiffness, and their reaction includes it.

A constraint takes part by exposing ``elimination(u) -> EliminationTerms``: ``*RIGID BODY`` and ``*TIE``
(u_s = D^-1 M u_m, linear: ``curvature=None``, ``jac`` constant, ``values = jac @ u``).

A tie may follow the nodes of a rigid body: u_s = J g(u_r). ``resolve_chains`` substitutes g, so that
every ``jac`` the condensation sees refers to retained DOFs only. No other chain is supported.

``EliminationMixin`` is the single place the solvers call; ``DynamicSolver2D`` and ``DynamicSolver3D``
(both Newton loops of the latter) reach it through ``assemble_system`` (condense + enforce),
``_begin_elimination`` (validate, drop slaves from the free mask) and ``_accept_increment`` (enforce).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import numpy as np
import scipy.sparse as sp


class EliminationConflictError(ValueError):
    """A DOF is eliminated twice, or an eliminated DOF is also prescribed."""


@dataclass
class EliminationTerms:
    """What a constraint gives the solver at one iterate ``u``.

    slave_dofs: (m,) global DOFs whose value the constraint sets.
    values:     (m,) the value u_s = g(u) at ``u`` (absolute, not an increment).
    jac:        (m, n) sparse dg/du, nonzero in retained columns only.
    curvature:  optional ``f_slave (m,) -> (n, n) sparse``, sum_i f_i d2g_i/du2 (None when g is linear).
    mean:       True if u_s is a weighted mean of like components (constant ``jac`` whose rows sum to 1: *TIE).
                Then a slave prescribed like all the DOFs it follows is merely redundant.
    name:       filled in by the solver for messages.
    """
    slave_dofs: np.ndarray
    values: np.ndarray
    jac: sp.csr_matrix
    curvature: Optional[Callable[[np.ndarray], sp.spmatrix]] = None
    mean: bool = False
    name: str = ""


def enforce_values(u: np.ndarray, terms: List[EliminationTerms]) -> np.ndarray:
    """Copy of ``u`` with every eliminated DOF set to its exact value."""
    out = np.array(u, dtype=np.float64, copy=True)
    for t in terms:
        out[t.slave_dofs] = t.values
    return out


def resolve_chains(terms: List[EliminationTerms], u: np.ndarray) -> List[EliminationTerms]:
    """``terms`` with the rigid-body DOFs that ties follow replaced by the retained DOFs these depend on."""
    rigid = [t for t in terms if not t.mean]
    if not rigid or len(rigid) == len(terms):
        return terms
    n = len(u)
    slaves = np.concatenate([t.slave_dofs for t in rigid])
    u = enforce_values(u, rigid)
    keep = np.ones(n)
    keep[slaves] = 0.0
    out = list(rigid)
    for t in terms:
        if not t.mean:
            continue
        jac = t.jac.tocsc()
        if jac[:, slaves].nnz == 0:
            out.append(t)
            continue
        links = [(o, jac[:, o.slave_dofs].tocsr()) for o in rigid]

        def curvature(f, links=links):
            return sum((o.curvature(J.T @ f) for o, J in links if o.curvature is not None), sp.csr_matrix((n, n)))

        out.append(EliminationTerms(slave_dofs=t.slave_dofs, values=t.jac @ u,
                                    jac=(jac @ sp.diags(keep) + sum(J @ o.jac for o, J in links)).tocsr(),
                                    curvature=curvature, mean=True, name=t.name))
        out[-1].jac.eliminate_zeros()
    return out


def validate_eliminations(terms: List[EliminationTerms], n_dof: int, fixed_dofs: Any) -> np.ndarray:
    """Refuse every inconsistent use of eliminated DOFs; returns the boolean slave mask.

    - a DOF eliminated by two constraints (a node in two rigid bodies, ...),
    - an eliminated DOF that is also prescribed (an overconstraint, as in Abaqus), unless it is a mean of
      DOFs that all carry the identical condition (redundant, dropped by Abaqus as well),
    - an eliminated DOF that depends on another eliminated DOF, except a tie to a rigid body
      (``resolve_chains``).
    """
    owner = {}
    mask = np.zeros(n_dof, dtype=bool)
    for t in terms:
        for d in np.asarray(t.slave_dofs, dtype=np.int64).tolist():
            if d in owner:
                raise EliminationConflictError(
                    f"DOF {d} is eliminated by both {owner[d]!r} and {t.name!r}: a node cannot belong to two "
                    f"rigid bodies / constraints that eliminate it")
            owner[d] = t.name
        mask[t.slave_dofs] = True
    redundant = {int(t.slave_dofs[i]) for t in terms if t.mean and fixed_dofs
                 for i in range(len(t.slave_dofs)) if _follows_identical_condition(t, i, fixed_dofs)}
    for d in (fixed_dofs.keys() if fixed_dofs else ()):
        if mask[d] and d not in redundant:
            if any(t.mean and t.name == owner[d] for t in terms):
                raise EliminationConflictError(
                    f"DOF {d} follows the main nodes of constraint {owner[d]!r} and is also prescribed, while its "
                    f"main nodes do not all carry the identical condition (overconstraint): remove the boundary "
                    f"condition from the secondary node and prescribe the main nodes")
            raise EliminationConflictError(
                f"DOF {d} is a slave of constraint {owner[d]!r} and also has a prescribed boundary condition "
                f"(overconstraint): prescribe the motion of the reference point instead")
    tied = np.zeros(n_dof, dtype=bool)
    for t in terms:
        if t.mean:
            tied[t.slave_dofs] = True
    for t in terms:
        cols = np.unique(t.jac.indices) if t.jac.nnz else np.zeros(0, dtype=np.int64)
        if cols.size and (tied if t.mean else mask)[cols].any():
            raise NotImplementedError(
                f"constraint {t.name!r} follows a DOF that another constraint eliminates (chained eliminations "
                f"are implemented only for a *TIE to a *RIGID BODY): attach it to the retained DOFs")
    return mask


def _follows_identical_condition(t: EliminationTerms, i: int, fixed_dofs: Any) -> bool:
    """Is slave ``i`` of ``t`` prescribed at the value at which all the DOFs it follows are prescribed?"""
    v = fixed_dofs.get(int(t.slave_dofs[i]))
    if v is None:
        return False
    cols = t.jac.indices[t.jac.indptr[i]:t.jac.indptr[i + 1]].tolist()
    return all(c in fixed_dofs and abs(fixed_dofs[c] - v) <= 1e-12 * abs(v) for c in cols)


def condense_system(K: Any, f: np.ndarray, terms: List[EliminationTerms]):
    """``(K_c, f_c)`` in the full numbering (see the module docstring)."""
    n = f.shape[0]
    slave = np.concatenate([np.asarray(t.slave_dofs, dtype=np.int64) for t in terms])
    T = sp.vstack([t.jac for t in terms], format="csr")
    m = slave.size
    E = sp.csr_matrix((np.ones(m), (np.arange(m), slave)), shape=(m, n))
    keep = np.ones(n)
    keep[slave] = 0.0
    P = (sp.diags(keep) + E.T @ T).tocsr()
    K_c = (P.T @ sp.csr_matrix(K) @ P).tocsr()
    for t in terms:
        if t.curvature is not None:
            K_c = K_c + t.curvature(f[np.asarray(t.slave_dofs, dtype=np.int64)])
    diag = np.abs(K_c.diagonal())
    live = diag[(keep > 0.0) & (diag > 0.0)]
    scale = float(live.mean()) if live.size else 1.0
    K_c = (K_c + sp.diags((1.0 - keep) * scale)).tocsr()
    return K_c, P.T @ f


class EliminationMixin:
    """The solver-side hooks (2D and 3D). Zero overhead and zero behaviour change when no constraint
    exposes ``elimination``."""

    _slave_load: Any = 0.0  # external load on the eliminated DOFs in the current increment

    def _elimination_terms(self, u: np.ndarray, dt: float = 0.0) -> List[EliminationTerms]:
        out: List[EliminationTerms] = []
        for c in self.constraints:
            fn = getattr(c, "elimination", None)
            if callable(fn):
                if hasattr(c, "bind_solver"):
                    c.bind_solver(self, dt)
                t = fn(u)
                t.name = str(getattr(c, "name", type(c).__name__))
                out.append(t)
        return out

    def _refuse_elimination_context(self) -> None:
        """Eliminated DOFs are exact only for a static increment: refuse, rather than approximate, the rest."""
        if getattr(self, "_dyn_ctx", None) is not None:
            raise NotImplementedError(
                "implicit dynamics (*DYNAMIC) with eliminated DOFs (*RIGID BODY, *TIE): the velocity and "
                "acceleration of the slave DOFs are not condensed yet")
        if getattr(self, "_stab_ctx", None) is not None:
            raise NotImplementedError("automatic stabilization (*STATIC, STABILIZE) with eliminated DOFs "
                                      "(*RIGID BODY, *TIE) is not implemented")
        if getattr(self, "has_nodal_transforms", False):
            raise NotImplementedError("*TRANSFORM (local nodal systems) with eliminated DOFs "
                                      "(*RIGID BODY, *TIE) is not implemented")

    def _begin_elimination(self, free_dof_mask: np.ndarray, f_ext: np.ndarray):
        """Call once per increment, after the free-DOF mask is built: validates, and returns the mask without the
        slave DOFs and the load without the part on them, which ``_assemble_eliminated`` applies."""
        terms = self._elimination_terms(self.u)
        if not terms:
            return free_dof_mask, f_ext
        self._refuse_elimination_context()
        slave_mask = validate_eliminations(terms, free_dof_mask.shape[0], self.fixed_dofs)
        self._slave_load = np.where(slave_mask, f_ext, 0.0)
        return free_dof_mask & ~slave_mask, np.where(slave_mask, 0.0, f_ext)

    def _enforce_elimination(self, u: np.ndarray) -> np.ndarray:
        """``u`` with the eliminated DOFs at their exact values (``u`` itself when nothing is eliminated)."""
        terms = self._elimination_terms(u)
        return enforce_values(u, resolve_chains(terms, u)) if terms else u

    def _assemble_eliminated(self, terms: List[EliminationTerms], u_vec: np.ndarray, dt: float,
                             return_error: bool, update_state: bool):
        """assemble_system on the condensed system: ``(K_c, f_c[, error])``. ``self.f_int`` becomes ``f_c``,
        so ``f_int`` at a reference point is the RF/CM carried over from the nodes it drives."""
        self._refuse_elimination_context()
        terms = resolve_chains(terms, u_vec)
        res = self._assemble_physical(enforce_values(u_vec, terms), dt=dt, return_error=return_error,
                                      update_state=update_state)
        K_c, f_c = condense_system(res[0], np.asarray(res[1]) - self._slave_load, terms)
        self.f_int = f_c
        return (K_c, f_c) + tuple(res[2:])
