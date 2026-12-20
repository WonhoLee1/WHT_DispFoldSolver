"""Per-step solution controls shared by the 2D and 3D solvers: the initial estimate of an increment
(*STEP, EXTRAPOLATION=) and the *CONTROLS of the current step.

EXTRAPOLATION belongs to its step; *CONTROLS stay in effect for the rest of the analysis or until a later step
changes or resets them (Abaqus Analysis Guide, "Commonly Used Control Parameters"). A value set on the solver from
Python is used where the deck gives none (extrapolation), or always (line_search_iters, solution_controls)."""
from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np


def _line_search_from_env() -> Optional[int]:
    """DISPFOLD_LINE_SEARCH=0|<n> (or the older 2D name) pins N^ls for comparison runs; unset or "legacy": None."""
    value = os.environ.get("DISPFOLD_LINE_SEARCH", os.environ.get("DISPFOLD_2D_LINE_SEARCH", "legacy"))
    return None if value.lower() == "legacy" else int(value)


class StepControlsMixin:
    _extrapolation_set: Optional[str] = None      # set from Python
    _extrapolation_step: Optional[str] = None     # *STEP, EXTRAPOLATION= of the current step
    _line_search_iters_set: Optional[int] = _line_search_from_env()     # or set from Python
    _step_controls: Optional[Any] = None          # the controls taken from a step (None: set by the user)

    @property
    def extrapolation(self) -> str:
        return str(self._extrapolation_step or self._extrapolation_set or "LINEAR").upper()

    @extrapolation.setter
    def extrapolation(self, value: Optional[str]) -> None:
        self._extrapolation_set, self._extrapolation_step = value, None

    @property
    def line_search_iters(self) -> Optional[int]:
        """N^ls: the value set from Python, else that of *CONTROLS, PARAMETERS=LINE SEARCH, else None."""
        if self._line_search_iters_set is not None:
            return self._line_search_iters_set
        record = getattr(getattr(self, "solution_controls", None), "line_search", None)
        return int(record.N_ls) if getattr(record, "_deck_specified", False) else None

    @line_search_iters.setter
    def line_search_iters(self, value: Optional[int]) -> None:
        self._line_search_iters_set = value

    _increment_base: Optional[np.ndarray] = None

    def _take_increment_base(self, u_k: np.ndarray) -> np.ndarray:
        """The converged state the increment starts from: the correction is compared with the displacement of the
        whole increment, the extrapolated part included."""
        base, self._increment_base = self._increment_base, None
        return u_k.copy() if base is None else base

    def _begin_step_controls(self, step: Any) -> None:
        self._extrapolation_step = getattr(step, "extrapolation", None)
        control = getattr(step, "control", None)
        current = getattr(self, "solution_controls", None)
        if control is not None and (current is None or (current is self._step_controls
                                                        and getattr(control, "_deck_specified", False))):
            self.solution_controls = self._step_controls = control

    # Only the displacement is extrapolated; state variables, contact state and multipliers stay at the converged
    # increment. Every attempt makes a new estimate, so the dt of a cutback is used.
    def _extrapolate_initial_estimate(self, t_next: float, dt: float) -> Optional[np.ndarray]:
        """Initial solution estimate at `t_next` from the converged history of the
        CURRENT step (step-time based; the previous step's increments are never
        used). Returns None when extrapolation is off or not applicable (first
        increment of the step, or PARABOLIC with fewer than 3 converged states)."""
        mode = self.extrapolation
        if mode == "NO":
            return None
        history = getattr(self, "history_u", None)
        times = getattr(self, "history_t", None)
        if not history or not times or len(history) < 2 or len(times) < 2:
            return None  # first increment of the step: Abaqus does not extrapolate
        u_n = history[-1]
        t_n = times[-1]
        dt_prev = t_n - times[-2]
        if not (dt > 0.0 and dt_prev > 0.0):
            return None
        ratio = dt / dt_prev
        if mode == "PARABOLIC" and len(history) >= 3 and len(times) >= 3:
            # Quadratic through the last three converged states, evaluated at
            # t_next (exact for any increment-size pattern; t12's equal-dt
            # coefficients 3, -3, 1 are the special case dt == dt_prev).
            t_m, u_m = times[-3], history[-3]
            t_p, u_p = times[-2], history[-2]
            # Lagrange basis at t_next over (t_m, t_p, t_n)
            l_n = ((t_next - t_m) * (t_next - t_p)) / ((t_n - t_m) * (t_n - t_p))
            l_p = ((t_next - t_m) * (t_next - t_n)) / ((t_p - t_m) * (t_p - t_n))
            l_m = ((t_next - t_p) * (t_next - t_n)) / ((t_m - t_p) * (t_m - t_n))
            return u_n * l_n + u_p * l_p + u_m * l_m
        return u_n + ratio * (u_n - history[-2])

    def _apply_extrapolated_estimate(self, t_next: float, dt: float) -> None:
        """Set self.u to the extrapolated estimate for this increment attempt, or
        keep the converged state when extrapolation is off / inverts an element.
        Prescribed DOFs always carry their target values. Test-visible flags:
        `self._initial_estimate` (the state the increment starts from) and
        `self._extrap_skipped_inversion`."""
        self._extrap_skipped_inversion = False
        self._increment_base = None
        u_est = self._extrapolate_initial_estimate(t_next, dt)
        if u_est is None:
            self._initial_estimate = self.u.copy()
            return
        for dof, target_val in self.fixed_dofs.items():
            u_est[dof] = target_val
        self._increment_base = self.u.copy()
        self.u = u_est
        self.assemble_system(self.u, dt=dt)
        if self.last_assembly_error > 0:
            # the extrapolated state inverts an element: start without it
            self.u = self.history_u[-1].copy()
            for dof, target_val in self.fixed_dofs.items():
                self.u[dof] = target_val
            self._extrap_skipped_inversion = True
        self._initial_estimate = self.u.copy()
