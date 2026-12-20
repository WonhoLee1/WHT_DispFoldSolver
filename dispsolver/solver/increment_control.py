"""Abaqus/Standard automatic incrementation: the iteration checks and the next increment size.

``IterationMonitor`` judges the equilibrium iterations of one increment (diverging, too slow),
``IncrementController`` turns the outcome of an increment into the next time increment. The values are the
items of ``*CONTROLS, PARAMETERS=TIME INCREMENTATION``. Time-integration accuracy control is not done.
"""
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class IncrementRules:
    """Items under their Abaqus names (D_M is the one of the running procedure)."""
    I_0: int
    I_R: int
    I_P: int
    I_C: int
    I_L: int
    I_G: int
    I_A: int
    D_f: float
    D_C: float
    D_B: float
    D_S: float
    D_H: float
    D_D: float
    D_M: float

    @classmethod
    def from_controls(cls, controls: Any, dynamic: bool) -> "IncrementRules":
        ti = getattr(controls, "time_incrementation", None)
        if ti is None:
            from dispsolver.model.control import TimeIncrementationControl
            ti = TimeIncrementationControl()
        # TimeIncrementationControl keeps D_f as D_C, D_C as D_C_rate and D_D as D_G
        return cls(I_0=ti.I_0, I_R=ti.I_R, I_P=ti.I_P, I_C=ti.I_C, I_L=ti.I_L, I_G=ti.I_G, I_A=ti.I_A,
                   D_f=ti.D_C, D_C=ti.D_C_rate, D_B=ti.D_B, D_S=ti.D_S, D_H=ti.D_H, D_D=ti.D_G,
                   D_M=ti.D_M_dynamic if dynamic else ti.D_M)


class IterationMonitor:
    """Checks made after an iteration that did not converge, before the next correction is solved.

    ``n`` counts the corrections since the last discontinuity (severe discontinuity iteration or
    multiplier update), ``h_i`` is the largest free residual after correction ``i``.
    """

    def __init__(self, rules: IncrementRules):
        self.rules = rules
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self._h = []

    def solved(self) -> None:
        self.n += 1

    def check(self, h: float, tol: float) -> Optional[str]:
        """``"diverged"``, ``"slow"`` or None for the residual ``h`` and the tolerance ``tol``."""
        rules, i = self.rules, self.n
        if i < 1:
            return None                     # the residual ahead of the first correction is not judged
        self._h.append(float(h))
        hist = self._h
        if i >= rules.I_0 and len(hist) >= 3 and min(hist[-1], hist[-2]) > hist[-3]:
            return "diverged"
        if i >= rules.I_C:
            return "slow"
        if i >= rules.I_R and len(hist) >= 2 and h > tol:
            rate = h / hist[-2]
            if rate >= 1.0:
                return "slow"
            # corrections still needed at this logarithmic rate of convergence
            if tol <= 0.0 or (rate > 0.0 and i + np.log(tol / h) / np.log(rate) > rules.I_C):
                return "slow"
        return None


class IncrementController:
    """The time increment of a step. The attributes are what a restart file keeps."""

    def __init__(self, dt: float, dt_min: float, dt_max: float):
        self.dt = float(dt)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        self.attempts = 0               # failed attempts of the running increment
        self.prev_quick = False         # the last converged increment needed <= I_G iterations

    def success(self, rules: IncrementRules, n_eq: int, dt_tried: float) -> None:
        """``dt_tried`` is the increment that was solved; ``self.dt`` the one before it was cut to a time point."""
        n_eq = max(int(n_eq), 1)
        quick = n_eq <= rules.I_G
        if n_eq > rules.I_L:
            dt = rules.D_B * dt_tried
        elif quick and self.prev_quick:
            dt = min(rules.D_D, rules.D_M) * self.dt
        else:
            dt = self.dt
        self.dt = float(np.clip(dt, self.dt_min, self.dt_max))
        self.attempts = 0
        self.prev_quick = quick

    def failure(self, rules: IncrementRules, reason: str, dt_tried: float) -> bool:
        """Cut the increment back. False: the step has to stop."""
        factor = {"slow": rules.D_C, "element": rules.D_H, "sdi": rules.D_S}.get(reason, rules.D_f)
        dt = factor * dt_tried
        self.attempts += 1
        self.prev_quick = False
        if self.attempts >= rules.I_A or dt < self.dt_min:
            return False
        self.dt = float(min(dt, self.dt_max))
        return True
