"""Line search for the element-internal equilibrium fa(alpha) = 0 of the incompatible-mode elements.

Plain Newton overshoots there once the material has yielded: the residual grows and Kaa turns singular. With
the state at the start of the increment held fixed, fa is the gradient of a convex incremental potential (for
associated plasticity), so g(s) = fa(alpha + s d).d is monotone along a descent direction d and the step can
be bracketed. This module only chooses s: the caller evaluates its own residual at alpha + s d, so the same
code serves the 2D and 3D kernels and the stress recovery.

``state`` = [g0, s, lo, g_lo, hi, g_hi, trials]; start it with ``start``.
"""
import numpy as np
from numba import njit

_SLACK = 0.5        # a step is accepted when g(s) <= _SLACK |g(0)|
_MAX_TRIALS = 20


@njit(cache=True)
def start(state, g0):
    """A new direction with slope ``g0 = fa.d`` (negative); the full step is tried first."""
    state[0] = g0
    state[1] = 1.0
    state[2] = 0.0
    state[3] = g0
    state[4] = 0.0
    state[5] = 0.0
    state[6] = 0.0


@njit(cache=True)
def accept(state, g):
    """True: keep the trial ``state[1]``. False: ``state[1]`` now holds the next step length to try."""
    g0, s, trials = state[0], state[1], state[6]
    bound = _SLACK * abs(g0)
    if trials == 0.0 and g <= bound:        # also an undershoot: the potential still falls all the way
        return True
    if abs(g) <= bound or trials >= _MAX_TRIALS:
        return True
    if g < 0.0:
        state[2], state[3] = s, g
    else:
        state[4], state[5] = s, g
    lo, g_lo, hi, g_hi = state[2], state[3], state[4], state[5]
    s = lo - g_lo * (hi - lo) / (g_hi - g_lo)          # regula falsi, kept away from the ends
    s = min(max(s, lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo))
    if not np.isfinite(s):
        s = 0.5 * (lo + hi)
    state[1] = s
    state[6] = trials + 1.0
    return False
