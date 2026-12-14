"""Finite rigid-body motion of a point cloud about a reference point.

A reference point (RP) carries a translation ``u_RP`` and a rotation. Every
node ``s`` that follows the body sits at

    x_s = X_RP + u_RP + R(theta) (X_s - X_RP)        =>   u_s = u_RP + (R(theta) - I) r_s,   r_s = X_s - X_RP

3D: ``theta`` is the rotation VECTOR (RP DOFs UR1, UR2, UR3; axis = theta/|theta|, angle = |theta|),
    R = exp([theta]x) = I + A [theta]x + B [theta]x^2,  A = sin|t|/|t|,  B = (1 - cos|t|)/|t|^2.
2D: ``theta`` is the scalar UR3, R = [[cos, -sin], [sin, cos]].

The constraint is exact for any rotation; d R / d theta loses rank at |theta| = 2 pi, so a FREE
reference-node rotation cannot pass a full turn. For a small rotation R - I -> [theta]x, i.e. u_s = u_RP + theta x r_s.

Newton on the condensed system needs the first and second derivatives of R with respect to the three
rotation components; ``rotation_3d_derivatives`` returns them in closed form. The coefficient
functions have removable singularities at |theta| = 0, so below ``_SERIES_BELOW`` they are summed
from their Taylor series (coefficients from sympy, 7 terms: error < 1e-17 there).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

_SERIES_BELOW = 0.5

# Taylor coefficients in phi^2 of A, B, a = A'/phi, b = B'/phi, c = a'/phi, d = b'/phi
_SER_A = (1.0, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880, -1 / 39916800, 1 / 6227020800)
_SER_B = (1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800, -1 / 479001600, 1 / 87178291200)
_SER_a = (-1 / 3, 1 / 30, -1 / 840, 1 / 45360, -1 / 3991680, 1 / 518918400, -1 / 93405312000)
_SER_b = (-1 / 12, 1 / 180, -1 / 6720, 1 / 453600, -1 / 47900160, 1 / 7264857600, -1 / 1494484992000)
_SER_c = (1 / 15, -1 / 210, 1 / 7560, -1 / 498960, 1 / 51891840, -1 / 7783776000, 1 / 1587890304000)
_SER_d = (1 / 90, -1 / 1680, 1 / 75600, -1 / 5987520, 1 / 726485760, -1 / 124540416000, 1 / 28582025472000)


def _horner(coeffs: Tuple[float, ...], x: float) -> float:
    out = 0.0
    for c in reversed(coeffs):
        out = out * x + c
    return out


def _coefficients(phi: float) -> Tuple[float, float, float, float, float, float]:
    """(A, B, a, b, c, d) at |theta| = phi."""
    if phi < _SERIES_BELOW:
        x = phi * phi
        return (_horner(_SER_A, x), _horner(_SER_B, x), _horner(_SER_a, x),
                _horner(_SER_b, x), _horner(_SER_c, x), _horner(_SER_d, x))
    s, co = np.sin(phi), np.cos(phi)
    A = s / phi
    B = (1.0 - co) / phi ** 2
    a = (phi * co - s) / phi ** 3
    b = (phi * s - 2.0 * (1.0 - co)) / phi ** 4
    c = (3.0 * s - 3.0 * phi * co - phi ** 2 * s) / phi ** 5
    d = (phi ** 2 * co - 5.0 * phi * s + 8.0 * (1.0 - co)) / phi ** 6
    return A, B, a, b, c, d


def _skew_basis() -> np.ndarray:
    E = np.zeros((3, 3, 3))
    E[0, 1, 2], E[0, 2, 1] = -1.0, 1.0
    E[1, 2, 0], E[1, 0, 2] = -1.0, 1.0
    E[2, 0, 1], E[2, 1, 0] = -1.0, 1.0
    return E


_E = _skew_basis()  # _E[i] = [e_i]x, so [v]x = sum_i v_i _E[i]


def rotation_3d(theta: np.ndarray) -> np.ndarray:
    """R = exp([theta]x) for a rotation vector."""
    th = np.asarray(theta, dtype=np.float64)
    A, B, *_ = _coefficients(float(np.linalg.norm(th)))
    K = np.tensordot(th, _E, axes=(0, 0))
    return np.eye(3) + A * K + B * (K @ K)


def rotation_3d_derivatives(theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(R, dR, d2R)`` with ``dR[i] = dR/dtheta_i`` and ``d2R[i, j] = d2R/dtheta_i dtheta_j`` (each 3x3)."""
    th = np.asarray(theta, dtype=np.float64)
    A, B, a, b, c, d = _coefficients(float(np.linalg.norm(th)))
    E = _E
    K = np.tensordot(th, E, axes=(0, 0))
    K2 = K @ K
    I3 = np.eye(3)
    R = I3 + A * K + B * K2

    EK_KE = np.einsum("iab,bc->iac", E, K) + np.einsum("ab,ibc->iac", K, E)       # E_i K + K E_i
    dR = (a * th[:, None, None] * K + A * E + b * th[:, None, None] * K2 + B * EK_KE)

    thth = np.outer(th, th)
    d2R = (
        (c * thth + a * I3)[:, :, None, None] * K
        + a * (th[:, None, None, None] * E[None, :] + th[None, :, None, None] * E[:, None])
        + (d * thth + b * I3)[:, :, None, None] * K2
        + b * (th[:, None, None, None] * EK_KE[None, :] + th[None, :, None, None] * EK_KE[:, None])
        + B * (np.einsum("iab,jbc->ijac", E, E) + np.einsum("jab,ibc->ijac", E, E))
    )
    return R, dR, d2R


def rotation_2d(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])
