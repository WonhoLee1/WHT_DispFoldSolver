"""Acceptance tolerance of augmented-Lagrangian contact (Abaqus *CONTACT CONTROLS).

An augmented-Lagrangian increment is accepted only once the multipliers have
settled: the violation ``max|max(0, lam + k*pen) - lam| / k`` (a length; equal to
the penetration on a closed pair, and to ``lam/k`` on a pair that opened while it
still carries pressure) must not exceed the penetration tolerance.

Defaults are the Abaqus Keywords Guide ones: RELATIVE PENETRATION TOLERANCE =
0.1%, or 5% for finite-sliding surface-to-surface contact.  Abaqus does not say
how its "characteristic contact surface face dimension" is measured; here it is
the mean edge length of the master faces (deformable master), or the smallest
slave element length (analytical rigid master, which has no faces).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np

RELATIVE_DEFAULT = 1.0e-3
RELATIVE_DEFAULT_FINITE_S2S = 5.0e-2


def check_penetration_tolerances(absolute: Optional[float], relative: Optional[float], where: str):
    """Validate the two mutually exclusive tolerances; return them as floats or None."""
    if absolute is not None and relative is not None:
        raise ValueError(f"{where}: ABSOLUTE PENETRATION TOLERANCE and RELATIVE PENETRATION "
                         "TOLERANCE are mutually exclusive.")
    out = []
    for label, value in (("ABSOLUTE", absolute), ("RELATIVE", relative)):
        if value is not None:
            value = float(value)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{where}: {label} PENETRATION TOLERANCE must be positive, got {value}.")
        out.append(value)
    return out[0], out[1]


def resolve_augmentation_tolerance(face_dimension: float, *, absolute: Optional[float] = None,
                                   relative: Optional[float] = None, surface_to_surface: bool = False,
                                   finite_sliding: bool = False) -> float:
    """Penetration tolerance as a length."""
    absolute, relative = check_penetration_tolerances(absolute, relative, "augmented Lagrangian contact")
    if absolute is not None:
        return absolute
    if relative is None:
        relative = (RELATIVE_DEFAULT_FINITE_S2S if surface_to_surface and finite_sliding
                    else RELATIVE_DEFAULT)
    return relative * float(face_dimension)


def augment_multipliers(lam: Dict[int, float], penetration: Dict[int, float], k: float, omega: float) -> Dict[str, float]:
    """One Uzawa update lam <- (1 - omega) lam + omega max(0, lam + k penetration), in place."""
    change = deepest = 0.0
    for nid, g in penetration.items():
        new = lam[nid] + omega * (max(0.0, lam[nid] + k * g) - lam[nid])
        change = max(change, abs(new - lam[nid]))
        if new > 0.0:
            deepest = max(deepest, g)
        lam[nid] = new
    return {"max_penetration": deepest, "max_lambda_change": change}


def mean_face_edge_length(faces: Iterable[Sequence[int]], coords: np.ndarray,
                          nid_to_idx: Dict[int, int]) -> float:
    """Mean edge length of quad/tri faces in the reference configuration."""
    lengths = []
    for face in faces:
        x = np.asarray(coords)[[nid_to_idx[n] for n in face]]
        edges = np.linalg.norm(np.roll(x, -1, axis=0) - x, axis=1)
        lengths.extend(edges[edges > 0.0])  # a tri stored as a degenerate quad has a zero edge
    if not lengths:
        raise ValueError("no contact face to measure a characteristic face dimension from")
    return float(np.mean(lengths))


def mean_nearest_spacing(x: np.ndarray, where: str) -> float:
    """Mean nearest-neighbor distance of the slave nodes: the length scale against a rigid plane, which has no faces."""
    if len(x) < 2:
        raise ValueError(f"{where}: augmentation_tolerance is required with a single slave node "
                         "(no spacing to scale the default with).")
    d = np.linalg.norm(x[:, None] - x[None], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(np.mean(d.min(axis=1)))


def augmentation_violation(lam: float, penetration: float, k: float) -> float:
    """|max(0, lam + k*pen) - lam| / k for one contact point."""
    return abs(max(0.0, lam + k * penetration) - lam) / k


def max_violation(constraints: Iterable[Any], u: np.ndarray) -> float:
    """Largest violation/tolerance ratio over the augmented-Lagrangian constraints (0 if none)."""
    worst = 0.0
    for c in constraints:
        if getattr(c, "augmented_lagrange", False) and hasattr(c, "augmentation_residual"):
            worst = max(worst, c.augmentation_residual(u) / c.augmentation_tolerance)
    return worst
