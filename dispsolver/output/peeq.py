"""PEEQ from the solver's Gauss point states, and the output variables that are not supported."""
from __future__ import annotations

import warnings

import numpy as np

from dispsolver.material.catalog import NO_PLASTIC_STRAIN, PEEQ_STATE_INDEX


def state_points(dim: int, element, kernel) -> int:
    """Number of Gauss point state rows the element's kernel fills."""
    n = len(element.node_ids)
    name = str(getattr(element, "elem_type", "")).upper()
    if dim == 3:
        if n == 8:
            return 1 if kernel in (8, 13) else 8
        if n == 20:
            return 8 if name.startswith("C3D20R") else 27
        return {4: 1, 6: 6, 10: 4}[n]
    if n == 4:
        return 1 if kernel in (2, 13, 29) else 4
    if n == 8:
        return 4 if kernel in (10, 16) else 9
    return {2: 1, 3: 1, 6: 3}[n]


def element_peeq(solver, elements, kernel_of, dim: int) -> np.ndarray:
    """PEEQ of each element: the mean over its Gauss points (the value Abaqus interpolates to the
    centroid). NaN, with a warning, where the definition or the state is not available."""
    out = np.zeros(len(elements))
    types = getattr(solver, "elem_mat_types", None)
    states = getattr(solver, "elem_sdvs", None)
    missing = set()
    for e, element in enumerate(elements):
        material = None if types is None else int(types[e])
        if material in NO_PLASTIC_STRAIN:
            continue
        row = PEEQ_STATE_INDEX.get(material)
        if row is None or states is None or row >= states.shape[2]:
            out[e] = np.nan
            missing.add(material)
            continue
        out[e] = states[e, :state_points(dim, element, kernel_of.get(e)), row].mean()
    if missing:
        warnings.warn(f"PEEQ is not supported for material type(s) {sorted(missing, key=str)}; it is NaN there",
                      UserWarning, stacklevel=3)
    return out


def warn_unsupported_variables(requested_vars) -> None:
    if "SENER" in requested_vars:
        warnings.warn("SENER output is not supported; no SENER field is written", UserWarning, stacklevel=3)
