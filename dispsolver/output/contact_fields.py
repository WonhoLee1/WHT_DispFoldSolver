"""Contact fields CPRESS, COPEN, CSTATUS, CSHEAR and CSLIP from the contact classes' nodal output."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Sequence

import numpy as np

from dispsolver.model.dof_map import constraint_u
from dispsolver.output.field_data import FieldOutput
from dispsolver.output.variables import FieldPosition, FieldType

CONTACT_VARIABLES = ("CPRESS", "COPEN", "CSTATUS", "CSHEAR", "CSLIP")


def recover_contact_fields(solver: Any, requested_vars: Sequence[str], dim: int) -> Dict[str, FieldOutput]:
    """Requested contact fields on all nodes of the mesh.  A node of several constraints gets the sum of the
    stresses, the smallest opening and the slip of the last one that tracks it."""
    wanted = [v for v in CONTACT_VARIABLES if v in requested_vars]
    if not wanted:
        return {}
    labels = np.array(list(solver.mesh.nodes.keys()), dtype=np.int32)
    row = solver.mesh.node_id_to_index()
    n_nodes = len(labels)
    data = {"CPRESS": np.zeros(n_nodes), "COPEN": np.full(n_nodes, np.nan), "CSTATUS": np.zeros(n_nodes),
            "CSHEAR": np.zeros((n_nodes, dim - 1)), "CSLIP": np.full((n_nodes, dim - 1), np.nan)}
    for c in getattr(solver, "constraints", None) or []:
        if not hasattr(c, "get_active_set"):
            continue
        u = constraint_u(solver.dof_map, c, solver.u)
        if not hasattr(c, "nodal_output"):
            warnings.warn(f"contact '{getattr(c, 'name', '')}' ({type(c).__name__}) has no nodal output: the "
                          "contact stresses of its closed nodes are written as NaN", UserWarning)
            closed = [row[n] for n in c.get_active_set(u) if n in row]
            data["CSTATUS"][closed] = np.maximum(data["CSTATUS"][closed], 1.0)
            data["CPRESS"][closed] = data["CSHEAR"][closed] = np.nan
            continue
        out = c.nodal_output(u)
        keep = np.array([n in row for n in out.node_ids], dtype=bool)
        at = np.array([row[n] for n in out.node_ids[keep]], dtype=np.int64)
        data["CPRESS"][at] += out.pressure[keep]
        data["COPEN"][at] = np.fmin(data["COPEN"][at], out.opening[keep])
        status = np.where(out.pressure > 0.0, np.where(out.sliding, 2.0, 1.0), 0.0)
        data["CSTATUS"][at] = np.maximum(data["CSTATUS"][at], status[keep])
        data["CSHEAR"][at] += np.nan if out.shear is None else out.shear[keep]
        if out.slip is not None:
            data["CSLIP"][at] = np.where(np.isnan(out.slip[keep]), data["CSLIP"][at], out.slip[keep])

    text = {"CPRESS": "Contact pressure", "COPEN": "Contact opening",
            "CSTATUS": "Contact status (0=Open, 1=Stick/closed, 2=Slip)",
            "CSHEAR": "Frictional shear stress", "CSLIP": "Contact slip"}
    res = {}
    for name in wanted:
        vector = name in ("CSHEAR", "CSLIP")
        scalar = not vector or dim == 2
        res[name] = FieldOutput(name, text[name], FieldType.SCALAR if scalar else FieldType.VECTOR, FieldPosition.NODES,
                                data[name].ravel() if scalar else data[name], labels,
                                component_labels=tuple(f"{name}{i + 1}" for i in range(dim - 1)) if vector else (name,))
    return res
