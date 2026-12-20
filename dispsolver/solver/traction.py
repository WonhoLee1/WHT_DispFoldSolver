"""
traction.py
===========
Surface traction (distributed pressure) for 2D elements.

Abaqus DLOAD/DSLOAD counterpart.

Q4 face numbering (Abaqus convention):
    Face 1: nodes 1-2 (y=min edge)
    Face 2: nodes 2-3 (x=max edge)
    Face 3: nodes 3-4 (y=max edge)
    Face 4: nodes 4-1 (x=min edge)

T3 face numbering:
    Face 1: nodes 1-2
    Face 2: nodes 2-3
    Face 3: nodes 3-1
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


# ------------------------------------------------------------------
# Face node index mapping
# ------------------------------------------------------------------

_Q4_FACE_NODES: Dict[int, List[int]] = {
    1: [0, 1],
    2: [1, 2],
    3: [2, 3],
    4: [3, 0],
}
_Q4_FACE_NODES_STR: Dict[str, List[int]] = {
    "P1": [0, 1], "S1": [0, 1],
    "P2": [1, 2], "S2": [1, 2],
    "P3": [2, 3], "S3": [2, 3],
    "P4": [3, 0], "S4": [3, 0],
}
_Q8_FACE_NODES_STR: Dict[str, List[int]] = {
    "P1": [0, 1, 4], "S1": [0, 1, 4],
    "P2": [1, 2, 5], "S2": [1, 2, 5],
    "P3": [2, 3, 6], "S3": [2, 3, 6],
    "P4": [3, 0, 7], "S4": [3, 0, 7],
}

_T3_FACE_NODES: Dict[int, List[int]] = {
    1: [0, 1],
    2: [1, 2],
    3: [2, 0],
}
_T3_FACE_NODES_STR: Dict[str, List[int]] = {
    "P1": [0, 1], "S1": [0, 1],
    "P2": [1, 2], "S2": [1, 2],
    "P3": [2, 0], "S3": [2, 0],
}


def _face_lookup(table: Dict[str, List[int]], face: str, elem_type: str) -> List[int]:
    """Face label -> local node indices; an unknown label raises (it used to
    silently become face 1)."""
    try:
        return table[face.upper()]
    except KeyError:
        raise ValueError(
            f"pressure face {face!r} is not a face of element type {elem_type!r} "
            f"(valid: {sorted(table)})") from None


def _resolve_face_indices(face: str | int, elem_type: str) -> List[int]:
    """Return element-local node indices for the given face."""
    et_upper = elem_type.upper()
    if et_upper in ("CPE8", "CPS8", "CAX8", "CPE8R", "CPS8R", "CAX8R", "CPE8H", "CPS8H", "CAX8H", "Q8", "Q8R"):
        if isinstance(face, str):
            return _face_lookup(_Q8_FACE_NODES_STR, face, elem_type)
        return [0, 1, 4]
    elif et_upper in ("QUAD4", "CPE4", "CPS4", "CAX4", "CPE4R", "CPS4R", "CAX4R", "CPE4I", "CPS4I", "CPE4H", "CPS4H", "S4R", "S4", "CPE4_CR", "CPE4I_CR", "CPE4R_CR", "CPE4H_CR", "Q4", "Q4_EAS", "Q4_REDUCED"):
        if isinstance(face, str):
            return _face_lookup(_Q4_FACE_NODES_STR, face, elem_type)
        return _Q4_FACE_NODES.get(face, [0, 1])
    elif et_upper in ("TRIA3", "CPE3", "CPS3", "CAX3", "T3", "CST", "CPE3H", "CPS3H"):
        if isinstance(face, str):
            return _face_lookup(_T3_FACE_NODES_STR, face, elem_type)
        return _T3_FACE_NODES.get(face, [0, 1])
    else:
        # Fallback based on 4-node quad default
        if isinstance(face, str):
            return _face_lookup(_Q4_FACE_NODES_STR, face, elem_type)
        return _Q4_FACE_NODES.get(face, [0, 1])


# ------------------------------------------------------------------
# Follower pressure on one face
# ------------------------------------------------------------------
# f_i = p * integral of N_i (-y', x') d(xi), with x = X + u along the face and p > 0 pushing on the element whose
# nodes run counter-clockwise.  x' = sum_j N_j' x_j, so only A_ij = integral of N_i N_j' is needed; nodes are
# (first, second) or (first, second, mid-edge).
_EDGE = {4: np.array([[-1 / 2, 1 / 2], [-1 / 2, 1 / 2]]),
         6: np.array([[-1 / 2, -1 / 6, 2 / 3], [1 / 6, 1 / 2, -2 / 3], [-2 / 3, 2 / 3, 0.0]])}


def compute_face_forces(u_face: np.ndarray, X_face: np.ndarray,
                        pressure: float) -> np.ndarray:
    """Nodal forces [f1x, f1y, f2x, f2y(, f3x, f3y)] of a pressure (positive = compression) on one element face,
    from the displacements and initial coordinates of its 2 or 3 nodes in the same order."""
    x = (np.asarray(X_face, dtype=np.float64) + np.asarray(u_face, dtype=np.float64)).reshape(-1, 2)
    Ax = _EDGE[x.size] @ x
    return pressure * np.column_stack([-Ax[:, 1], Ax[:, 0]]).ravel()


def compute_face_stiffness(u_face: np.ndarray, X_face: np.ndarray,
                           pressure: float) -> np.ndarray:
    """K = -df/du of compute_face_forces. It is not symmetric: only the sum over a closed surface is."""
    A = _EDGE[np.asarray(X_face).size]
    return pressure * np.kron(A, np.array([[0.0, 1.0], [-1.0, 0.0]]))


# ------------------------------------------------------------------
# SurfaceTraction config class
# ------------------------------------------------------------------

class SurfaceTraction:
    """Configuration for a distributed pressure load on an element set.

    Stores the pressure magnitude and maps element-local face nodes
    to global DOF indices during assembly.

    Parameters
    ----------
    elset_name : str
        Name of the element set to apply pressure to.
    face : str or int
        Face identifier (e.g., "P3", 3 for Q4 face 3).
    pressure : float
        Pressure magnitude (positive = compression).
    amplitude_name : str, optional
        Name of Amplitude to scale pressure over time.
    """

    def __init__(self, elset_name: str, face: str | int,
                 pressure: float, amplitude_name: Optional[str] = None):
        self.elset_name = elset_name
        self.face = face
        self.base_pressure = float(pressure)
        self.amplitude_name = amplitude_name

    @classmethod
    def from_config(cls, config: dict) -> "SurfaceTraction":
        """Create from a config dict (produced by ModelBuilder)."""
        return cls(
            elset_name=config["elset"],
            face=config["face"],
            pressure=config["pressure"],
            amplitude_name=config.get("amplitude_name"),
        )

    def pressure_at(self, t: float, amplitude_map: Optional[dict] = None) -> float:
        """Get pressure at time t, scaled by amplitude if applicable."""
        if self.amplitude_name and amplitude_map:
            amp = amplitude_map.get(self.amplitude_name)
            if amp:
                return self.base_pressure * amp.value_at(t)
        return self.base_pressure

    def assemble_forces_and_stiffness(
        self,
        mesh,
        u: np.ndarray,
        pressure: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute and assemble nodal forces and tangent stiffness.

        Parameters
        ----------
        mesh : Mesh
            The mesh (must have element_sets defined).
        u : (n_dofs,) np.ndarray
            Current displacement vector.
        pressure : float
            Current pressure magnitude (already amplitude-scaled).

        Returns
        -------
        f_global : (n_dofs,) np.ndarray
            Global force vector contribution (zeros + assembled).
        K_global : (n_dofs_reduced, n_dofs_reduced) np.ndarray
            Global stiffness contribution (zeros + assembled as dense for now).
        """
        n_dofs = len(u)

        # Get element IDs in this set or single element ID
        elem_ids = set()
        found = False
        if self.elset_name in mesh.element_sets:
            elem_ids = mesh.element_sets[self.elset_name]
            found = True
        elif isinstance(self.elset_name, int) or (isinstance(self.elset_name, str) and self.elset_name.isdigit()):
            eid = int(self.elset_name)
            if eid in mesh.elements:
                elem_ids = {eid}
                found = True
        if not found:
            # Used to apply the pressure to EVERY element of the mesh.
            raise ValueError(
                f"SurfaceTraction: region {self.elset_name!r} is not an element set (or element id) "
                f"of the mesh; the pressure cannot be placed on the model")

        f_global = np.zeros(n_dofs, dtype=np.float64)
        # For stiffness, we use a dict-based sparse approach
        K_data: Dict[Tuple[int, int], float] = {}

        nid_to_idx = mesh.node_id_to_index()
        face_indices = _resolve_face_indices(self.face, "QUAD4")

        for eid in elem_ids:
            elem = mesh.elements.get(eid)
            if elem is None:
                continue

            elem_type = elem.elem_type
            face_idx = _resolve_face_indices(self.face, elem_type)

            # Get face node IDs
            face_nids = [elem.node_ids[i] for i in face_idx]

            # Get current displacements of face nodes
            dofs = []
            for nid in face_nids:
                idx = nid_to_idx[nid]
                dofs.append(2 * idx)
                dofs.append(2 * idx + 1)
            u_face = u[dofs]

            # Get initial coordinates of face nodes
            X_face = []
            for nid in face_nids:
                node = mesh.nodes[nid]
                if hasattr(node, "x"):
                    X_face.extend([node.x, node.y])
                elif hasattr(node, "coords"):
                    X_face.extend([node.coords[0], node.coords[1]])
                else:
                    X_face.extend([float(node[0]), float(node[1])])

            u_face_arr = np.array(u_face, dtype=np.float64)
            X_face_arr = np.array(X_face, dtype=np.float64)

            f_face = compute_face_forces(u_face_arr, X_face_arr, pressure)

            # Assemble
            for i, dof_i in enumerate(dofs):
                f_global[dof_i] += f_face[i]

        return f_global, {}  # stiffness dict placeholder

    def __repr__(self) -> str:
        return (
            f"SurfaceTraction(elset={self.elset_name}, "
            f"face={self.face}, p={self.base_pressure})"
        )
