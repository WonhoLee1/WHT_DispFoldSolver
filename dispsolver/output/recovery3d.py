"""recovery3d.py
==============
Field recovery engine for 3D elements (Cauchy stress S, Strain E/LE, PEEQ, SENER).
Supports Centroid, Integration Points, and Nodal Extrapolation/Averaging.
"""

from __future__ import annotations
import warnings
from typing import Any, Dict, List, Optional, Tuple, Set
import numpy as np

from dispsolver.material3d.numba_materials import material_dispatch_3d
from dispsolver.model.element_catalog import KERNELS as _KERNELS_3D
from dispsolver.model.element_catalog import THERMAL_STRAIN_KERNELS_3D as _THERMAL_KERNELS_3D
from dispsolver.output.peeq import element_peeq, warn_unsupported_variables
from dispsolver.output.variables import FieldPosition, FieldType
from dispsolver.output.contact_fields import recover_contact_fields
from dispsolver.output.field_data import FieldOutput
from dispsolver.element2d import local_line_search as line_search
from dispsolver.element3d.hyperelastic_eas_numba import element_cauchy
from dispsolver.model.element_catalog import KERNELS as _KERNELS

_TET4_TYPES = {"C3D4", "C3D4_ANP", "ANP"}
_HEX8_TYPES = {"C3D8", "C3D8R", "C3D8_CR", "C3D8I", "C3D8H"}
_TET10_TYPES = {"C3D10", "C3D10M", "C3D10_MODIFIED"}
_WEDGE6_TYPES = {"C3D6", "C3D6_WEDGE", "WEDGE6"}
_HEX8_FBAR_TYPES = {"C3D8_FBAR"}

_TET4_DN_DXI = np.array([
    [-1.0, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def _hex8_shape_derivs_centroid() -> np.ndarray:
    xi = eta = zeta = 0.0
    dN_dxi = np.array([
        -0.125 * (1.0 - eta) * (1.0 - zeta),
         0.125 * (1.0 - eta) * (1.0 - zeta),
         0.125 * (1.0 + eta) * (1.0 - zeta),
        -0.125 * (1.0 + eta) * (1.0 - zeta),
        -0.125 * (1.0 - eta) * (1.0 + zeta),
         0.125 * (1.0 - eta) * (1.0 + zeta),
         0.125 * (1.0 + eta) * (1.0 + zeta),
        -0.125 * (1.0 + eta) * (1.0 + zeta),
    ], dtype=np.float64)
    dN_deta = np.array([
        -0.125 * (1.0 - xi) * (1.0 - zeta),
        -0.125 * (1.0 + xi) * (1.0 - zeta),
         0.125 * (1.0 + xi) * (1.0 - zeta),
         0.125 * (1.0 - xi) * (1.0 - zeta),
        -0.125 * (1.0 - xi) * (1.0 + zeta),
        -0.125 * (1.0 + xi) * (1.0 + zeta),
         0.125 * (1.0 + xi) * (1.0 + zeta),
         0.125 * (1.0 - xi) * (1.0 + zeta),
    ], dtype=np.float64)
    dN_dzeta = np.array([
        -0.125 * (1.0 - xi) * (1.0 - eta),
        -0.125 * (1.0 + xi) * (1.0 - eta),
        -0.125 * (1.0 + xi) * (1.0 + eta),
        -0.125 * (1.0 - xi) * (1.0 + eta),
         0.125 * (1.0 - xi) * (1.0 - eta),
         0.125 * (1.0 + xi) * (1.0 - eta),
         0.125 * (1.0 + xi) * (1.0 + eta),
         0.125 * (1.0 - xi) * (1.0 + eta),
    ], dtype=np.float64)
    return np.vstack([dN_dxi, dN_deta, dN_dzeta])


_HEX8_DN_DXI_CENTROID = _hex8_shape_derivs_centroid()


def recover_3d_fields(
    solver: Any,
    requested_vars: Sequence[str],
    position: FieldPosition = FieldPosition.INTEGRATION_POINTS
) -> Dict[str, FieldOutput]:
    """Recover requested field outputs from a converged 3D solver state."""
    warn_unsupported_variables(requested_vars)
    res: Dict[str, FieldOutput] = {}
    mesh = solver.mesh
    n_nodes = len(mesh.nodes)
    nid_to_idx = mesh.node_id_to_index()
    node_labels = np.array(sorted(nid_to_idx, key=nid_to_idx.get), dtype=np.int32)  # in row order
    u = solver.dof_map.gather_translational(solver.u)  # dim * node + d, whatever the global numbering
    elements_list = list(mesh.elements.values())
    n_elems = len(elements_list)

    # 1. Nodal Displacement Field 'U'
    if "U" in requested_vars or "COORD" in requested_vars:
        u_arr = u.reshape(-1, 3)
        if "U" in requested_vars:
            res["U"] = FieldOutput(
                name="U",
                description="Spatial displacement",
                field_type=FieldType.VECTOR,
                position=FieldPosition.NODES,
                data=u_arr,
                labels=node_labels,
                component_labels=("U1", "U2", "U3")
            )
        if "COORD" in requested_vars:
            x0 = mesh.nodes_array()
            coords = x0 + u_arr
            res["COORD"] = FieldOutput(
                name="COORD",
                description="Current coordinates",
                field_type=FieldType.VECTOR,
                position=FieldPosition.NODES,
                data=coords,
                labels=node_labels,
                component_labels=("COORD1", "COORD2", "COORD3")
            )

    # 2. Reaction Force 'RF'
    if "RF" in requested_vars and hasattr(solver, "f_int") and getattr(solver, "f_int") is not None:
        # At equilibrium, RF = F_int - F_ext on constrained nodes
        reaction = np.zeros(solver.num_dofs)
        fixed = list(getattr(solver, "fixed_dofs", ()))
        reaction[fixed] = solver.f_int[fixed]
        rf_arr = solver.dof_map.gather_translational(reaction).reshape(n_nodes, 3)
        res["RF"] = FieldOutput(
            name="RF",
            description="Reaction force",
            field_type=FieldType.VECTOR,
            position=FieldPosition.NODES,
            data=rf_arr,
            labels=node_labels,
            component_labels=("RF1", "RF2", "RF3")
        )

    # 3. Element Tensors & Invariants: Stress 'S', 'MISES', 'MAXP', 'MIDP', 'MINP', 'PRESS', 'LE', 'E', 'PEEQ'
    need_s = "S" in requested_vars
    need_mises = "MISES" in requested_vars
    need_maxp = "MAXP" in requested_vars
    need_midp = "MIDP" in requested_vars
    need_minp = "MINP" in requested_vars
    need_press = "PRESS" in requested_vars
    need_stress = need_s or need_mises or need_maxp or need_midp or need_minp or need_press

    need_le = "LE" in requested_vars
    need_e = "E" in requested_vars
    need_peeq = "PEEQ" in requested_vars

    if need_stress or need_le or need_e or need_peeq:
        s_data = np.full((n_elems, 6), np.nan, dtype=np.float64)
        le_data = np.full((n_elems, 6), np.nan, dtype=np.float64)
        e_data = np.full((n_elems, 6), np.nan, dtype=np.float64)
        peeq_data = np.zeros(n_elems, dtype=np.float64)
        elem_labels = np.array([el.id for el in elements_list], dtype=np.int32)

        elem_mat_types = getattr(solver, "elem_mat_types", np.zeros(n_elems, dtype=np.int32))
        elem_props = getattr(solver, "elem_props", np.zeros((n_elems, 10), dtype=np.float64))
        elem_sdvs = getattr(solver, "elem_sdvs", None)
        elem_kernel = _element_kernel_map_3d(solver, elements_list)
        if need_peeq:
            peeq_data = element_peeq(solver, elements_list, elem_kernel, 3)
        nlgeom = bool(getattr(solver, "nlgeom", False))
        elem_stress_init = getattr(solver, "elem_stress_init", None)
        thermal_stress_rows = None
        thermal_strain_rows = None
        if hasattr(solver, "element_thermal_stress"):
            T_conv = np.array(solver.nodal_temperature, dtype=np.float64, copy=True)
            thermal_strain_rows = solver.element_thermal_strain(T_conv)
            thermal_stress_rows = solver.element_thermal_stress(T_conv)

        # per-element controls rows (hybrid/distortion decode mirrors the kernels)
        elem_controls = getattr(solver, "elem_controls", None)

        for e_idx, el in enumerate(elements_list):
            F = _compute_element_centroid_F(el, u, mesh, nid_to_idx)
            S_rec = E_rec = LE_rec = None
            if need_stress or need_e or need_le:
                S_rec, E_rec, LE_rec = _recover_element_cauchy_3d(
                    el, e_idx, u, mesh, nid_to_idx,
                    elem_mat_types, elem_props, elem_sdvs,
                    elem_kernel.get(e_idx, None), nlgeom,
                    elem_controls[e_idx] if elem_controls is not None else None, solver,
                    thermal_strain_rows)
            if need_stress:
                if S_rec is not None:
                    # *INITIAL CONDITIONS, TYPE=STRESS (A13-1): the kernels add
                    # s0 to their Gauss stress in the element frame ("native")
                    # or assemble its force on the element-frame reference
                    # coords and rotate ("added") -- either way s0 rotates with
                    # the element from t=0, so the output contribution is
                    # R s0 R^T.  Storage (post model swap) is std order
                    # [11,22,33,12,23,31]; output is Abaqus order.
                    k_id = elem_kernel.get(e_idx, None)
                    add_out = None
                    if (elem_stress_init is not None and k_id is not None
                            and _KERNELS_3D[3][k_id].initial_stress):
                        s0_rows = np.asarray(elem_stress_init[e_idx], dtype=np.float64)
                        s0 = s0_rows.reshape(-1, 6).mean(axis=0)
                        if np.all(np.isfinite(s0)) and np.any(s0 != 0.0):
                            R0 = _element_initial_rotation_3d(
                                el, u, mesh, nid_to_idx, k_id, nlgeom)
                            add_out = _out6(R0 @ _tensor_std(s0) @ R0.T)
                    if (k_id is not None and k_id in _THERMAL_KERNELS_3D and k_id not in (1, 16)
                            and thermal_stress_rows is not None):
                        sth = thermal_stress_rows[e_idx]
                        if np.all(np.isfinite(sth)) and np.any(sth != 0.0):
                            R0 = _element_initial_rotation_3d(
                                el, u, mesh, nid_to_idx, k_id, nlgeom)
                            sth_out = _out6(R0 @ _tensor_std(sth) @ R0.T)
                            add_out = sth_out if add_out is None else add_out + sth_out
                    if add_out is not None:
                        S_rec = np.asarray(S_rec, dtype=np.float64) + add_out
                    s_data[e_idx] = S_rec
                else:
                    _warn_once_3d(f"stress:{getattr(el, 'elem_type', '?')}",
                                  "recovery3d: material stress failed for element type "
                                  f"{getattr(el, 'elem_type', '?')!r}; S is NaN")

            if need_e and E_rec is not None:
                e_data[e_idx] = E_rec
            elif need_e and F is not None:
                C = F.T @ F
                E_mat = 0.5 * (C - np.eye(3))
                e_data[e_idx] = [E_mat[0, 0], E_mat[1, 1], E_mat[2, 2], 2.0 * E_mat[0, 1], 2.0 * E_mat[0, 2], 2.0 * E_mat[1, 2]]
            elif need_e:
                _warn_once_3d(f"grad:{getattr(el, 'elem_type', '?')}",
                              "recovery3d: no gradient for element type "
                              f"{getattr(el, 'elem_type', '?')!r}; E is NaN")

            if need_le and LE_rec is not None:
                le_data[e_idx] = LE_rec
            elif need_le and F is not None:
                C = F.T @ F
                vals, vecs = np.linalg.eigh(C)
                vals = np.maximum(vals, 1e-12)
                logC = vecs @ np.diag(np.log(vals)) @ vecs.T
                LE_mat = 0.5 * logC
                le_data[e_idx] = [LE_mat[0, 0], LE_mat[1, 1], LE_mat[2, 2], 2.0 * LE_mat[0, 1], 2.0 * LE_mat[0, 2], 2.0 * LE_mat[1, 2]]
            elif need_le:
                _warn_once_3d(f"grad:{getattr(el, 'elem_type', '?')}",
                              "recovery3d: no gradient for element type "
                              f"{getattr(el, 'elem_type', '?')!r}; LE is NaN")


        # Compute derived stress invariants if needed
        if need_mises:
            s11, s22, s33 = s_data[:, 0], s_data[:, 1], s_data[:, 2]
            s12, s13, s23 = s_data[:, 3], s_data[:, 4], s_data[:, 5]
            mises_sq = 0.5 * ((s11 - s22)**2 + (s22 - s33)**2 + (s33 - s11)**2) + 3.0 * (s12**2 + s13**2 + s23**2)
            mises_data = np.sqrt(np.maximum(mises_sq, 0.0))

        if need_maxp or need_midp or need_minp:
            maxp_data = np.zeros(n_elems, dtype=np.float64)
            midp_data = np.zeros(n_elems, dtype=np.float64)
            minp_data = np.zeros(n_elems, dtype=np.float64)
            for i in range(n_elems):
                s = s_data[i]
                tensor = np.array([
                    [s[0], s[3], s[4]],
                    [s[3], s[1], s[5]],
                    [s[4], s[5], s[2]]
                ], dtype=np.float64)
                eigvals = np.linalg.eigvalsh(tensor)
                maxp_data[i] = eigvals[2]
                midp_data[i] = eigvals[1]
                minp_data[i] = eigvals[0]

        if need_press:
            press_data = -(s_data[:, 0] + s_data[:, 1] + s_data[:, 2]) / 3.0

        # Check if nodal averaging requested
        if position == FieldPosition.NODES:
            # Extrapolate/Average to nodes
            if need_s:
                nodal_s = _average_element_to_nodes(s_data, elements_list, n_nodes, nid_to_idx)
                res["S"] = FieldOutput("S", "Cauchy stress (Nodal)", FieldType.TENSOR_3D_FULL, FieldPosition.NODES, nodal_s, node_labels)
            if need_mises:
                nodal_mises = _average_element_to_nodes(mises_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MISES"] = FieldOutput("MISES", "Von Mises equivalent stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_mises.flatten(), node_labels, component_labels=("MISES",))
            if need_maxp:
                nodal_maxp = _average_element_to_nodes(maxp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MAXP"] = FieldOutput("MAXP", "Maximum principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_maxp.flatten(), node_labels, component_labels=("MAXP",))
            if need_midp:
                nodal_midp = _average_element_to_nodes(midp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MIDP"] = FieldOutput("MIDP", "Intermediate principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_midp.flatten(), node_labels, component_labels=("MIDP",))
            if need_minp:
                nodal_minp = _average_element_to_nodes(minp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MINP"] = FieldOutput("MINP", "Minimum principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_minp.flatten(), node_labels, component_labels=("MINP",))
            if need_press:
                nodal_press = _average_element_to_nodes(press_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["PRESS"] = FieldOutput("PRESS", "Hydrostatic pressure (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_press.flatten(), node_labels, component_labels=("PRESS",))
            if need_le:
                nodal_le = _average_element_to_nodes(le_data, elements_list, n_nodes, nid_to_idx)
                res["LE"] = FieldOutput("LE", "Logarithmic strain (Nodal)", FieldType.TENSOR_3D_FULL, FieldPosition.NODES, nodal_le, node_labels)
            if need_e:
                nodal_e = _average_element_to_nodes(e_data, elements_list, n_nodes, nid_to_idx)
                res["E"] = FieldOutput("E", "Strain (Nodal)", FieldType.TENSOR_3D_FULL, FieldPosition.NODES, nodal_e, node_labels)
            if need_peeq:
                nodal_peeq = _average_element_to_nodes(peeq_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["PEEQ"] = FieldOutput("PEEQ", "Equivalent plastic strain (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_peeq.flatten(), node_labels)
        else:
            # Centroid / Element output
            if need_s:
                res["S"] = FieldOutput("S", "Cauchy stress", FieldType.TENSOR_3D_FULL, FieldPosition.CENTROID, s_data, elem_labels)
            if need_mises:
                res["MISES"] = FieldOutput("MISES", "Von Mises equivalent stress", FieldType.SCALAR, FieldPosition.CENTROID, mises_data, elem_labels, component_labels=("MISES",))
            if need_maxp:
                res["MAXP"] = FieldOutput("MAXP", "Maximum principal stress", FieldType.SCALAR, FieldPosition.CENTROID, maxp_data, elem_labels, component_labels=("MAXP",))
            if need_midp:
                res["MIDP"] = FieldOutput("MIDP", "Intermediate principal stress", FieldType.SCALAR, FieldPosition.CENTROID, midp_data, elem_labels, component_labels=("MIDP",))
            if need_minp:
                res["MINP"] = FieldOutput("MINP", "Minimum principal stress", FieldType.SCALAR, FieldPosition.CENTROID, minp_data, elem_labels, component_labels=("MINP",))
            if need_press:
                res["PRESS"] = FieldOutput("PRESS", "Hydrostatic pressure", FieldType.SCALAR, FieldPosition.CENTROID, press_data, elem_labels, component_labels=("PRESS",))
            if need_le:
                res["LE"] = FieldOutput("LE", "Logarithmic strain", FieldType.TENSOR_3D_FULL, FieldPosition.CENTROID, le_data, elem_labels)
            if need_e:
                res["E"] = FieldOutput("E", "Strain", FieldType.TENSOR_3D_FULL, FieldPosition.CENTROID, e_data, elem_labels)
            if need_peeq:
                res["PEEQ"] = FieldOutput("PEEQ", "Equivalent plastic strain", FieldType.SCALAR, FieldPosition.CENTROID, peeq_data, elem_labels)

    # 4. Contact Variables: CPRESS, COPEN, CSHEAR, CSTATUS, CSLIP
    res.update(recover_contact_fields(solver, requested_vars, 3))

    return res


_WARNED_3D: set = set()


def _warn_once_3d(key: str, msg: str) -> None:
    if key in _WARNED_3D:
        return
    _WARNED_3D.add(key)
    warnings.warn(msg, UserWarning, stacklevel=3)


def _compute_element_centroid_F(el: Any, u: np.ndarray, mesh: Any, nid_to_idx: Dict[int, int]) -> Optional[np.ndarray]:
    """Compute deformation gradient F at element centroid."""
    et = el.elem_type.upper()
    n_nodes = len(el.node_ids)
    coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y, mesh.nodes[nid].z] for nid in el.node_ids], dtype=np.float64)

    if et in _HEX8_TYPES or et in _HEX8_FBAR_TYPES or (n_nodes == 8 and et.startswith(("C3D", "SOLID_SHELL"))):
        dN_dxi = _HEX8_DN_DXI_CENTROID
    elif et in _TET4_TYPES or (n_nodes == 4 and et.startswith("C3D")):
        dN_dxi = _TET4_DN_DXI
    else:
        # Unsupported topology (C3D20, shells, ...): NaN downstream, never a
        # silent identity gradient.
        return None

    J0 = dN_dxi @ coords
    detJ0 = float(np.linalg.det(J0))
    if detJ0 <= 0.0:
        return None
    invJ0 = np.linalg.inv(J0)
    dN_dX = invJ0 @ dN_dxi  # (3, n_nodes)

    u_elem = np.zeros((n_nodes, 3), dtype=np.float64)
    for a, nid in enumerate(el.node_ids):
        i3 = nid_to_idx[nid]
        u_elem[a] = u[3 * i3: 3 * i3 + 3]

    F = np.eye(3, dtype=np.float64)
    for a in range(n_nodes):
        F += np.outer(u_elem[a], dN_dX[:, a])

    return F


def _element_kernel_map_3d(solver: Any, elements_list: List[Any]) -> Dict[int, int]:
    """Map element position -> kernel id from the solver's own dispatch groups."""
    out: Dict[int, int] = {}
    try:
        groups = getattr(solver, "elem_kernel_groups", None)
        if groups:
            for g_key, rows in groups.items():
                k = g_key[0] if isinstance(g_key, (tuple, list)) else g_key
                for r in np.asarray(rows).ravel().tolist():
                    out[int(r)] = int(k)
    except Exception:
        pass
    return out


_GP1 = 1.0 / np.sqrt(3.0)
_GP8 = np.array([[x, y, z] for x in (-_GP1, _GP1)
                 for y in (-_GP1, _GP1) for z in (-_GP1, _GP1)], dtype=np.float64)


def _hex8_shape_derivs(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Natural derivatives dN/d(xi,eta,zeta), shape (3, 8) -- kernel parity."""
    dN = np.zeros((3, 8), dtype=np.float64)
    for a, (sx, sy, sz) in enumerate([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                      (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]):
        dN[0, a] = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta)
        dN[1, a] = 0.125 * sy * (1 + sx * xi) * (1 + sz * zeta)
        dN[2, a] = 0.125 * sz * (1 + sx * xi) * (1 + sy * eta)
    return dN


def _hex8_B24(dNdx: np.ndarray) -> np.ndarray:
    """Full 6x24 B matrix from physical derivatives -- kernel parity."""
    B = np.zeros((6, 24), dtype=np.float64)
    for a in range(8):
        B[0, 3 * a + 0] = dNdx[0, a]
        B[1, 3 * a + 1] = dNdx[1, a]
        B[2, 3 * a + 2] = dNdx[2, a]
        B[3, 3 * a + 0] = dNdx[1, a]
        B[3, 3 * a + 1] = dNdx[0, a]
        B[4, 3 * a + 1] = dNdx[2, a]
        B[4, 3 * a + 2] = dNdx[1, a]
        B[5, 3 * a + 0] = dNdx[2, a]
        B[5, 3 * a + 2] = dNdx[0, a]
    return B


def _rotation_3d_triad(coords_ref: np.ndarray, coords_curr: np.ndarray) -> np.ndarray:
    """Numpy mirror of ``compute_element_rotation_3d`` (symmetric edge triads)."""
    vx = (coords_curr[1] - coords_curr[0] + coords_curr[2] - coords_curr[3]
          + coords_curr[5] - coords_curr[4] + coords_curr[6] - coords_curr[7])
    vy = (coords_curr[3] - coords_curr[0] + coords_curr[2] - coords_curr[1]
          + coords_curr[7] - coords_curr[4] + coords_curr[6] - coords_curr[5])
    Vx = (coords_ref[1] - coords_ref[0] + coords_ref[2] - coords_ref[3]
          + coords_ref[5] - coords_ref[4] + coords_ref[6] - coords_ref[7])
    Vy = (coords_ref[3] - coords_ref[0] + coords_ref[2] - coords_ref[1]
          + coords_ref[7] - coords_ref[4] + coords_ref[6] - coords_ref[5])

    def _triad(vx_, vy_):
        n1 = float(np.linalg.norm(vx_)) + 1e-15
        r1 = vx_ / n1
        r3 = np.cross(r1, vy_)
        r3 = r3 / (float(np.linalg.norm(r3)) + 1e-15)
        r2 = np.cross(r3, r1)
        return np.column_stack([r1, r2, r3])

    return _triad(vx, vy) @ _triad(Vx, Vy).T


def _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, n_gp):
    if elem_mat_types is None or elem_props is None:
        return None
    try:
        mat_type = int(np.asarray(elem_mat_types).reshape(-1)[e_idx])
        props = np.array(np.asarray(elem_props)[e_idx], dtype=np.float64).copy()
    except Exception:
        return None
    sdvs: List[np.ndarray] = []
    for q in range(n_gp):
        if elem_sdvs is not None:
            try:
                sdvs.append(np.array(np.asarray(elem_sdvs)[e_idx, q], dtype=np.float64).copy())
                continue
            except Exception:
                pass
        sdvs.append(np.zeros(8, dtype=np.float64))
    return mat_type, props, sdvs


# ---------------------------------------------------------------------------
# Voigt order conversions -- SINGLE SOURCE (task3 item 1).
# Kernels/material dispatch order ("std"): [11, 22, 33, 12, 23, 31].
# Abaqus output order ("out"):                [11, 22, 33, 12, 13, 23].
# C3D8R kernel order (its B0 rows):           [11, 22, 33, 23, 31, 12]
#   (verified empirically 2026-12-17: gamma12 -> SDV slot5, gamma23 -> slot3,
#    gamma31 -> slot4; cyclic permutation of the std shear slots).
# ---------------------------------------------------------------------------

def _tensor_std(S: np.ndarray) -> np.ndarray:
    """Tensor from a std-order Voigt vector [11,22,33,12,23,31]."""
    return np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])


def _tensor_out(S: np.ndarray) -> np.ndarray:
    """Tensor from an output-order Voigt vector [11,22,33,12,13,23]."""
    return np.array([[S[0], S[3], S[4]], [S[3], S[1], S[5]], [S[4], S[5], S[2]]])


def _out6(T: np.ndarray) -> np.ndarray:
    """Output-order Voigt vector [11,22,33,12,13,23] from a tensor."""
    return np.array([T[0, 0], T[1, 1], T[2, 2], T[0, 1], T[0, 2], T[1, 2]])


def _rotate_out6(S_out: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate an output-order Cauchy vector: R S R^T (single conversion site)."""
    return _out6(R @ _tensor_out(S_out) @ R.T)


def _push_cauchy_3d(S_voigt: np.ndarray, F: np.ndarray) -> Optional[np.ndarray]:
    """PK2 (std order) -> Cauchy (output order) via F S F^T / detF."""
    detF = float(np.linalg.det(F))
    if not np.isfinite(detF) or detF <= 0.0:
        return None
    sg = (F @ _tensor_std(S_voigt) @ F.T) / detF
    return _out6(sg)


def _push_pk1_3d(S_voigt: np.ndarray, F: np.ndarray) -> Optional[np.ndarray]:
    """PK1 (std order) -> Cauchy (output order) via S F^T / detF.

    The C3D8R kernel assembles f = int B0^T s dV with B0 on the REFERENCE
    config, so its material stress plays the role of PK1; the Cauchy output
    is sigma = P F^T / J.
    """
    detF = float(np.linalg.det(F))
    if not np.isfinite(detF) or detF <= 0.0:
        return None
    sg = (_tensor_std(S_voigt) @ F.T) / detF
    return _out6(sg)


def _element_initial_rotation_3d(el: Any, u: np.ndarray, mesh: Any,
                                 nid_to_idx: Dict[int, int], kernel: Any,
                                 nlgeom: bool) -> np.ndarray:
    """Frame the element's initial stress is carried in (A13-1).

    The kernels add s0 to their Gauss stress in the element frame ("native")
    or assemble its force on the element-frame reference coords and rotate
    ("added") -- either way s0 rotates with the element from t=0, so the
    output contribution is R s0 R^T with:
      R = triad frame     for the dedicated co-rotational hex kernels
                          k = 1 (C3D8), 2 (C3D8H), 11 (C3D8I CR EAS),
                          13 (C3D8R), 20 (C3D8IH),
      R = Kabsch frame    for the generic CR-wrapped small-strain kernels
                          k = 4 (C3D10M), 5 (C3D10), 6 (C3D4), 7 (C3D6),
                          15 (C3D20) under NLGEOM,
      R = I               otherwise (small-strain variants run unrotated).
    """
    n_nodes = len(getattr(el, "node_ids", []))
    if kernel in (1, 2, 11, 13, 20) and n_nodes == 8:
        try:
            coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
            return _rotation_3d_triad(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return np.eye(3)
    if kernel in (4, 5, 6, 7, 15) and nlgeom and n_nodes in (4, 6, 10, 20):
        try:
            coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
            return _kabsch_R(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return np.eye(3)
    return np.eye(3)


def _wavg_3d(stresses: List[np.ndarray], weights: List[float]) -> Optional[np.ndarray]:
    tot = float(sum(weights))
    if not np.isfinite(tot) or tot <= 0.0:
        return None
    acc = np.zeros(6)
    for s, w in zip(stresses, weights):
        if s is None or not np.all(np.isfinite(s)):
            return None
        acc += s * w
    return acc / tot


def _recover_element_cauchy_3d(el: Any, e_idx: int,
                               u: np.ndarray, mesh: Any, nid_to_idx: Dict[int, int],
                               elem_mat_types: Any, elem_props: Any, elem_sdvs: Any,
                               kernel: Any = None, nlgeom: bool = False,
                               controls: Any = None, solver: Any = None,
                               thermal_strain_rows: Any = None):
    """(S, E, LE) in output order, volume-averaged with the kernel's measure.

    Routing (kernel id from the solver's own dispatch map):
    - k=1/16 C3D8 B-bar: per-GP + SDV[q] + triad rotation (k=1).
    - k=8/13 C3D8R: single point, kernel-order (23,31,12) strain/SDV handling.
    - k=2/17 C3D8H hybrid: per-GP deviatoric + element pressure (see
      _recover_hybrid3d).
    - k=19/20 C3D8IH: EAS+linear-pressure internal solve mirror
      (see _recover_ih3d).
    - k=4/5/6/7/15 (tet10m/tet10/tet4/wedge6/hex20): generic per-GP paths
      with the solver's Kabsch CR wrapper under NLGEOM.
    - k=0/11/18 C3D8I, k=3 F-bar: the element kernel returns its own Gauss point
      values (see _recover_c3d8i).
    - fallback (k=9/10/12/14): centroid F + GP0 SDV + push.
    SDVs are copies, dt=0 throughout. (None, None, None) on failure.
    """
    rule = _KERNELS[3][kernel].hyperelastic_rule if kernel in _KERNELS[3] else ""
    if rule:
        try:
            idx = [nid_to_idx[n] for n in el.node_ids]
            points = element_cauchy(rule, np.array([[mesh.nodes[n].x, mesh.nodes[n].y, mesh.nodes[n].z] for n in el.node_ids]),
                                    np.asarray(u, float).reshape(-1, 3)[idx], int(elem_mat_types[e_idx]),
                                    elem_props[e_idx], elem_sdvs[e_idx])
        except (KeyError, TypeError, IndexError):
            points = None
        if points is None:
            return None, None, None
        E_avg, LE_avg = _E_LE_from_Flist(points[1], points[2])
        return _out6(np.average(points[0], axis=0, weights=points[2])), E_avg, LE_avg
    et = str(getattr(el, "elem_type", "")).upper()
    n_nodes = len(getattr(el, "node_ids", []))
    if n_nodes == 8:
        if kernel in (0, 3, 11, 18):
            return _recover_c3d8i(el, e_idx, u, mesh, nid_to_idx,
                                  elem_mat_types, elem_props, elem_sdvs, kernel, solver)
        if kernel in (12, 14):
            return _recover_solid_shell(el, e_idx, u, mesh, nid_to_idx, elem_mat_types, elem_props, elem_sdvs, kernel)
        if kernel in (2, 17) or et in ("C3D8H", "CPS4H"):
            return _recover_hybrid3d(el, e_idx, u, mesh, nid_to_idx,
                                     elem_mat_types, elem_props, elem_sdvs,
                                     kernel, nlgeom, controls)
        if kernel in (19, 20) or et == "C3D8IH":
            return _recover_ih3d(el, e_idx, u, mesh, nid_to_idx,
                                 elem_mat_types, elem_props, elem_sdvs,
                                 kernel, nlgeom, controls)
        if kernel in (1, 16) or et in ("C3D8", "C3D8_COROTATIONAL"):
            eps_th = (float(thermal_strain_rows[e_idx]) if thermal_strain_rows is not None
                      else _converged_thermal_strain(solver, e_idx))
            return _recover_c3d8(el, e_idx, u, mesh, nid_to_idx,
                                 elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom,
                                 eps_th=eps_th)
        if kernel in (8, 13) or et in ("C3D8R", "C3D8_REDUCED"):
            return _recover_c3d8r(el, e_idx, u, mesh, nid_to_idx,
                                  elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if n_nodes == 10 or et.startswith("C3D10"):
        return _recover_tet10_3d(el, e_idx, u, mesh, nid_to_idx,
                                 elem_mat_types, elem_props, elem_sdvs,
                                 kernel, nlgeom, controls)
    if n_nodes == 6 or et == "C3D6":
        return _recover_wedge6_3d(el, e_idx, u, mesh, nid_to_idx,
                                  elem_mat_types, elem_props, elem_sdvs,
                                  kernel, nlgeom, controls)
    if n_nodes == 20 or et.startswith("C3D20"):
        return _recover_hex20_3d(el, e_idx, u, mesh, nid_to_idx,
                                 elem_mat_types, elem_props, elem_sdvs,
                                 kernel, nlgeom, controls)
    if n_nodes == 4 and (kernel == 6 or et == "C3D4"):
        return _recover_tet4_3d(el, e_idx, u, mesh, nid_to_idx,
                                elem_mat_types, elem_props, elem_sdvs,
                                kernel, nlgeom, controls)
    # ---- fallback: centroid F + GP0 SDV (uniform-exact; E/LE via centroid) ----
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None, None, None
    mat_type, props, sdv1 = mp
    F = _compute_element_centroid_F(el, u, mesh, nid_to_idx)
    if F is None:
        return None, None, None
    detF = float(np.linalg.det(F))
    if not np.isfinite(detF) or detF <= 0.0:
        return None, None, None
    C = F.T @ F
    E = 0.5 * (C - np.eye(3))
    E_voigt = np.array([E[0, 0], E[1, 1], E[2, 2], 2.0 * E[0, 1], 2.0 * E[1, 2], 2.0 * E[2, 0]])
    try:
        S_voigt, _, _, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props),
            np.ascontiguousarray(np.array(sdv1[0], copy=True)),
            np.ascontiguousarray(E_voigt), np.ascontiguousarray(F), float(detF), 0.0)
    except Exception:
        return None, None, None
    if int(err) != 0:
        return None, None, None
    out = _push_cauchy_3d(S_voigt, F)
    if out is None:
        return None, None, None
    return out, None, None


def _recover_c3d8i(el, e_idx, u, mesh, nid_to_idx, elem_mat_types, elem_props, elem_sdvs, kernel, solver):
    """C3D8I (k=0 total Lagrangian, k=11 co-rotational elastic, k=18 small-strain elastic) and F-bar (k=3).

    The element kernel itself evaluates the element, from a copy of the converged state with dt=0 (no new
    plastic or viscous flow), and returns stress and strain at its 8 Gauss points; they are averaged over
    the element volume here. S/E/LE are NaN if it fails.
    """
    failed = (None, np.full(6, np.nan), np.full(6, np.nan))
    if elem_mat_types is None or elem_props is None:
        return failed
    from dispsolver.element3d.c3d8_eas_numba import compute_c3d8_eas_element_numba
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    mat_type = int(elem_mat_types[e_idx])
    props = np.array(elem_props[e_idx], dtype=np.float64)
    gp = np.zeros((8, 13))
    R = None
    if kernel == 3:
        from dispsolver.element3d.c3d8_fbar_tl_numba import _c3d8_fbar_tl_residual_only
        sdvs = (np.array(elem_sdvs[e_idx], dtype=np.float64) if elem_sdvs is not None else np.zeros((8, 0)))
        # initial stress is added by the caller (as for every "native" kernel here), so none goes in
        if _c3d8_fbar_tl_residual_only(coords, u_elem, mat_type, props, sdvs, 0.0, np.zeros((8, 6)), False, gp)[1] != 0:
            return failed
    elif kernel == 0:
        from dispsolver.element3d.c3d8_eas_tl_numba import _compute_c3d8_eas_tl_element_umat_numba
        sdvs = (np.array(elem_sdvs[e_idx], dtype=np.float64) if elem_sdvs is not None else np.zeros((8, 0)))
        s0 = getattr(solver, "elem_stress_init", None)
        s0 = np.array(s0[e_idx], dtype=np.float64) if s0 is not None else np.zeros((8, 6))
        if _compute_c3d8_eas_tl_element_umat_numba(coords, u_elem, mat_type, props, sdvs, 0.0, s0, gp)[2] != 0:
            return failed
    elif kernel == 11:
        from dispsolver.element3d.cr_wrapper_3d import _extract_corotational_frame_hex3d, c3d8i_cr_elastic_matrix
        R, u_loc, _ = _extract_corotational_frame_hex3d(coords, u_elem)
        compute_c3d8_eas_element_numba(coords, u_loc, c3d8i_cr_elastic_matrix(mat_type, props), gp)
    else:
        if solver is None:
            return failed
        _, C = next(iter(solver._elastic_C_groups(np.array([e_idx]))))
        compute_c3d8_eas_element_numba(coords, u_elem, np.ascontiguousarray(C), gp)
    w = gp[:, 12]
    total = float(w.sum())
    if not np.isfinite(total) or total <= 0.0 or not np.all(np.isfinite(gp)):
        return failed
    S = _tensor_std(w @ gp[:, 0:6] / total)
    if R is not None:
        S = R @ S @ R.T
    E_gp = gp[:, 6:12].copy()
    E_gp[:, 3:] *= 0.5                                   # engineering shear -> tensor components
    E = _out6(_tensor_std(w @ E_gp / total))
    E[3:] *= 2.0
    if kernel in (0, 3):                                 # finite strain: LE from C = I + 2 E at each point
        LE_t = np.zeros((3, 3))
        for q in range(8):
            vals, vecs = np.linalg.eigh(np.eye(3) + 2.0 * _tensor_std(E_gp[q]))
            LE_t += w[q] * 0.5 * (vecs @ np.diag(np.log(np.maximum(vals, 1e-12))) @ vecs.T)
        LE = _out6(LE_t / total)
        LE[3:] *= 2.0
    else:
        LE = E.copy()                                    # small-strain kernel
    return _out6(S), E, LE


def _elem_coords_u_3d(el: Any, mesh: Any, nid_to_idx: Dict[int, int],
                      u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    node_ids = list(getattr(el, "node_ids", []))
    coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y, mesh.nodes[nid].z]
                        for nid in node_ids], dtype=np.float64)
    nn = len(node_ids)
    u_elem = np.zeros(3 * nn, dtype=np.float64)
    for a, nid in enumerate(node_ids):
        i3 = nid_to_idx[nid]
        u_elem[3 * a:3 * a + 3] = u[3 * i3:3 * i3 + 3]
    return coords, u_elem


def _E_LE_from_Flist(Fs: List[np.ndarray], weights: List[float]):
    """Volume-averaged Green E and Hencky LE (output order) from per-GP F."""
    tot = float(sum(weights))
    if not np.isfinite(tot) or tot <= 0.0:
        return None, None
    E_acc = np.zeros((3, 3))
    LE_acc = np.zeros((3, 3))
    for F, w in zip(Fs, weights):
        if F is None or not np.all(np.isfinite(F)):
            return None, None
        C = F.T @ F
        E_acc += 0.5 * (C - np.eye(3)) * w
        vals, vecs = np.linalg.eigh(C)
        if np.any(vals <= 0):
            return None, None
        LE_acc += 0.5 * (vecs @ np.diag(np.log(vals)) @ vecs.T) * w
    E_avg = E_acc / tot
    LE_avg = LE_acc / tot
    def _vec(T):
        return np.array([T[0, 0], T[1, 1], T[2, 2], 2 * T[0, 1], 2 * T[0, 2], 2 * T[1, 2]])
    return _vec(E_avg), _vec(LE_avg)


def _recover_solid_shell(el, e_idx, u, mesh, nid_to_idx, elem_mat_types, elem_props, elem_sdvs, kernel):
    """SOLID_SHELL (k=12; k=14 is the same in the co-rotated frame): linear elasticity of the centroid small strain."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None, None, None
    mat_type, props, sdv1 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R = np.eye(3)
    if kernel == 14:
        from dispsolver.element3d.cr_wrapper_3d import _extract_corotational_frame_hex3d
        R, u_elem, _ = _extract_corotational_frame_hex3d(coords, u_elem)
    dNdx = np.linalg.solve(_HEX8_DN_DXI_CENTROID @ coords, _HEX8_DN_DXI_CENTROID)
    H = u_elem.reshape(-1, 3).T @ dNdx.T
    e = 0.5 * (H + H.T)
    strain = np.array([e[0, 0], e[1, 1], e[2, 2], 2.0 * e[0, 1], 2.0 * e[1, 2], 2.0 * e[2, 0]])
    S_voigt, _, _, err = material_dispatch_3d(
        int(mat_type), np.ascontiguousarray(props), np.ascontiguousarray(np.array(sdv1[0], copy=True)),
        strain, np.eye(3), 1.0 + float(np.trace(e)), 0.0)
    if int(err) != 0:
        return None, None, None
    return _out6(R @ _tensor_std(S_voigt) @ R.T), None, None


def _converged_thermal_strain(solver, e_idx) -> float:
    """Thermal strain of element row e_idx at the converged temperatures (the kernel's eps_th), P5-1a."""
    if not hasattr(solver, "element_thermal_strain"):
        return 0.0
    T = solver.nodal_temperature
    cached = getattr(solver, "_eps_th_converged", None)
    if cached is None or not np.array_equal(cached[0], T):
        cached = (np.array(T, dtype=np.float64, copy=True), solver.element_thermal_strain(T))
        solver._eps_th_converged = cached
    return float(cached[1][e_idx])


def _recover_c3d8(el, e_idx, u, mesh, nid_to_idx,
                  elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, eps_th=0.0):
    """C3D8 (k=1 co-rotational / k=16 small-strain B-bar): per-GP parity. The material sees
    eps - eps_th I, as in the kernel."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 8)
    if mp is None:
        return None, None, None
    mat_type, props, sdv8 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R = np.eye(3)
    if kernel == 1:
        try:
            R = _rotation_3d_triad(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return None, None, None
    nn = coords.shape[0]
    u2 = u_elem.reshape(-1, 3)
    Xc = coords.mean(axis=0)
    xc = (coords + u2).mean(axis=0)
    u_loc = np.zeros_like(u_elem)
    for a in range(nn):
        u_loc[3 * a:3 * a + 3] = R.T @ (coords[a] + u2[a] - xc) - (coords[a] - Xc)
    # volume-averaged derivatives for B-bar
    dNdx_bar = np.zeros((3, 8))
    V0 = 0.0
    per_gp = []
    for gi in range(2):
        for gj in range(2):
            for gk in range(2):
                dN = _hex8_shape_derivs(_GP1 if gi else -_GP1,
                                        _GP1 if gj else -_GP1,
                                        _GP1 if gk else -_GP1)
                J = dN @ coords
                detJ = float(np.linalg.det(J))
                if not np.isfinite(detJ) or detJ <= 0.0:
                    return None, None, None
                dNdx = np.linalg.inv(J) @ dN
                dNdx_bar += dNdx * detJ
                V0 += detJ
                per_gp.append((dNdx, detJ))
    if V0 <= 0.0:
        return None, None, None
    dNdx_bar /= V0
    B_mean = _hex8_B24(dNdx_bar)
    vol_mean = (B_mean[0] + B_mean[1] + B_mean[2]) / 3.0
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    Fs: List[np.ndarray] = []
    ul2 = u_loc.reshape(-1, 3)
    for q, (dNdx, detJ) in enumerate(per_gp):
        B_std = _hex8_B24(dNdx)
        vol_std = (B_std[0] + B_std[1] + B_std[2]) / 3.0
        B_bar = B_std.copy()
        for row in range(3):
            B_bar[row] = B_std[row] - vol_std + vol_mean
        eps = B_bar @ u_loc
        eps[:3] -= eps_th
        vol_ratio = 1.0 + float(eps[0] + eps[1] + eps[2])
        try:
            S_voigt, _, _, err = material_dispatch_3d(
                int(mat_type), np.ascontiguousarray(props),
                np.ascontiguousarray(np.array(sdv8[q], copy=True)),
                np.ascontiguousarray(eps), np.ascontiguousarray(np.eye(3)),
                float(vol_ratio), 0.0)
        except Exception:
            return None, None, None
        if int(err) != 0:
            return None, None, None
        sg = R @ _tensor_std(S_voigt) @ R.T if kernel == 1 else _tensor_std(S_voigt)
        stresses.append(_out6(sg))
        weights.append(vol_ratio * detJ if nlgeom else detJ)
        Fq = np.eye(3)
        for a in range(nn):
            Fq += np.outer(ul2[a], dNdx[:, a])
        Fs.append(Fq)
    S_avg = _wavg_3d(stresses, weights)
    if S_avg is None:
        return None, None, None
    E_avg, LE_avg = _E_LE_from_Flist(Fs, weights)
    return S_avg, E_avg, LE_avg


def _recover_c3d8r(el, e_idx, u, mesh, nid_to_idx,
                   elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    """C3D8R (k=8 / k=13 CR): single centroid point, kernel Voigt order.

    The kernel's B0 rows are [11,22,33,23,31,12] (verified empirically:
    gamma12 -> SDV slot5, gamma23 -> slot3, gamma31 -> slot4), so the strain
    is permuted into kernel order and the stored SDV row is passed verbatim
    (it is kernel-ordered history); the returned stress is unpermuted, then
    pushed with F0 and (k=13) rotated with the triad frame.
    """
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None, None, None
    mat_type, props, sdv1 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R = np.eye(3)
    if kernel == 13:
        try:
            R = _rotation_3d_triad(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return None, None, None
        u2 = u_elem.reshape(-1, 3)
        Xc = coords.mean(axis=0)
        xc = (coords + u2).mean(axis=0)
        ul = np.zeros_like(u_elem)
        for a in range(coords.shape[0]):
            ul[3 * a:3 * a + 3] = R.T @ (coords[a] + u2[a] - xc) - (coords[a] - Xc)
        u_elem = ul
    dN = _hex8_shape_derivs(0.0, 0.0, 0.0)
    J0 = dN @ coords
    detJ0 = float(np.linalg.det(J0))
    if not np.isfinite(detJ0) or detJ0 <= 0.0:
        return None, None, None
    dNdx = np.linalg.inv(J0) @ dN
    B0 = _hex8_B24(dNdx)
    eps0 = B0 @ u_elem
    # 2026-12-17: the kernel's Voigt shear order is now std [12, 23, 31]
    # (matches material_dispatch_3d), so no permutation on either side.
    F0 = np.eye(3)
    ue = u_elem.reshape(-1, 3)
    for a in range(coords.shape[0]):
        F0 += np.outer(ue[a], dNdx[:, a])
    detF0 = float(np.linalg.det(F0))
    if not np.isfinite(detF0) or detF0 <= 0.0:
        return None, None, None
    eps_k = eps0  # kernel order == std order since the 2026-12-17 kernel fix
    try:
        S_k, _, _, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props),
            np.ascontiguousarray(np.array(sdv1[0], copy=True)),
            np.ascontiguousarray(eps_k), np.ascontiguousarray(F0), float(detF0), 0.0)
    except Exception:
        return None, None, None
    if int(err) != 0:
        return None, None, None
    if int(mat_type) in (0, 99):
        # linear elastic C3D8R kernels (8/13) assemble C @ eps (small strain); their Cauchy stress is
        # the material stress itself, not a PK1 pushed with F0
        out = _out6(_tensor_std(S_k))
    else:
        out = _push_pk1_3d(S_k, F0)
        if out is None:
            return None, None, None
    if kernel == 13:
        out = _rotate_out6(out, R)
    E_avg, LE_avg = _E_LE_from_Flist([F0], [1.0])
    return out, E_avg, LE_avg


# ---------------------------------------------------------------------------
# shared mirrors for the remaining kernels (task3)
# ---------------------------------------------------------------------------

def _hencky6(strain_bar: np.ndarray):
    """Mirror of ``_hencky_to_green_gl_numba`` (6-comp, std order)."""
    e = np.zeros((3, 3))
    e[0, 0], e[1, 1], e[2, 2] = strain_bar[0], strain_bar[1], strain_bar[2]
    e[0, 1] = e[1, 0] = 0.5 * strain_bar[3]
    e[1, 2] = e[2, 1] = 0.5 * strain_bar[4]
    e[2, 0] = e[0, 2] = 0.5 * strain_bar[5]
    vals, vecs = np.linalg.eigh(e)
    F = np.zeros((3, 3))
    detF = 1.0
    for i in range(3):
        ev = float(np.exp(vals[i]))
        detF *= ev
        for r in range(3):
            for c in range(3):
                F[r, c] += vecs[r, i] * ev * vecs[c, i]
    C = F.T @ F
    Egl = 0.5 * (C - np.eye(3))
    E6 = np.array([Egl[0, 0], Egl[1, 1], Egl[2, 2],
                   2.0 * Egl[0, 1], 2.0 * Egl[1, 2], 2.0 * Egl[2, 0]])
    return E6, F, float(detF)


def _dev6(s: np.ndarray) -> np.ndarray:
    out = np.array(s, dtype=np.float64, copy=True)
    tr = (out[0] + out[1] + out[2]) / 3.0
    out[0] -= tr
    out[1] -= tr
    out[2] -= tr
    return out


def _decode_hybrid_muK(mat_type: int, props: np.ndarray):
    """Mirror of the C3D8H kernel's mu/K decode table (lines 369-440)."""
    p = props
    if mat_type == 99:  # MAT_CUSTOM_ELASTIC
        lam = p[1]
        mu = p[21]
        return mu, lam + 2.0 * mu / 3.0
    if mat_type == 0:  # MAT_LINEAR_ELASTIC
        E_, nu_ = p[0], p[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-8))
    if mat_type == 4:  # Arruda-Boyce
        return p[0], p[2]
    if mat_type == 5:  # Yeoh
        return 2.0 * p[0], 2.0 / max(p[3], 1e-12)
    if mat_type == 8:  # Mooney-Rivlin
        return 2.0 * (p[0] + p[1]), 2.0 / max(p[2], 1e-12)
    if mat_type == 9:  # Ogden
        mu = 0.0
        for k in range(min(int(p[0]), 6)):
            mu += p[2 + 2 * k]
        return mu, 2.0 / max(p[1], 1e-12)
    if mat_type == 10:  # Polynomial
        return 2.0 * (p[0] + p[1]), 2.0 / max(p[5], 1e-12)
    if mat_type == 11:  # Marlow
        return 2.0 * p[0], 2.0 / max(p[3], 1e-12)
    if mat_type == 12:  # J2 tabular
        E_, nu_ = p[0], p[1]
        return E_ / (2.0 * (1.0 + nu_)), E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-8))
    if mat_type == 6:  # hyper-viscoelastic
        base = int(p[0])
        if base == 4:
            return p[1], p[3]
        if base == 5:
            return 2.0 * p[1], 2.0 / max(p[5] if len(p) > 5 else 0.01, 1e-12)
        return p[1], p[2]
    # else-heuristic (J2 linear etc.), exactly as the kernel
    p0, p1 = p[0], p[1]
    if p1 <= 0.05 and p0 > 0.0:
        return 2.0 * p0, 2.0 / max(p1, 1e-12)
    if p1 < 0.5 and p0 > 1.0:
        return p0 / (2.0 * (1.0 + p1)), p0 / (3.0 * max(1.0 - 2.0 * p1, 1e-8))
    return p0, max(p1, 1e-8)


def _decode_shear_bulk_3d(mat_type: int, props: np.ndarray):
    """Mirror of c3d8ih_numba._decode_shear_bulk_3d."""
    p = props
    if mat_type == 99:
        lam = p[1]
        mu = p[21]
        if mu <= 0.0:
            E_ = p[0] if p[0] > 0 else 200000.0
            nu_ = p[1] if (p[1] >= 0 and p[1] < 0.5) else 0.3
            nu_eff = min(nu_, 0.4999999)
            mu = E_ / (2.0 * (1.0 + nu_eff))
            K = E_ / (3.0 * max(1.0 - 2.0 * nu_eff, 1e-9))
        else:
            K = lam + (2.0 / 3.0) * mu
    elif mat_type in (0, 2, 12):
        E_ = p[0]
        nu_ = min(p[1], 0.4999999)
        mu = E_ / (2.0 * (1.0 + nu_))
        K = E_ / (3.0 * max(1.0 - 2.0 * nu_, 1e-9))
    elif mat_type == 4:
        mu = p[0]
        p2 = p[2]
        K = 2.0 / max(p2, 1e-12) if (p2 <= 0.05 and p2 > 0.0) else max(p2, 1e-8)
    elif mat_type in (5, 11):
        mu = 2.0 * p[0]
        K = 2.0 / max(p[3], 1e-12)
    elif mat_type == 8:
        mu = 2.0 * (p[0] + p[1])
        K = 2.0 / max(p[2], 1e-12)
    elif mat_type == 9:
        mu = 0.0
        for k in range(min(int(p[0]), 6)):
            mu += p[2 + 2 * k]
        K = 2.0 / max(p[1], 1e-12)
    elif mat_type == 10:
        mu = 2.0 * (p[0] + p[1])
        K = 2.0 / max(p[5], 1e-12)
    elif mat_type == 6:
        base = int(p[0])
        if base == 4:
            mu, K = p[1], p[3]
        elif base == 5:
            mu = 2.0 * p[1]
            K = 2.0 / max(p[5] if len(p) > 5 else 0.01, 1e-12)
        else:
            mu, K = p[1], p[2]
    else:
        p0, p1 = p[0], p[1]
        if p1 <= 0.05 and p0 > 0.0:
            mu, K = 2.0 * p0, 2.0 / max(p1, 1e-12)
        elif p1 < 0.5 and p0 > 1.0:
            mu = p0 / (2.0 * (1.0 + p1))
            K = p0 / (3.0 * max(1.0 - 2.0 * p1, 1e-9))
        else:
            mu, K = max(p0, 1e-8), max(p1, 1e-8)
    return mu, max(K, 1e-8)


def _distortion_pressure(controls, J_vol, mu):
    """Mirror of the hybrid/IH distortion-control pressure. Returns (p_dist, c_dist) or None."""
    if controls is None or len(np.asarray(controls).ravel()) < 5:
        return 0.0, 0.0
    c = np.asarray(controls, dtype=np.float64).ravel()
    if not (c[0] > 0.5):
        return 0.0, 0.0
    j_crit = c[1] if c[1] > 0.0 else 0.1
    if J_vol >= j_crit:
        return 0.0, 0.0
    if J_vol <= 0.05:
        return None
    j_eff = max(J_vol, 0.05)
    p_dist = mu * j_crit * (j_crit - j_eff) / (j_eff ** 3)
    c_dist = mu * j_crit * (3.0 * j_crit - 2.0 * j_eff) / (j_eff ** 4)
    return p_dist, c_dist


def _kabsch_R(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mirror of cr_generic_3d._kabsch_rotation (polar/Kabsch)."""
    Xc = X.mean(axis=0)
    xc = x.mean(axis=0)
    H = (x - xc).T @ (X - Xc)
    U, _S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if float(np.linalg.det(U @ Vt)) < 0.0:
        D[2, 2] = -1.0
    return U @ D @ Vt


def _local_u_from_R(coords: np.ndarray, u_elem: np.ndarray, R: np.ndarray) -> np.ndarray:
    u2 = u_elem.reshape(-1, 3)
    Xc = coords.mean(axis=0)
    xc = (coords + u2).mean(axis=0)
    ul = np.zeros_like(u_elem)
    for a in range(coords.shape[0]):
        ul[3 * a:3 * a + 3] = R.T @ (coords[a] + u2[a] - xc) - (coords[a] - Xc)
    return ul


def _B24_from_dNdx(dNdx: np.ndarray, nn: int) -> np.ndarray:
    """6 x (3nn) B matrix, std shear order [12,23,31] (kernel parity)."""
    B = np.zeros((6, 3 * nn), dtype=np.float64)
    for a in range(nn):
        B[0, 3 * a + 0] = dNdx[0, a]
        B[1, 3 * a + 1] = dNdx[1, a]
        B[2, 3 * a + 2] = dNdx[2, a]
        B[3, 3 * a + 0] = dNdx[1, a]
        B[3, 3 * a + 1] = dNdx[0, a]
        B[4, 3 * a + 1] = dNdx[2, a]
        B[4, 3 * a + 2] = dNdx[1, a]
        B[5, 3 * a + 0] = dNdx[2, a]
        B[5, 3 * a + 2] = dNdx[0, a]
    return B


def _F_from_u(dNdx: np.ndarray, u_reshaped: np.ndarray) -> np.ndarray:
    F = np.eye(3)
    for a in range(dNdx.shape[1]):
        F += np.outer(u_reshaped[a], dNdx[:, a])
    return F


def _hex_gp_data(coords: np.ndarray):
    """Per-GP (dNdx, detJ) for the 8-point hex rule, kernel order."""
    out = []
    for gi in range(2):
        for gj in range(2):
            for gk in range(2):
                dN = _hex8_shape_derivs(_GP1 if gi else -_GP1,
                                        _GP1 if gj else -_GP1,
                                        _GP1 if gk else -_GP1)
                J = dN @ coords
                detJ = float(np.linalg.det(J))
                if not np.isfinite(detJ) or detJ <= 0.0:
                    return None
                out.append((np.linalg.inv(J) @ dN, detJ,
                            (_GP1 if gi else -_GP1, _GP1 if gj else -_GP1,
                             _GP1 if gk else -_GP1)))
    return out


# ---------------------------------------------------------------------------
# C3D8H hybrid (k=2 co-rotational / k=17 small-strain)
# ---------------------------------------------------------------------------

def _recover_hybrid3d(el, e_idx, u, mesh, nid_to_idx,
                      elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """Mirror of compute_cpe4h... (c3d8_hybrid_numba): per-GP deviatoric
    stress (fast path for linear elastic, Hencky->Green dispatch otherwise)
    plus the single element pressure p_mean = K*eps_vol_mean - p_dist."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 8)
    if mp is None:
        return None, None, None
    mat_type, props, sdv8 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    use_R = (kernel == 2) or (kernel is None and nlgeom)
    R = np.eye(3)
    if use_R:
        try:
            R = _rotation_3d_triad(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return None, None, None
    u_loc = _local_u_from_R(coords, u_elem, R)
    gp = _hex_gp_data(coords)
    if gp is None:
        return None, None, None
    # volume-averaged volumetric row + mean dilatation (kernel lines 309-347)
    dNdx_bar = np.zeros((3, 8))
    V0 = 0.0
    for dNdx, detJ, _xyz in gp:
        dNdx_bar += dNdx * detJ
        V0 += detJ
    if V0 <= 0.0:
        return None, None, None
    dNdx_bar /= V0
    B_vol_bar = np.zeros(24)
    for a in range(8):
        B_vol_bar[3 * a + 0] = dNdx_bar[0, a]
        B_vol_bar[3 * a + 1] = dNdx_bar[1, a]
        B_vol_bar[3 * a + 2] = dNdx_bar[2, a]
    eps_vol_mean = float(B_vol_bar @ u_loc)
    mu, K = _decode_hybrid_muK(mat_type, props)
    dp = _distortion_pressure(controls, 1.0 + eps_vol_mean, mu)
    if dp is None:
        return None, None, None
    p_dist, _c_dist = dp
    pressure_mean = K * eps_vol_mean - p_dist
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    Fs: List[np.ndarray] = []
    ul2 = u_loc.reshape(-1, 3)
    for q, (dNdx, detJ, _xyz) in enumerate(gp):
        B_std = _hex8_B24(dNdx)
        vol_std = (B_std[0] + B_std[1] + B_std[2]) / 3.0
        B_dev = B_std.copy()
        for row in range(3):
            B_dev[row] = B_std[row] - vol_std
        e_dev = B_dev @ u_loc
        if mat_type == 0:
            s_dev = np.array([2 * mu * e_dev[0], 2 * mu * e_dev[1], 2 * mu * e_dev[2],
                              mu * e_dev[3], mu * e_dev[4], mu * e_dev[5]])
        else:
            strain_bar = e_dev.copy()
            strain_bar[0] += eps_vol_mean / 3.0
            strain_bar[1] += eps_vol_mean / 3.0
            strain_bar[2] += eps_vol_mean / 3.0
            if use_R:
                # NLGEOM=YES kernel (2): Hencky -> Green-Lagrange conversion
                E6, F_loc, detF = _hencky6(strain_bar)
            else:
                # A15: kernel 17 is the small-strain route -- the B-bar strain
                # IS the strain measure (kernel feeds material_dispatch_3d at F=I)
                E6, F_loc, detF = strain_bar, np.eye(3), 1.0
            try:
                S_bar, _, _, err = material_dispatch_3d(
                    int(mat_type), np.ascontiguousarray(props),
                    np.ascontiguousarray(np.array(sdv8[q], copy=True)),
                    np.ascontiguousarray(E6), np.ascontiguousarray(F_loc),
                    float(detF), 0.0)
            except Exception:
                return None, None, None
            if int(err) != 0:
                return None, None, None
            s_dev = _dev6(S_bar)
        sg_loc = _tensor_std(s_dev) + pressure_mean * np.eye(3)
        sg = R @ sg_loc @ R.T if use_R else sg_loc
        stresses.append(_out6(sg))
        weights.append(detJ * (1.0 + eps_vol_mean) if nlgeom else detJ)
        Fq = np.eye(3)
        for a in range(8):
            Fq += np.outer(ul2[a], dNdx[:, a])
        Fs.append(Fq)
    S_avg = _wavg_3d(stresses, weights)
    if S_avg is None:
        return None, None, None
    E_avg, LE_avg = _E_LE_from_Flist(Fs, weights)
    return S_avg, E_avg, LE_avg


# ---------------------------------------------------------------------------
# C3D8IH (k=19 small-strain / k=20 co-rotational wrapper)
# ---------------------------------------------------------------------------

def _invT0_T(J0: np.ndarray) -> np.ndarray:
    """Mirror of c3d8_eas_numba._compute_invT0_T_numba."""
    J11, J12, J13 = J0[0, 0], J0[0, 1], J0[0, 2]
    J21, J22, J23 = J0[1, 0], J0[1, 1], J0[1, 2]
    J31, J32, J33 = J0[2, 0], J0[2, 1], J0[2, 2]
    T0 = np.array([
        [J11**2, J21**2, J31**2, 2.0*J11*J21, 2.0*J21*J31, 2.0*J31*J11],
        [J12**2, J22**2, J32**2, 2.0*J12*J22, 2.0*J22*J32, 2.0*J32*J12],
        [J13**2, J23**2, J33**2, 2.0*J13*J23, 2.0*J23*J33, 2.0*J33*J13],
        [J11*J12, J21*J22, J31*J32, J11*J22+J12*J21, J21*J32+J22*J31, J31*J12+J32*J11],
        [J12*J13, J22*J23, J32*J33, J12*J23+J13*J22, J22*J33+J23*J32, J32*J13+J33*J12],
        [J13*J11, J23*J21, J33*J31, J13*J21+J11*J23, J23*J31+J21*J33, J33*J11+J31*J13],
    ], dtype=np.float64)
    return np.linalg.inv(T0).T


def _eas_M0(xi: float, eta: float, zeta: float) -> np.ndarray:
    M = np.zeros((6, 9))
    M[0, 0] = xi
    M[1, 1] = eta
    M[2, 2] = zeta
    M[3, 3] = xi
    M[3, 4] = eta
    M[4, 5] = eta
    M[4, 6] = zeta
    M[5, 7] = zeta
    M[5, 8] = xi
    return M


def _recover_ih3d(el, e_idx, u, mesh, nid_to_idx,
                  elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """Mirror of compute_c3d8ih_element_numba (Pass2 linear / Pass1 nonlinear).

    Per-GP stress = deviatoric part + (p0 + p_lin.n_q) I, with (alpha, p_lin)
    from the kernel's own equilibrium/condensation solve re-run on the
    converged SDVs (copies, dt=0). k=20 replicates the triad wrapper frame.
    """
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 8)
    if mp is None:
        return None, None, None
    mat_type, props, sdv8 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    use_R = (kernel == 20) or (kernel is None and nlgeom)
    R = np.eye(3)
    if use_R:
        try:
            R = _rotation_3d_triad(coords, coords + u_elem.reshape(-1, 3))
        except Exception:
            return None, None, None
    u_loc = _local_u_from_R(coords, u_elem, R)
    gp = _hex_gp_data(coords)
    if gp is None:
        return None, None, None
    dN0 = _hex8_shape_derivs(0.0, 0.0, 0.0)
    J0 = dN0 @ coords
    detJ0 = float(np.linalg.det(J0))
    if not np.isfinite(detJ0) or detJ0 <= 1e-14:
        return None, None, None
    invT0_T = _invT0_T(J0)
    # vol_vec / eps_vol_mean / p0 (kernel lines 351-399)
    vol_vec = np.zeros(24)
    V0 = 0.0
    for dNdx, detJ, _xyz in gp:
        V0 += detJ
        for a in range(8):
            vol_vec[3 * a + 0] += dNdx[0, a] * detJ
            vol_vec[3 * a + 1] += dNdx[1, a] * detJ
            vol_vec[3 * a + 2] += dNdx[2, a] * detJ
    if V0 <= 0.0:
        return None, None, None
    eps_vol_mean = float(vol_vec @ u_loc) / V0
    mu, K = _decode_shear_bulk_3d(mat_type, props)
    dp = _distortion_pressure(controls, 1.0 + eps_vol_mean, mu)
    if dp is None:
        return None, None, None
    p_dist, c_dist = dp
    p0 = K * eps_vol_mean - p_dist
    K_eff = K + c_dist
    # per-GP basis
    Bq, Btq, npq, dVq = [], [], [], []
    for dNdx, detJ, (xi, eta, zeta) in gp:
        Bq.append(_hex8_B24(dNdx))
        scale = detJ0 / detJ
        Btq.append(scale * (invT0_T @ _eas_M0(xi, eta, zeta)))
        npq.append(scale * np.array([xi, eta, zeta]))
        dVq.append(detJ)
    Kup = np.zeros((24, 3))
    Kap = np.zeros((9, 3))
    Hpp = np.zeros((3, 3))
    for g in range(8):
        bv = Bq[g][0] + Bq[g][1] + Bq[g][2]
        mv = Btq[g][0] + Btq[g][1] + Btq[g][2]
        for k in range(3):
            Kup[:, k] += bv * npq[g][k] * dVq[g]
            Kap[:, k] += mv * npq[g][k] * dVq[g]
        Hpp += np.outer(npq[g], npq[g]) * dVq[g]
    P_dev = np.eye(6) - np.ones((6, 6)) / 3.0
    P_dev[3:, 3:] = np.eye(3)  # shear rows untouched (kernel builds full P then uses subblock form)
    # kernel P_dev: identity with 1/3 subtracted on the 3x3 normal block only
    P_dev = np.eye(6)
    for r in range(3):
        for c in range(3):
            P_dev[r, c] -= 1.0 / 3.0

    def _eval_gp(g, alpha, base_sdv):
        eps = Bq[g] @ u_loc + Btq[g] @ alpha
        if mat_type in (0, 99):
            return eps, None, None
        tr = (eps[0] + eps[1] + eps[2]) / 3.0
        sb = eps.copy()
        sb[0] = eps[0] - tr + eps_vol_mean / 3.0
        sb[1] = eps[1] - tr + eps_vol_mean / 3.0
        sb[2] = eps[2] - tr + eps_vol_mean / 3.0
        if use_R:
            # NLGEOM=YES kernel (20): Hencky -> Green-Lagrange conversion
            E6, F_loc, detF = _hencky6(sb)
        else:
            # A15: kernel 19 is the small-strain route -- no conversion
            E6, F_loc, detF = sb, np.eye(3), 1.0
        S_bar, C_tan, _, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props),
            np.ascontiguousarray(np.array(base_sdv, copy=True)),
            np.ascontiguousarray(E6), np.ascontiguousarray(F_loc), float(detF), 0.0)
        if int(err) != 0:
            return None, None, None
        return eps, _dev6(S_bar), P_dev @ C_tan @ P_dev

    alpha = np.zeros(9)
    p_lin = np.zeros(3)
    s_devs = [None] * 8
    if mat_type in (0, 99):
        # Pass 2 closed form (kernel lines 488-565)
        C_dev = np.zeros((6, 6))
        for r in range(3):
            for c in range(3):
                C_dev[r, c] = -(2.0 / 3.0) * mu
            C_dev[r, r] += 2.0 * mu
        C_dev[3, 3] = C_dev[4, 4] = C_dev[5, 5] = mu
        Kaa = np.zeros((9, 9))
        fa = np.zeros(9)
        eps_list = []
        for g in range(8):
            eps = Bq[g] @ u_loc
            eps_list.append(eps)
            s_dev = C_dev @ eps
            s_devs[g] = s_dev
            CM = C_dev @ Btq[g]
            Kaa += (Btq[g].T @ CM) * dVq[g]
            fa += (Btq[g].T @ s_dev) * dVq[g]
        try:
            invKaa = np.linalg.inv(Kaa)
            Spp = Kap.T @ invKaa @ Kap + Hpp / K_eff
            invSpp = np.linalg.inv(Spp)
        except Exception:
            return None, None, None
        gp_rhs = Kup.T @ u_loc - Kap.T @ (invKaa @ fa)
        p_lin = invSpp @ gp_rhs
        alpha = -invKaa @ (fa + Kap @ p_lin)
        for g in range(8):
            s_devs[g] = C_dev @ (eps_list[g] + Btq[g] @ alpha)
    else:
        # Pass 1 mirror iteration from the converged SDVs
        base = [np.array(s, copy=True) for s in sdv8]
        converged = False
        # the kernel's line search: p_lin = p(alpha) makes the problem in alpha alone convex
        base_alpha, step, search, searching = np.zeros(9), np.zeros(9), np.zeros(7), False
        p_full, p_back = np.zeros(3), np.zeros(3)
        for _it in range(60):
            Kaa = np.zeros((9, 9))
            fa = np.zeros(9)
            fu = np.zeros(24)
            ok = True
            tmp_devs: List[Optional[np.ndarray]] = [None] * 8
            for g in range(8):
                eps, s_dev, C_dev = _eval_gp(g, alpha, base[g])
                if s_dev is None:
                    ok = False
                    break
                tmp_devs[g] = s_dev
                fa += (Btq[g].T @ s_dev) * dVq[g]
                fu += (Bq[g].T @ s_dev) * dVq[g]
                Kaa += (Btq[g].T @ (C_dev @ Btq[g])) * dVq[g]
            if not ok:
                return None, None, None
            s_devs = tmp_devs
            R_alpha = fa + Kap @ p_lin
            R_p = Kup.T @ u_loc + Kap.T @ alpha - Hpp @ p_lin / K_eff
            r_norm = float(np.sqrt(R_alpha @ R_alpha + R_p @ R_p))
            f_scale = max(float(np.sqrt(fu @ fu)), 1e-3)
            if r_norm <= 1e-12 * f_scale:
                converged = True
                break
            if searching and not line_search.accept(search, float(R_alpha @ step)):
                alpha = base_alpha + search[1] * step
                p_lin = p_full - (1.0 - search[1]) * p_back
                continue
            Jm = np.zeros((12, 12))
            Jm[:9, :9] = Kaa
            Jm[:9, 9:] = Kap
            Jm[9:, :9] = Kap.T
            Jm[9:, 9:] = -Hpp / K_eff
            rhs = np.concatenate([R_alpha, R_p])
            try:
                R_red = R_alpha + K_eff * (Kap @ np.linalg.solve(Hpp, R_p))
                dx = np.linalg.solve(Jm, rhs)
                if float(R_red @ dx[:9]) <= 0.0:                # no descent direction: shift the diagonal
                    Jm[:9, :9] += (1e-8 * np.trace(Kaa) / 9) * np.eye(9)
                    dx = np.linalg.solve(Jm, rhs)
                p_back = K_eff * np.linalg.solve(Hpp, Kap.T @ -dx[:9])
            except np.linalg.LinAlgError:
                return None, None, None
            base_alpha, step, p_full = alpha, -dx[:9], p_lin - dx[9:]
            line_search.start(search, float(R_red @ step))
            searching = True
            alpha, p_lin = base_alpha + step, p_full
        if not converged and r_norm > 1e-6 * f_scale:
            return None, None, None                 # not in equilibrium: no stress rather than a wrong one
        for g in range(8):
            _eps, s_dev, _C = _eval_gp(g, alpha, base[g])
            if s_dev is None:
                return None, None, None
            s_devs[g] = s_dev
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    Fs: List[np.ndarray] = []
    ul2 = u_loc.reshape(-1, 3)
    for g, (dNdx, detJ, _xyz) in enumerate(gp):
        pq = p0 + float(p_lin @ npq[g])
        sg_loc = _tensor_std(s_devs[g]) + pq * np.eye(3)
        sg = R @ sg_loc @ R.T if use_R else sg_loc
        stresses.append(_out6(sg))
        weights.append(detJ * (1.0 + eps_vol_mean) if nlgeom else detJ)
        Fq = np.eye(3)
        for a in range(8):
            Fq += np.outer(ul2[a], dNdx[:, a])
        Fs.append(Fq)
    S_avg = _wavg_3d(stresses, weights)
    if S_avg is None:
        return None, None, None
    E_avg, LE_avg = _E_LE_from_Flist(Fs, weights)
    return S_avg, E_avg, LE_avg


# ---------------------------------------------------------------------------
# generic small-strain families (tet10 / tet10m / tet4 / wedge6 / hex20)
# ---------------------------------------------------------------------------

def _tet10_derivs(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Mirror of c3d10_numba._sd3d_tet10."""
    x, y, z = xi, eta, zeta
    w = 1.0 - x - y - z
    dN = np.zeros((3, 10))
    dN[0, 0] = 1.0 - 4.0 * w
    dN[0, 1] = 4.0 * x - 1.0
    dN[0, 4] = 4.0 * (w - x)
    dN[0, 5] = 4.0 * y
    dN[0, 6] = -4.0 * y
    dN[0, 7] = -4.0 * z
    dN[0, 8] = 4.0 * z
    dN[1, 0] = 1.0 - 4.0 * w
    dN[1, 1] = 0.0
    dN[1, 2] = 4.0 * y - 1.0
    dN[1, 4] = -4.0 * x
    dN[1, 5] = 4.0 * x
    dN[1, 6] = 4.0 * (w - y)
    dN[1, 7] = -4.0 * z
    dN[1, 9] = 4.0 * z
    dN[2, 0] = 1.0 - 4.0 * w
    dN[2, 3] = 4.0 * z - 1.0
    dN[2, 4] = -4.0 * x
    dN[2, 6] = -4.0 * y
    dN[2, 7] = 4.0 * (w - z)
    dN[2, 8] = 4.0 * x
    dN[2, 9] = 4.0 * y
    return dN


_TET10_GP_A = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
_TET10_GP_B = (5.0 - np.sqrt(5.0)) / 20.0
_TET10_GPS = np.array([[_TET10_GP_A, _TET10_GP_B, _TET10_GP_B],
                       [_TET10_GP_B, _TET10_GP_A, _TET10_GP_B],
                       [_TET10_GP_B, _TET10_GP_B, _TET10_GP_A],
                       [_TET10_GP_B, _TET10_GP_B, _TET10_GP_B]])
_TET10_WTS = np.array([1.0 / 24.0] * 4)


def _wedge6_derivs(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Mirror of c3d6_numba._sd3d_wedge6."""
    x, y, z = xi, eta, zeta
    lam1 = 1.0 - x - y
    lam2 = x
    lam3 = y
    hm = 0.5 * (1.0 - z)
    hp = 0.5 * (1.0 + z)
    dN = np.zeros((3, 6))
    dN[0, 0] = -hm
    dN[0, 1] = hm
    dN[0, 3] = -hp
    dN[0, 4] = hp
    dN[1, 0] = -hm
    dN[1, 2] = hm
    dN[1, 3] = -hp
    dN[1, 5] = hp
    dN[2, 0] = -0.5 * lam1
    dN[2, 1] = -0.5 * lam2
    dN[2, 2] = -0.5 * lam3
    dN[2, 3] = 0.5 * lam1
    dN[2, 4] = 0.5 * lam2
    dN[2, 5] = 0.5 * lam3
    return dN


_WEDGE6_GPS = np.array([
    [1.0 / 6.0, 1.0 / 6.0, -1.0 / np.sqrt(3.0)],
    [2.0 / 3.0, 1.0 / 6.0, -1.0 / np.sqrt(3.0)],
    [1.0 / 6.0, 2.0 / 3.0, -1.0 / np.sqrt(3.0)],
    [1.0 / 6.0, 1.0 / 6.0, 1.0 / np.sqrt(3.0)],
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / np.sqrt(3.0)],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / np.sqrt(3.0)],
])
_WEDGE6_WTS = np.full(6, 1.0 / 6.0)


def _hex20_derivs(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Mirror of c3d20_numba._sd3d_c3d20."""
    XI = np.array([-1., 1., 1., -1., -1., 1., 1., -1.])
    ET = np.array([-1., -1., 1., 1., -1., -1., 1., 1.])
    ZE = np.array([-1., -1., -1., -1., 1., 1., 1., 1.])
    dN = np.zeros((3, 20))
    for i in range(8):
        x0, e0, z0 = xi * XI[i], eta * ET[i], zeta * ZE[i]
        dN[0, i] = 0.125 * XI[i] * (1 + e0) * (1 + z0) * (2 * x0 + e0 + z0 - 1)
        dN[1, i] = 0.125 * ET[i] * (1 + x0) * (1 + z0) * (x0 + 2 * e0 + z0 - 1)
        dN[2, i] = 0.125 * ZE[i] * (1 + x0) * (1 + e0) * (x0 + e0 + 2 * z0 - 1)
    dN[0, 8] = -0.5 * xi * (1 - eta) * (1 - zeta)
    dN[1, 8] = -0.25 * (1 - xi * xi) * (1 - zeta)
    dN[2, 8] = -0.25 * (1 - xi * xi) * (1 - eta)
    dN[0, 10] = -0.5 * xi * (1 + eta) * (1 - zeta)
    dN[1, 10] = 0.25 * (1 - xi * xi) * (1 - zeta)
    dN[2, 10] = -0.25 * (1 - xi * xi) * (1 + eta)
    dN[0, 12] = -0.5 * xi * (1 - eta) * (1 + zeta)
    dN[1, 12] = -0.25 * (1 - xi * xi) * (1 + zeta)
    dN[2, 12] = 0.25 * (1 - xi * xi) * (1 - eta)
    dN[0, 14] = -0.5 * xi * (1 + eta) * (1 + zeta)
    dN[1, 14] = 0.25 * (1 - xi * xi) * (1 + zeta)
    dN[2, 14] = 0.25 * (1 - xi * xi) * (1 + eta)
    dN[0, 9] = 0.25 * (1 - eta * eta) * (1 - zeta)
    dN[1, 9] = -0.5 * eta * (1 + xi) * (1 - zeta)
    dN[2, 9] = -0.25 * (1 + xi) * (1 - eta * eta)
    dN[0, 11] = -0.25 * (1 - eta * eta) * (1 - zeta)
    dN[1, 11] = -0.5 * eta * (1 - xi) * (1 - zeta)
    dN[2, 11] = -0.25 * (1 - xi) * (1 - eta * eta)
    dN[0, 13] = 0.25 * (1 - eta * eta) * (1 + zeta)
    dN[1, 13] = -0.5 * eta * (1 + xi) * (1 + zeta)
    dN[2, 13] = 0.25 * (1 + xi) * (1 - eta * eta)
    dN[0, 15] = -0.25 * (1 - eta * eta) * (1 + zeta)
    dN[1, 15] = -0.5 * eta * (1 - xi) * (1 + zeta)
    dN[2, 15] = 0.25 * (1 - xi) * (1 - eta * eta)
    dN[0, 16] = -0.25 * (1 - eta) * (1 - zeta * zeta)
    dN[1, 16] = -0.25 * (1 - xi) * (1 - zeta * zeta)
    dN[2, 16] = -0.5 * zeta * (1 - xi) * (1 - eta)
    dN[0, 17] = 0.25 * (1 - eta) * (1 - zeta * zeta)
    dN[1, 17] = -0.25 * (1 + xi) * (1 - zeta * zeta)
    dN[2, 17] = -0.5 * zeta * (1 + xi) * (1 - eta)
    dN[0, 18] = 0.25 * (1 + eta) * (1 - zeta * zeta)
    dN[1, 18] = 0.25 * (1 + xi) * (1 - zeta * zeta)
    dN[2, 18] = -0.5 * zeta * (1 + xi) * (1 + eta)
    dN[0, 19] = -0.25 * (1 + eta) * (1 - zeta * zeta)
    dN[1, 19] = 0.25 * (1 - xi) * (1 - zeta * zeta)
    dN[2, 19] = -0.5 * zeta * (1 - xi) * (1 + eta)
    return dN


def _generic_frame(coords, u_elem, kernel, nlgeom):
    """Kabsch local frame for the generic CR-wrapped kernels (k=4,5,6,7,15)."""
    framed = bool(nlgeom) and (kernel in (4, 5, 6, 7, 15) or kernel is None)
    if not framed:
        return np.eye(3), u_elem, False
    try:
        R = _kabsch_R(coords, coords + u_elem.reshape(-1, 3))
    except Exception:
        return None, None, None
    return R, _local_u_from_R(coords, u_elem, R), True


def _gp_loop_finish(per_gp_S_std, per_gp_F, weights, R, framed):
    stresses = []
    for s in per_gp_S_std:
        T = _tensor_std(s)
        if framed:
            T = R @ T @ R.T
        stresses.append(_out6(T))
    S_avg = _wavg_3d(stresses, weights)
    if S_avg is None:
        return None, None, None
    E_avg, LE_avg = _E_LE_from_Flist(per_gp_F, weights)
    return S_avg, E_avg, LE_avg


def _recover_c3d10m(coords, u_elem, mat_type, props, sdvs, finite, R, u_loc, framed):
    """C3D10M: the four sub-hexahedra of the kernel (4 small strain, 25 finite-strain hyperelastic) with its body
    centre; the kernel runs on a copy of the state with dt = 0."""
    import dispsolver.element3d.c3d10m_numba as km
    rows = np.zeros((5, max(3, sdvs.shape[1] if sdvs.ndim == 2 else 0)))
    if sdvs.size:
        n = min(5, sdvs.shape[0])
        rows[:n, :sdvs.shape[1]] = sdvs[:n]
    uk = np.ascontiguousarray(u_elem if finite else u_loc)
    element = km.compute_c3d10m_hyperelastic_element_numba if finite else km.compute_c3d10m_element_numba
    state = rows.copy()                     # row 4: the body centre the solver found (zero offset: find it here)
    if not np.any(state[4, :3]) and element(coords, uk, mat_type, props, state, dt=0.0)[2] != 0:
        return None, None, None
    X11, Geff, V0, _gam, _Jc, _dk, P, err = km._prepare(coords, mat_type, props, 0.0)
    if err != 0:
        return None, None, None
    x11 = X11 + np.vstack([uk.reshape(10, 3), km._element_state(coords, uk, state)[1]])
    grads = [x11.T @ Geff[q] for q in range(4)]
    if finite:
        sigma, weights, _u11, err = km.c3d10m_hyperelastic_point_state(coords, uk, mat_type, props, rows, 0.0)
        if err != 0:
            return None, None, None
        ratios = [km._hex_volume_derivatives(P[q] @ x11)[0] / V0[q] / np.linalg.det(F) for q, F in enumerate(grads)]
        E_avg, LE_avg = _E_LE_from_Flist([F * r ** (1.0 / 3.0) for F, r in zip(grads, ratios)], list(weights))
        return _out6(np.average(sigma, axis=0, weights=weights)), E_avg, LE_avg
    S = []
    for q, F in enumerate(grads):
        H = F - np.eye(3)
        eps = np.array([H[0, 0], H[1, 1], H[2, 2], H[0, 1] + H[1, 0], H[1, 2] + H[2, 1], H[0, 2] + H[2, 0]])
        sig, _C, _sdv, err = material_dispatch_3d(mat_type, props, rows[q].copy(), eps, np.eye(3), 1.0 + eps[:3].sum(), 0.0)
        if int(err) != 0:
            return None, None, None
        S.append(sig)
    return _gp_loop_finish(S, grads, list(V0), R, framed)


def _recover_tet10_3d(el, e_idx, u, mesh, nid_to_idx,
                      elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """C3D10 (kernel 5) at its 4 Gauss points; C3D10M (kernels 4 and 25) in _recover_c3d10m."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 4)
    if mp is None:
        return None, None, None
    mat_type, props, sdv4 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R, u_loc, framed = _generic_frame(coords, u_elem, kernel, nlgeom)
    if R is None:
        return None, None, None
    if kernel in (4, 25):
        return _recover_c3d10m(np.ascontiguousarray(coords, dtype=np.float64), u_elem, int(mat_type),
                               np.ascontiguousarray(props), np.asarray(elem_sdvs[e_idx], dtype=np.float64),
                               kernel == 25, R, u_loc, framed)
    S_list: List[np.ndarray] = []
    F_list: List[np.ndarray] = []
    weights: List[float] = []
    for q in range(4):
        dN = _tet10_derivs(*_TET10_GPS[q])
        J = dN @ coords
        detJ = float(np.linalg.det(J))
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None, None, None
        dNdx = np.linalg.inv(J) @ dN
        F_list.append(_F_from_u(dNdx, u_loc.reshape(-1, 3)))
        weights.append(detJ * _TET10_WTS[q] * (float(np.linalg.det(F_list[-1])) if nlgeom and not framed else 1.0))   # co-rotated: reference volume
        try:
            S_bar, _, _, err = material_dispatch_3d(
                int(mat_type), np.ascontiguousarray(props), np.ascontiguousarray(np.array(sdv4[q], copy=True)),
                np.ascontiguousarray(_B24_from_dNdx(dNdx, 10) @ u_loc), np.ascontiguousarray(np.eye(3)),
                1.0 + float(np.trace(F_list[-1])) - 3.0, 0.0)
        except Exception:
            return None, None, None
        if int(err) != 0:
            return None, None, None
        S_list.append(S_bar)
    return _gp_loop_finish(S_list, F_list, weights, R, framed)


def _recover_tet4_3d(el, e_idx, u, mesh, nid_to_idx,
                     elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """C3D4 (kernel 6): single centroid point."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None, None, None
    mat_type, props, sdv1 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R, u_loc, framed = _generic_frame(coords, u_elem, kernel, nlgeom)
    if R is None:
        return None, None, None
    J0 = _TET4_DN_DXI @ coords
    detJ0 = float(np.linalg.det(J0))
    if not np.isfinite(detJ0) or detJ0 <= 0.0:
        return None, None, None
    dNdx = np.linalg.inv(J0) @ _TET4_DN_DXI
    B = _B24_from_dNdx(dNdx, 4)
    eps = B @ u_loc
    try:
        S_bar, _, _, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props),
            np.ascontiguousarray(sdv1[0]),
            np.ascontiguousarray(eps), np.ascontiguousarray(np.eye(3)), 1.0 + float(eps[:3].sum()), 0.0)
    except Exception:
        return None, None, None
    if int(err) != 0:
        return None, None, None
    Fq = _F_from_u(dNdx, u_loc.reshape(-1, 3))
    return _gp_loop_finish([S_bar], [Fq], [1.0], R, framed)


def _recover_wedge6_3d(el, e_idx, u, mesh, nid_to_idx,
                       elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """C3D6 (k=7): 6-GP wedge, dispatch per GP with its SDV."""
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 6)
    if mp is None:
        return None, None, None
    mat_type, props, sdv6 = mp
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R, u_loc, framed = _generic_frame(coords, u_elem, kernel, nlgeom)
    if R is None:
        return None, None, None
    S_list: List[np.ndarray] = []
    F_list: List[np.ndarray] = []
    weights: List[float] = []
    ul2 = u_loc.reshape(-1, 3)
    for q in range(6):
        dN = _wedge6_derivs(*_WEDGE6_GPS[q])
        J = dN @ coords
        detJ = float(np.linalg.det(J))
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None, None, None
        dNdx = np.linalg.inv(J) @ dN
        B = _B24_from_dNdx(dNdx, 6)
        eps = B @ u_loc
        vol_ratio = 1.0 + float(eps[0] + eps[1] + eps[2])
        try:
            S_bar, _, _, err = material_dispatch_3d(
                int(mat_type), np.ascontiguousarray(props),
                np.ascontiguousarray(np.array(sdv6[q], copy=True)),
                np.ascontiguousarray(eps), np.ascontiguousarray(np.eye(3)),
                float(vol_ratio), 0.0)
        except Exception:
            return None, None, None
        if int(err) != 0:
            return None, None, None
        S_list.append(S_bar)
        Fq = _F_from_u(dNdx, ul2)
        F_list.append(Fq)
        weights.append(detJ * _WEDGE6_WTS[q] * (float(np.linalg.det(Fq)) if nlgeom and not framed else 1.0))   # co-rotated: reference volume
    return _gp_loop_finish(S_list, F_list, weights, R, framed)


def _recover_hex20_3d(el, e_idx, u, mesh, nid_to_idx,
                      elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom, controls):
    """C3D20 (27 points) / C3D20R (8 points), kernel 15.

    The orthotropic-cylindrical branch (mat_type 17) is not replicated: no result, and the caller warns.
    """
    et = str(getattr(el, "elem_type", "")).upper()
    reduced = ("R" in et) or ("REDUCED" in et)
    mp = _mat_props_sdv_3d(elem_mat_types, elem_props, elem_sdvs, e_idx, 8 if reduced else 27)
    if mp is None:
        return None, None, None
    mat_type, props, sdv_points = mp
    if mat_type == 17:
        return None, None, None
    coords, u_elem = _elem_coords_u_3d(el, mesh, nid_to_idx, u)
    R, u_loc, framed = _generic_frame(coords, u_elem, kernel, nlgeom)
    if R is None:
        return None, None, None
    if reduced:
        pts = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
        wts = np.array([1.0, 1.0])
    else:
        pts = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
        wts = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    S_list: List[np.ndarray] = []
    F_list: List[np.ndarray] = []
    weights: List[float] = []
    ul2 = u_loc.reshape(-1, 3)
    for gi in range(len(pts)):
        for gj in range(len(pts)):
            for gk in range(len(pts)):
                dN = _hex20_derivs(pts[gi], pts[gj], pts[gk])
                J = dN @ coords
                detJ = float(np.linalg.det(J))
                if not np.isfinite(detJ) or detJ <= 0.0:
                    return None, None, None
                dNdx = np.linalg.inv(J) @ dN
                B = _B24_from_dNdx(dNdx, 20)
                eps = np.ascontiguousarray(B @ u_loc)
                S_q, _, _, err = material_dispatch_3d(
                    int(mat_type), np.ascontiguousarray(props), np.ascontiguousarray(sdv_points[len(S_list)]),
                    eps, np.eye(3), 1.0 + float(eps[:3].sum()), 0.0)
                if int(err) != 0:
                    return None, None, None
                S_list.append(S_q)
                Fq = _F_from_u(dNdx, ul2)
                F_list.append(Fq)
                weights.append(detJ * wts[gi] * wts[gj] * wts[gk]
                               * (float(np.linalg.det(Fq)) if nlgeom and not framed else 1.0))   # co-rotated: reference volume
    return _gp_loop_finish(S_list, F_list, weights, R, framed)


def _average_element_to_nodes(
    elem_data: np.ndarray,
    elements: List[Any],
    n_nodes: int,
    nid_to_idx: Dict[int, int]
) -> np.ndarray:
    """Averages element quantities to nodes using inverse connectivity weighting."""
    dim = elem_data.shape[1] if elem_data.ndim > 1 else 1
    nodal_sum = np.zeros((n_nodes, dim), dtype=np.float64)
    nodal_count = np.zeros(n_nodes, dtype=np.float64)

    elem_2d = elem_data if elem_data.ndim > 1 else elem_data[:, None]

    for e_idx, el in enumerate(elements):
        val = elem_2d[e_idx]
        if np.all(np.isnan(val)):
            continue
        for nid in el.node_ids:
            n_idx = nid_to_idx[nid]
            if np.all(np.isfinite(val)):
                nodal_sum[n_idx] += np.where(np.isnan(val), 0.0, val)
                nodal_count[n_idx] += 1.0

    nodal_count = np.maximum(nodal_count, 1.0)[:, None]
    res = nodal_sum / nodal_count
    # nodes that received no finite contribution stay NaN
    empty = (nodal_count[:, 0] < 0.5)
    if np.any(empty):
        r = res if elem_data.ndim > 1 else res.flatten()
        r[empty] = np.nan
        return r
    return res if elem_data.ndim > 1 else res.flatten()
