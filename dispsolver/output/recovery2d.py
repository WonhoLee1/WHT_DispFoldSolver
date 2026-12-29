"""recovery2d.py
==============
Field recovery engine for 2D solid elements (CPE4, CPE4I, CPE4R, CPE4H, CPS4, TRIA3).
Supports Centroid, Integration Points, and Nodal Extrapolation/Averaging.

Stress path (defect D1 fixed 2026-12-16, completed per-GP 2026-12-17): the
element value is the VOLUME-WEIGHTED AVERAGE of per-Gauss-point Cauchy
stresses. Each Gauss point uses ITS OWN strain (or F) measure -- exactly the
one the element kernel hands its material -- together with THAT point's
converged SDV row (copied, never written back, dt=0 so viscoelastic history
and plastic state do not advance):

- CPE4 (k=0/5): per-GP compatible strain B_q u (+ the kernel's B-bar
  volumetric correction (CPE4: always), and the centroid-volume B-bar of the
  k=5 elastic-only kernel). k=5 is linear-elastic-only by construction.
- CPE4I (k=1/11): per-GP strain B_q u + M_q alpha with alpha from the same
  element-internal equilibrium solve as the kernel (fa(alpha) = 0, up to 30
  iterations from the converged SDVs as base). k=1 has no rotation.
- CPE4R (k=2/13): single centroid point: Green-Lagrange strain from the
  centroid deformation gradient F0 (Total Lagrangian, exactly as the kernel),
  PK2 from the material, pushed to Cauchy with F0.
- CPE4H (k=3/12): per-GP B-bar strain eps*_q with the element-average volume
  (Q1P0); hyperelastic laws split into per-GP deviatoric stress plus the
  single element pressure p_mean = K_bulk * eps_vol_avg.

Corotational elements run the same local computation on the frame-local
displacements (least-squares frame for the generic wrapper kernels k=0,6,7,9,10
under NLGEOM; edge frame for the dedicated CR kernels k=5,11,12,13,14) and the
local Cauchy is rotated back (RT*S*R). Weights are reference volumes, or
deformed volumes (1+tr(eps)) under NLGEOM, matching the force-based mean
(1/v) sum f(x)x the t12 criterion uses.

Hyperelastic CPE4/CPE4I/CPE4H finite-strain mismatch (kernel feeds a
small-strain eps to a finite-strain law) is NOT papered over here: the
recovery replicates the kernel, and the remaining large-strain gaps are
tabulated, not hidden. No silent 0 and no default E/nu fallback anywhere:
unbuildable gradients or failed constitutive calls give NaN + one warning.
"""

from __future__ import annotations
import warnings
from typing import Any, Dict, List, Optional, Tuple, Sequence
import numpy as np

from dispsolver.element2d import local_line_search as line_search
from dispsolver.material3d.numba_materials import (
    material_dispatch_2d,
    material_dispatch_3d,
    is_hyperelastic_material,
)
from dispsolver.model.element_catalog import KERNELS as _KERNELS_2D
from dispsolver.model.element_catalog import THERMAL_STRAIN_KERNELS_2D as _THERMAL_KERNELS_2D
from dispsolver.model.element_catalog import cr_wrapped_kernels as _cr_wrapped_kernels
from dispsolver.output.peeq import element_peeq, warn_unsupported_variables
from dispsolver.output.variables import FieldPosition, FieldType
from dispsolver.output.contact_fields import recover_contact_fields
from dispsolver.output.field_data import FieldOutput
from dispsolver.element3d.hyperelastic_eas_numba import element_cauchy
from dispsolver.model.element_catalog import KERNELS as _KERNELS


# Standard Q4 shape function derivatives at centroid (xi=0, eta=0)
_Q4_DN_DXI_CENTROID = np.array([
    [-0.25,  0.25,  0.25, -0.25],
    [-0.25, -0.25,  0.25,  0.25]
], dtype=np.float64)

_Q4_GP1D = 1.0 / np.sqrt(3.0)
_Q4_GPS = np.array([
    [-_Q4_GP1D, -_Q4_GP1D],
    [_Q4_GP1D, -_Q4_GP1D],
    [_Q4_GP1D, _Q4_GP1D],
    [-_Q4_GP1D, _Q4_GP1D],
], dtype=np.float64)
_Q4_WTS = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

_CPE4H_TYPES = {"CPE4H", "CPS4H", "Q4_HYBRID"}
_CPS_TYPES = {"CPS4", "CPS4I", "CPS4H", "CPS4R", "CPS4IH", "CPS4RH",
              "CPS3", "CPS3H", "CPS6", "CPS6M", "CPS6MH", "CPS6H",
              "CPS8", "CPS8H", "CPS8R", "CPS8RH"}
_LS_CR_KERNELS = {0, 6, 7, 9, 10}   # generic least-squares wrapper under NLGEOM
_EDGE_CR_KERNELS = {5, 11, 12, 13, 14, 21}  # edge-frame CR kernels
_N_ENH = 5  # CPE4I internal modes (4 Simo-Rifai + 1 volumetric)

_WARNED: set = set()


def _warn_once(key: str, msg: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(msg, UserWarning, stacklevel=3)


def _element_initial_rotation_2d(el: Any, u_arr: np.ndarray, mesh: Any,
                                 nid_to_idx: Dict[int, int], kernel: Any,
                                 nlgeom: bool) -> np.ndarray:
    """Frame the element's initial stress is carried in (A13-1, 2D mirror).

    Returns the GLOBAL-from-local rotation Q (so the output contribution is
    Q s0 Q^T):  Q = the CR frame the kernel runs in under NLGEOM
    (least-squares for k=0,6,7,9,10; edge frame for k=5,11,12,13,21 and the
    base-side frame for k=14), I otherwise.
    """
    node_ids = list(getattr(el, "node_ids", []))
    n_nodes = len(node_ids)
    if not nlgeom:
        return np.eye(2)
    coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in node_ids],
                      dtype=np.float64)
    u_elem = np.zeros(2 * n_nodes, dtype=np.float64)
    for a, nid in enumerate(node_ids):
        u_elem[2 * a:2 * a + 2] = u_arr[nid_to_idx[nid]]
    try:
        if kernel in (5, 11, 12, 13, 21) and n_nodes == 4:
            return _edge_frame_quad_numpy(coords, u_elem)[0].T
        if kernel == 14 and n_nodes == 6:
            # base-side frame (mirror of _extract_corotational_frame_tri6_2d)
            x_curr = coords + u_elem.reshape(-1, 2)
            v_ref = coords[1] - coords[0]
            v_cur = x_curr[1] - x_curr[0]
            lr = float(np.hypot(v_ref[0], v_ref[1])) or 1e-14
            lc = float(np.hypot(v_cur[0], v_cur[1])) or 1e-14
            er, ec = v_ref / lr, v_cur / lc
            c = float(ec[0] * er[0] + ec[1] * er[1])
            s = float(ec[1] * er[0] - ec[0] * er[1])
            return np.array([[c, -s], [s, c]], dtype=np.float64)
        if kernel in (0, 6, 7, 9, 10):
            return _ls_frame_numpy(coords, u_elem)[0].T
    except Exception:
        return np.eye(2)
    return np.eye(2)


def recover_2d_fields(
    solver: Any,
    requested_vars: Sequence[str],
    position: FieldPosition = FieldPosition.INTEGRATION_POINTS
) -> Dict[str, FieldOutput]:
    """Recover requested field outputs from a converged 2D solver state."""
    warn_unsupported_variables(requested_vars)
    res: Dict[str, FieldOutput] = {}
    mesh = solver.mesh
    n_nodes = len(mesh.nodes)
    nid_to_idx = mesh.node_id_to_index()
    u = solver.dof_map.gather_translational(solver.u)  # dim * node + d, whatever the global numbering
    elements_list = list(mesh.elements.values())
    n_elems = len(elements_list)
    node_labels = np.array(sorted(nid_to_idx, key=nid_to_idx.get), dtype=np.int32)  # in row order
    elem_labels = np.array([el.id for el in elements_list], dtype=np.int32)

    # 1. Nodal Displacement Field 'U' & Coordinates 'COORD'
    u_arr = u.reshape(-1, 2)
    if "U" in requested_vars:
        res["U"] = FieldOutput(
            name="U",
            description="Spatial displacement",
            field_type=FieldType.VECTOR,
            position=FieldPosition.NODES,
            data=u_arr,
            labels=node_labels,
            component_labels=("U1", "U2")
        )
    if "COORD" in requested_vars:
        x0 = mesh.nodes_array()
        coords = x0[:, :2] + u_arr
        res["COORD"] = FieldOutput(
            name="COORD",
            description="Current coordinates",
            field_type=FieldType.VECTOR,
            position=FieldPosition.NODES,
            data=coords,
            labels=node_labels,
            component_labels=("COORD1", "COORD2")
        )

    # 2. Reaction Force 'RF'
    if "RF" in requested_vars and hasattr(solver, "f_int") and getattr(solver, "f_int") is not None:
        reaction = np.zeros(solver.num_dofs)
        fixed = list(getattr(solver, "fixed_dofs", ()))
        reaction[fixed] = solver.f_int[fixed]
        rf_arr = solver.dof_map.gather_translational(reaction).reshape(n_nodes, 2)
        res["RF"] = FieldOutput(
            name="RF",
            description="Reaction force",
            field_type=FieldType.VECTOR,
            position=FieldPosition.NODES,
            data=rf_arr,
            labels=node_labels,
            component_labels=("RF1", "RF2")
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
        s_data = np.full((n_elems, 4), np.nan, dtype=np.float64)   # [S11, S22, S33, S12]
        le_data = np.full((n_elems, 4), np.nan, dtype=np.float64)  # [LE11, LE22, LE33, 2LE12]
        e_data = np.full((n_elems, 4), np.nan, dtype=np.float64)   # [E11, E22, E33, 2E12]
        peeq_data = np.zeros(n_elems, dtype=np.float64)

        elem_mat_types = getattr(solver, "elem_mat_types", None)
        elem_props = getattr(solver, "elem_props", None)
        elem_sdvs = getattr(solver, "elem_sdvs", None)
        elem_kernel = _element_kernel_map(solver, elements_list)
        if need_peeq:
            peeq_data = element_peeq(solver, elements_list, elem_kernel, 2)
        nlgeom = bool(getattr(solver, "nlgeom", False))
        elem_stress_init = getattr(solver, "elem_stress_init", None)
        thermal_stress_rows = None
        if hasattr(solver, "element_thermal_stress"):
            T_conv = np.array(solver.nodal_temperature, dtype=np.float64, copy=True)
            thermal_stress_rows = solver.element_thermal_stress(T_conv)

        for e_idx, el in enumerate(elements_list):
            et = str(getattr(el, "elem_type", getattr(el, "type", ""))).upper()
            F2d = _compute_2d_centroid_F(el, u_arr, mesh, nid_to_idx)
            if F2d is None:
                _warn_once(f"grad:{et}",
                           f"recovery2d: no centroid gradient for element type {et!r} "
                           f"({len(getattr(el, 'node_ids', []))} nodes); S/E/LE are NaN")
                continue

            # Full 3D embedded deformation gradient (plane strain: F33=1, F13=F23=0)
            F3d = np.eye(3, dtype=np.float64)
            F3d[:2, :2] = F2d

            C = F3d.T @ F3d
            E3d = 0.5 * (C - np.eye(3))
            # stress and strain come from the element kernel's own Gauss points
            ih = None
            if elem_kernel.get(e_idx) in _KERNEL_VALUE_IDS and (need_stress or need_e or need_le):
                ih = _recover_kernel_values(el, et, e_idx, u_arr, mesh, nid_to_idx, elem_mat_types,
                                            elem_props, elem_sdvs, elem_kernel[e_idx], nlgeom)
            if need_e:
                e_data[e_idx] = [E3d[0, 0], E3d[1, 1], E3d[2, 2], 2.0 * E3d[0, 1]]

            if need_le:
                vals, vecs = np.linalg.eigh(C[:2, :2])
                vals = np.maximum(vals, 1e-12)
                logC2d = vecs @ np.diag(np.log(vals)) @ vecs.T
                LE2d = 0.5 * logC2d
                le_data[e_idx] = [LE2d[0, 0], LE2d[1, 1], 0.0, 2.0 * LE2d[0, 1]]
            if ih is not None:                  # small-strain kernel: E and LE are its strain
                if need_e:
                    e_data[e_idx] = ih[1]
                if need_le:
                    le_data[e_idx] = ih[1]
            elif elem_kernel.get(e_idx) in _KERNEL_VALUE_IDS:
                if need_e:
                    e_data[e_idx] = np.nan
                if need_le:
                    le_data[e_idx] = np.nan

            # Cauchy Stress via the element's own kernel measure (never a default E/nu)
            if need_stress:
                if elem_kernel.get(e_idx) in _KERNEL_VALUE_IDS:
                    sig4 = None if ih is None else ih[0]
                else:
                    sig4 = _recover_element_cauchy(
                        el, et, e_idx, u_arr, mesh, nid_to_idx,
                        elem_mat_types, elem_props, elem_sdvs,
                        elem_kernel.get(e_idx, None), nlgeom)
                if sig4 is not None:
                    # *INITIAL CONDITIONS, TYPE=STRESS (A13-1): s0 is carried
                    # with the element frame (the "added" force is assembled on
                    # the element-frame reference coords and rotated by the CR
                    # rotation), so the output contribution is R s0 R^T.  2D
                    # storage is Abaqus plane order [xx,yy,zz,xy] == the
                    # s_data column order -- no permutation.
                    k_id = elem_kernel.get(e_idx, None)
                    add_out = None
                    if (elem_stress_init is not None and k_id is not None
                            and _KERNELS_2D[2][k_id].initial_stress):
                        s0 = np.asarray(elem_stress_init[e_idx], dtype=np.float64).ravel()[:4]
                        if np.all(np.isfinite(s0)) and np.any(s0 != 0.0):
                            R0 = _element_initial_rotation_2d(
                                el, u_arr, mesh, nid_to_idx, k_id, nlgeom)
                            s0_t = np.array([[s0[0], s0[3]], [s0[3], s0[1]]])
                            wg = R0 @ s0_t @ R0.T
                            add_out = np.array([wg[0, 0], wg[1, 1], s0[2], wg[0, 1]])
                    if (k_id is not None and k_id in _THERMAL_KERNELS_2D
                            and thermal_stress_rows is not None):
                        sth = thermal_stress_rows[e_idx]
                        if np.all(np.isfinite(sth)) and np.any(sth != 0.0):
                            R0 = _element_initial_rotation_2d(
                                el, u_arr, mesh, nid_to_idx, k_id, nlgeom)
                            sth_t = np.array([[sth[0], sth[3]], [sth[3], sth[1]]])
                            wg = R0 @ sth_t @ R0.T
                            sth_out = np.array([wg[0, 0], wg[1, 1], sth[2], wg[0, 1]])
                            add_out = sth_out if add_out is None else add_out + sth_out
                    if add_out is not None:
                        sig4 = sig4 + add_out
                    s_data[e_idx] = sig4
                else:
                    _warn_once(f"stress:{et}",
                               f"recovery2d: material stress failed for element type {et!r}; S is NaN")


        # Compute derived stress invariants if needed (NaN propagates: no silent 0)
        if need_mises:
            mises_sq = 0.5 * ((s_data[:, 0] - s_data[:, 1])**2 + (s_data[:, 1] - s_data[:, 2])**2 + (s_data[:, 2] - s_data[:, 0])**2) + 3.0 * s_data[:, 3]**2
            mises_data = np.sqrt(np.maximum(mises_sq, 0.0))

        if need_maxp or need_midp or need_minp:
            maxp_data = np.full(n_elems, np.nan, dtype=np.float64)
            midp_data = np.full(n_elems, np.nan, dtype=np.float64)
            minp_data = np.full(n_elems, np.nan, dtype=np.float64)
            for i in range(n_elems):
                s11, s22, s33, s12 = s_data[i]
                if not (np.isfinite(s11) and np.isfinite(s22) and np.isfinite(s33) and np.isfinite(s12)):
                    continue
                r = np.sqrt(0.25 * (s11 - s22)**2 + s12**2)
                c = 0.5 * (s11 + s22)
                vals = sorted([float(c + r), float(c - r), float(s33)], reverse=True)
                maxp_data[i] = vals[0]
                midp_data[i] = vals[1]
                minp_data[i] = vals[2]

        if need_press:
            press_data = -(s_data[:, 0] + s_data[:, 1] + s_data[:, 2]) / 3.0

        if position == FieldPosition.NODES:
            if need_s:
                nodal_s = _average_2d_to_nodes(s_data, elements_list, n_nodes, nid_to_idx)
                res["S"] = FieldOutput("S", "Cauchy stress (Nodal)", FieldType.TENSOR_2D_PLANAR, FieldPosition.NODES, nodal_s, node_labels)
            if need_mises:
                nodal_mises = _average_2d_to_nodes(mises_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MISES"] = FieldOutput("MISES", "Von Mises equivalent stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_mises.flatten(), node_labels, component_labels=("MISES",))
            if need_maxp:
                nodal_maxp = _average_2d_to_nodes(maxp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MAXP"] = FieldOutput("MAXP", "Maximum principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_maxp.flatten(), node_labels, component_labels=("MAXP",))
            if need_midp:
                nodal_midp = _average_2d_to_nodes(midp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MIDP"] = FieldOutput("MIDP", "Intermediate principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_midp.flatten(), node_labels, component_labels=("MIDP",))
            if need_minp:
                nodal_minp = _average_2d_to_nodes(minp_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["MINP"] = FieldOutput("MINP", "Minimum principal stress (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_minp.flatten(), node_labels, component_labels=("MINP",))
            if need_press:
                nodal_press = _average_2d_to_nodes(press_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["PRESS"] = FieldOutput("PRESS", "Hydrostatic pressure (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_press.flatten(), node_labels, component_labels=("PRESS",))
            if need_le:
                nodal_le = _average_2d_to_nodes(le_data, elements_list, n_nodes, nid_to_idx)
                res["LE"] = FieldOutput("LE", "Logarithmic strain (Nodal)", FieldType.TENSOR_2D_PLANAR, FieldPosition.NODES, nodal_le, node_labels)
            if need_e:
                nodal_e = _average_2d_to_nodes(e_data, elements_list, n_nodes, nid_to_idx)
                res["E"] = FieldOutput("E", "Strain (Nodal)", FieldType.TENSOR_2D_PLANAR, FieldPosition.NODES, nodal_e, node_labels)
            if need_peeq:
                nodal_peeq = _average_2d_to_nodes(peeq_data[:, None], elements_list, n_nodes, nid_to_idx)
                res["PEEQ"] = FieldOutput("PEEQ", "Equivalent plastic strain (Nodal)", FieldType.SCALAR, FieldPosition.NODES, nodal_peeq, node_labels)
        else:
            if need_s:
                res["S"] = FieldOutput("S", "Cauchy stress", FieldType.TENSOR_2D_PLANAR, FieldPosition.CENTROID, s_data, elem_labels)
            if need_mises:
                res["MISES"] = FieldOutput("MISES", "Von Mises equivalent stress", FieldType.SCALAR, FieldPosition.CENTROID, mises_data, elem_labels, component_labels=("MISES",))
            if need_maxp:
                res["MAXP"] = FieldOutput("MAXP", "Maximum principal stress", FieldType.SCALAR, FieldPosition.CENTROID, maxp_data, elem_labels, component_labels=("MAXP",))
            if need_midp:
                res["MIDP"] = FieldOutput("MIDP", "Intermediate principal stress", FieldType.SCALAR, FieldPosition.CENTROID, midp_data, elem_labels, component_labels=("MIDP",))
            if need_minp:
                res["MINP"] = FieldOutput("MINP", "Minimum principal stress", FieldType.SCALAR, FieldPosition.CENTROID, minp_data, elem_labels, component_labels=("MINP",))
            if need_press:
                res["PRESS"] = FieldOutput("PRESS", "Hydrostatic pressure", FieldType.SCALAR, FieldPosition.CENTROID, press_data, elem_labels)
            if need_le:
                res["LE"] = FieldOutput("LE", "Logarithmic strain", FieldType.TENSOR_2D_PLANAR, FieldPosition.CENTROID, le_data, elem_labels)
            if need_e:
                res["E"] = FieldOutput("E", "Strain", FieldType.TENSOR_2D_PLANAR, FieldPosition.CENTROID, e_data, elem_labels)
            if need_peeq:
                res["PEEQ"] = FieldOutput("PEEQ", "Equivalent plastic strain", FieldType.SCALAR, FieldPosition.CENTROID, peeq_data, elem_labels)

    # 4. Contact Variables: CPRESS, COPEN, CSHEAR, CSTATUS, CSLIP
    res.update(recover_contact_fields(solver, requested_vars, 2))

    return res


# ---------------------------------------------------------------------------
# element dispatch + per-GP kernel-parity stress
# ---------------------------------------------------------------------------

def _element_kernel_map(solver: Any, elements_list: List[Any]) -> Dict[int, int]:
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


def _mat_props_sdv(elem_mat_types: Any, elem_props: Any, elem_sdvs: Any,
                   e_idx: int, n_gp: int):
    """(mat_type, props copy, per-GP SDV copies). None on missing inputs."""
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


def _push_cauchy(S4: np.ndarray, F2: np.ndarray) -> np.ndarray:
    """Push a 4-comp [S11,S22,S33,S12] PK2 (F33=1 plane strain) to Cauchy."""
    F3 = np.eye(3)
    F3[:2, :2] = F2
    detF = float(np.linalg.det(F3))
    if not np.isfinite(detF) or detF <= 0.0:
        return np.full(4, np.nan)
    S = np.array([[S4[0], S4[3], 0.0], [S4[3], S4[1], 0.0], [0.0, 0.0, S4[2]]])
    sg = (F3 @ S @ F3.T) / detF
    return np.array([sg[0, 0], sg[1, 1], sg[2, 2], sg[0, 1]])


def _wavg(stresses: List[np.ndarray], weights: List[float]) -> Optional[np.ndarray]:
    tot = float(sum(weights))
    if not np.isfinite(tot) or tot <= 0.0:
        return None
    acc = np.zeros(4)
    for s, w in zip(stresses, weights):
        if s is None or not np.all(np.isfinite(s)):
            return None
        acc += s * w
    return acc / tot


def _recover_element_cauchy(el: Any, et: str, e_idx: int,
                            u_nodes: np.ndarray, mesh: Any, nid_to_idx: Dict[int, int],
                            elem_mat_types: Any, elem_props: Any, elem_sdvs: Any,
                            kernel: Any = None, nlgeom: bool = False) -> Optional[np.ndarray]:
    """Volume-averaged element Cauchy stress [S11, S22, S33, S12].

    Routes to the kernel-parity per-GP path for the four quad families
    (CPE4 k=0/5, CPE4I k=1/11, CPE4R k=2/13, CPE4H k=3/12); any other element
    keeps the centroid small-strain path. Returns None on missing inputs or
    failed constitutive calls (caller stores NaN + warns). SDVs are copies,
    dt=0 throughout.
    """
    rule = _KERNELS[2][kernel].hyperelastic_rule if kernel in _KERNELS[2] else ""
    if rule:
        try:
            idx = [nid_to_idx[n] for n in el.node_ids]
            points = element_cauchy(rule, np.array([[mesh.nodes[n].x, mesh.nodes[n].y] for n in el.node_ids]),
                                    np.asarray(u_nodes, float).reshape(-1, 2)[idx], int(elem_mat_types[e_idx]),
                                    elem_props[e_idx], elem_sdvs[e_idx])
        except (KeyError, TypeError, IndexError):
            points = None
        if points is None:
            return None
        S = np.average(points[0], axis=0, weights=points[2])
        return np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1]])
    node_ids = list(getattr(el, "node_ids", []))
    if kernel in _KERNEL_VALUE_IDS:
        ih = _recover_kernel_values(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                                    elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
        return None if ih is None else ih[0]
    if len(node_ids) != 4:
        return _recover_centroid_fallback(
            el, et, e_idx, u_nodes, mesh, nid_to_idx,
            elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if et in _CPE4H_TYPES or kernel in (3, 12):
        return _recover_cpe4h(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                              elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if kernel in (2, 13, 29):
        return _recover_cpe4r(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                              elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if kernel in (1, 11):
        return _recover_cpe4i(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                              elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if kernel in (0, 5):
        return _recover_cpe4(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                             elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)
    if kernel is None:
        # No dispatch map (e.g. hand-built solvers): pick by element type.
        if et in ("CPE4", "CPS4", "Q4_EAS", "Q4_HYBRID",
                  "Q4_REDUCED", "Q4_COROTATIONAL"):
            return _recover_cpe4(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                                 elem_mat_types, elem_props, elem_sdvs, 0, nlgeom)
        if et in ("CPE4R", "CPS4R"):
            return _recover_cpe4r(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                                  elem_mat_types, elem_props, elem_sdvs, 2, nlgeom)
        if et in ("CPE4I", "CPS4I"):
            return _recover_cpe4i(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                                  elem_mat_types, elem_props, elem_sdvs, 1, nlgeom)
    return _recover_centroid_fallback(
        el, et, e_idx, u_nodes, mesh, nid_to_idx,
        elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom)


# ---------------------------------------------------------------------------
# shared frame helpers (numpy mirrors of the numba kernels)
# ---------------------------------------------------------------------------

def _edge_frame_quad_numpy(coords: np.ndarray, u_elem: np.ndarray):
    """Numpy mirror of ``_extract_corotational_variational_quad2d`` (4 nodes)."""
    x_curr = coords + u_elem.reshape(-1, 2)
    v1_ref = 0.5 * ((coords[1] + coords[2]) - (coords[0] + coords[3]))
    v1_cur = 0.5 * ((x_curr[1] + x_curr[2]) - (x_curr[0] + x_curr[3]))
    len_cur = float(np.hypot(v1_cur[0], v1_cur[1])) or 1e-14
    len_ref = float(np.hypot(v1_ref[0], v1_ref[1])) or 1e-14
    e1_ref = v1_ref / len_ref
    e1_cur = v1_cur / len_cur
    c = float(e1_cur[0] * e1_ref[0] + e1_cur[1] * e1_ref[1])
    s = float(e1_cur[1] * e1_ref[0] - e1_cur[0] * e1_ref[1])
    R = np.array([[c, s], [-s, c]], dtype=np.float64)
    xc_ref = coords.mean(axis=0)
    xc_cur = x_curr.mean(axis=0)
    u_loc = np.zeros(8, dtype=np.float64)
    for a in range(4):
        xl = R @ (x_curr[a] - xc_cur)
        u_loc[2 * a:2 * a + 2] = xl - (coords[a] - xc_ref)
    return R, u_loc


def _ls_frame_numpy(coords: np.ndarray, u_elem: np.ndarray):
    """Numpy mirror of the least-squares frame in ``corotational_local_mesh_2d``."""
    nn = coords.shape[0]
    u2 = u_elem.reshape(-1, 2)
    Xc = coords.mean(axis=0)
    xc = (coords + u2).mean(axis=0)
    m00 = m01 = m11 = 0.0
    p00 = p01 = p10 = p11 = 0.0
    for a in range(nn):
        dX = coords[a] - Xc
        dx = coords[a] + u2[a] - xc
        m00 += dX[0] * dX[0]
        m01 += dX[0] * dX[1]
        m11 += dX[1] * dX[1]
        p00 += dx[0] * dX[0]
        p01 += dx[0] * dX[1]
        p10 += dx[1] * dX[0]
        p11 += dx[1] * dX[1]
    det_m = m00 * m11 - m01 * m01
    tr_m = m00 + m11
    if det_m > 1e-12 * tr_m * tr_m:
        i00, i01, i11 = m11 / det_m, -m01 / det_m, m00 / det_m
        f00 = p00 * i00 + p01 * i01
        f01 = p00 * i01 + p01 * i11
        f10 = p10 * i00 + p11 * i01
        f11 = p10 * i01 + p11 * i11
        th = float(np.arctan2(f10 - f01, f00 + f11))
    else:
        sd = float(np.sum((coords - Xc) * ((coords + u2) - xc)))
        sc = float((coords - Xc)[:, 0] @ ((coords + u2) - xc)[:, 1]
                   - (coords - Xc)[:, 1] @ ((coords + u2) - xc)[:, 0])
        th = float(np.arctan2(sc, sd))
    c, s = float(np.cos(th)), float(np.sin(th))
    R = np.array([[c, s], [-s, c]], dtype=np.float64)
    u_loc = np.zeros(2 * nn, dtype=np.float64)
    for a in range(nn):
        u_loc[2 * a:2 * a + 2] = R @ (coords[a] + u2[a] - xc) - (coords[a] - Xc)
    return R, u_loc


def _rotate_stress_to_global(s_loc: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a local [S11, S22, S33, S12] Cauchy stress to global via RT*S*R."""
    RT = R.T
    Sl = np.array([[s_loc[0], s_loc[3]], [s_loc[3], s_loc[1]]], dtype=np.float64)
    Sg = RT @ Sl @ R
    return np.array([Sg[0, 0], Sg[1, 1], float(s_loc[2]), Sg[0, 1]], dtype=np.float64)


def _elem_coords_u(el: Any, mesh: Any, nid_to_idx: Dict[int, int],
                   u_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    node_ids = list(getattr(el, "node_ids", []))
    coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in node_ids],
                      dtype=np.float64)
    nn = len(node_ids)
    u_elem = np.zeros(2 * nn, dtype=np.float64)
    for a, nid in enumerate(node_ids):
        u_elem[2 * a:2 * a + 2] = u_nodes[nid_to_idx[nid]]
    return coords, u_elem


# ---------------------------------------------------------------------------
# Kernels that return their own Gauss point values: CPE6 (7), CPE6M (8, 14),
# CPE8/8R (9, 10), CAX8/8R/4 (15-17), CPE4IH (20, 21)
# ---------------------------------------------------------------------------

_KERNEL_VALUE_IDS = frozenset({7, 8, 9, 10, 14, 15, 16, 17, 20, 21})


def _recover_kernel_values(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                           elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    """(S [11,22,33,12], E [11,22,33,2*12]) averaged over the element volume, or None.

    The element kernel evaluates the element from a copy of the converged state with dt=0 (no new plastic
    or viscous flow) and returns its Gauss point values. Co-rotated kernels get the same local
    displacements as in the assembly; S is rotated back.
    """
    if elem_mat_types is None or elem_props is None:
        return None
    coords, u_elem = _elem_coords_u(el, mesh, nid_to_idx, u_nodes)
    R = None                                                    # current -> local frame
    if kernel == 21:
        from dispsolver.element2d.cr_wrapper_2d import _extract_corotational_variational_quad2d
        R, u_elem = _extract_corotational_variational_quad2d(coords, u_elem)[:2]
    elif kernel == 14:
        from dispsolver.element2d.cr_wrapper_2d import _extract_corotational_frame_tri6_2d
        R, u_elem = _extract_corotational_frame_tri6_2d(coords, u_elem)[:2]
    elif nlgeom and kernel in _cr_wrapped_kernels(2):
        from dispsolver.element2d.cr_generic_2d import corotational_local_mesh_2d
        conn = np.arange(len(coords), dtype=np.int64).reshape(1, -1)
        _, _, u_elem, cs = corotational_local_mesh_2d(coords, conn, u_elem)
        R = np.array([[cs[0, 0], cs[0, 1]], [-cs[0, 1], cs[0, 0]]])
    mat_type = int(elem_mat_types[e_idx])
    props = np.array(elem_props[e_idx], dtype=np.float64)
    sdvs = (np.array(elem_sdvs[e_idx], dtype=np.float64) if elem_sdvs is not None else np.zeros((9, 0)))
    gp = np.zeros((9, 9))
    args = (coords, np.ascontiguousarray(u_elem), mat_type, props, sdvs, 0.0)
    if kernel in (20, 21):
        from dispsolver.element2d.cpe4ih_numba import compute_cpe4ih_nonlinear_numba
        err = compute_cpe4ih_nonlinear_numba(*args, gp)[2]
    elif kernel == 7:
        from dispsolver.element2d.cpe6_numba import compute_cpe6_element_numba
        err = compute_cpe6_element_numba(*args, None, gp)[2]
    elif kernel in (8, 14):
        from dispsolver.element2d.cpe6m_numba import compute_cpe6m_element_numba
        err = compute_cpe6m_element_numba(*args, None, gp)[2]
    elif kernel == 17:
        from dispsolver.element2d.cpe4_numba import compute_cpe4_element_numba
        err = compute_cpe4_element_numba(*args, None, True, False, gp)[2]
    else:
        from dispsolver.element2d.cpe8_numba import compute_cpe8_element_numba
        err = compute_cpe8_element_numba(*args, None, kernel in (10, 16), kernel in (15, 16), gp)[2]
    total = gp[:, 8].sum()
    if err != 0 or not np.all(np.isfinite(gp)) or total <= 0.0:
        return None
    avg = gp[:, 8] @ gp[:, :8] / total
    S, E = avg[0:4].copy(), avg[4:8].copy()
    if R is not None:
        S = _rotate_stress_to_global(S, R)
    if et in _CPS_TYPES:
        S[2] = 0.0
    return S, E


# ---------------------------------------------------------------------------
# CPE4 (k=0/5): per-GP compatible strain (+ kernel B-bar variants)
# ---------------------------------------------------------------------------

def _recover_cpe4(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                  elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    mp = _mat_props_sdv(elem_mat_types, elem_props, elem_sdvs, e_idx, 4)
    if mp is None:
        return None
    mat_type, props, sdv4 = mp
    coords, u_elem = _elem_coords_u(el, mesh, nid_to_idx, u_nodes)
    R = None
    if kernel == 5:
        # elastic-only co-rotational kernel: edge frame + centroid-volume B-bar
        R, u_elem = _edge_frame_quad_numpy(coords, u_elem)
        Bq, dVq = _qp_cpe4_data(coords)
        Bc = _centroid_B(coords)
        if Bc is None:
            return None
        strains = []
        for q in range(4):
            B = Bq[q].copy()
            for j in range(8):
                trB = (B[0, j] + B[1, j]) * 0.5
                trB0 = Bc[j] * 0.5
                B[0, j] += -trB + trB0
                B[1, j] += -trB + trB0
            strains.append(B @ u_elem)
    else:
        if kernel == 0 and nlgeom:
            R, u_elem = _ls_frame_numpy(coords, u_elem)
        Bq, dVq = _qp_cpe4_data(coords)
        if Bq is None:
            return None
        nu = float(props[1]) if len(props) > 1 else 0.3
        if nu > 0.499999:
            nu = 0.499999
        # kernel B-bar: element-averaged (B0+B1) volumetric part (kernel 0 keeps CPS4 fully integrated)
        Bvb = np.zeros(8)
        tot = 0.0
        for q in range(4):
            for m in range(8):
                Bvb[m] += (Bq[q, 0, m] + Bq[q, 1, m]) * dVq[q]
            tot += dVq[q]
        if tot <= 0.0:
            return None
        Bvb /= tot
        bbar = not (kernel == 0 and et in _CPS_TYPES)
        strains = []
        for q in range(4):
            B = Bq[q].copy()
            for m in range(8):
                d = (Bvb[m] - B[0, m] - B[1, m]) / 2.0 if bbar else 0.0
                B[0, m] += d
                B[1, m] += d
            strains.append(B @ u_elem)
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    for q in range(4):
        S4 = _small_strain_cauchy(strains[q], mat_type, props, sdv4[q])
        if S4 is None:
            return None
        stresses.append(S4)
        weights.append(dVq[q] * (1.0 + strains[q][0] + strains[q][1]) if nlgeom else dVq[q])
    avg = _wavg(stresses, weights)
    if avg is None:
        return None
    out = _rotate_stress_to_global(avg, R) if R is not None else avg
    if et in _CPS_TYPES:
        out[2] = 0.0
    return out


def _centroid_B(coords: np.ndarray) -> Optional[np.ndarray]:
    """Volumetric row B_vol0 (length 8) at the centroid (cpe4_cr kernel)."""
    J0 = _Q4_DN_DXI_CENTROID @ coords
    detJ0 = float(np.linalg.det(J0))
    if not np.isfinite(detJ0) or abs(detJ0) <= 1e-14:
        return None
    dNdx = np.linalg.inv(J0) @ _Q4_DN_DXI_CENTROID
    Bv = np.zeros(8)
    for a in range(4):
        Bv[2 * a] = dNdx[0, a]
        Bv[2 * a + 1] = dNdx[1, a]
    return Bv


def _qp_cpe4_data(coords: np.ndarray):
    Bq = np.zeros((4, 3, 8))
    dVq = np.zeros(4)
    for q in range(4):
        dN = _q4_derivs(_Q4_GPS[q, 0], _Q4_GPS[q, 1])
        J = dN @ coords
        detJ = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None, None
        dNdx = np.linalg.inv(J) @ dN
        B = np.zeros((3, 8))
        for a in range(4):
            B[0, 2 * a] = dNdx[0, a]
            B[1, 2 * a + 1] = dNdx[1, a]
            B[2, 2 * a] = dNdx[1, a]
            B[2, 2 * a + 1] = dNdx[0, a]
        Bq[q] = B
        dVq[q] = detJ * _Q4_WTS[q]
    return Bq, dVq


# ---------------------------------------------------------------------------
# CPE4I (k=1/11): EAS with element-internal alpha solve
# ---------------------------------------------------------------------------

def _eas_basis(coords: np.ndarray):
    """Mirror of compute_cpe4i lines 150-194: Bq, Mq(4,3,5), dVq."""
    dN0 = _shape_derivs_cpe4i(0.0, 0.0)
    J0 = dN0 @ coords
    detJ0 = float(J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0])
    if not np.isfinite(detJ0) or detJ0 <= 1e-14:
        return None
    T = _voigt_T0(J0)
    Bq = np.zeros((4, 3, 8))
    Mq = np.zeros((4, 3, _N_ENH))
    dVq = np.zeros(4)
    for q in range(4):
        dN = _shape_derivs_cpe4i(_Q4_GPS[q, 0], _Q4_GPS[q, 1])
        J = dN @ coords
        detJ = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
        if not np.isfinite(detJ) or detJ <= 1e-14:
            return None
        invJ = np.linalg.inv(J)
        dNdx = invJ @ dN
        B = np.zeros((3, 8))
        for a in range(4):
            B[0, 2 * a] = dNdx[0, a]
            B[1, 2 * a + 1] = dNdx[1, a]
            B[2, 2 * a] = dNdx[1, a]
            B[2, 2 * a + 1] = dNdx[0, a]
        Bq[q] = B
        xi, eta = _Q4_GPS[q, 0], _Q4_GPS[q, 1]
        M0 = np.zeros((3, 4))
        M0[0, 0] = xi
        M0[1, 1] = eta
        M0[2, 2] = xi
        M0[2, 3] = eta
        M = (detJ0 / detJ) * (T @ M0)
        Mq[q, :, :4] = M
        Mq[q, 0, 4] = (detJ0 / detJ) * xi * eta
        Mq[q, 1, 4] = (detJ0 / detJ) * xi * eta
        dVq[q] = detJ * _Q4_WTS[q]
    return Bq, Mq, dVq


def _voigt_T0(J0: np.ndarray) -> np.ndarray:
    detJ0 = J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0]
    invJ00 = J0[1, 1] / detJ0
    invJ01 = -J0[0, 1] / detJ0
    invJ10 = -J0[1, 0] / detJ0
    invJ11 = J0[0, 0] / detJ0
    T = np.zeros((3, 3))
    T[0, 0] = invJ00 * invJ00
    T[0, 1] = invJ01 * invJ01
    T[0, 2] = invJ00 * invJ01
    T[1, 0] = invJ10 * invJ10
    T[1, 1] = invJ11 * invJ11
    T[1, 2] = invJ10 * invJ11
    T[2, 0] = 2.0 * invJ00 * invJ10
    T[2, 1] = 2.0 * invJ01 * invJ11
    T[2, 2] = invJ00 * invJ11 + invJ01 * invJ10
    return T


def _recover_cpe4i(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                   elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    mp = _mat_props_sdv(elem_mat_types, elem_props, elem_sdvs, e_idx, 4)
    if mp is None:
        return None
    mat_type, props, sdv4 = mp
    coords, u_elem = _elem_coords_u(el, mesh, nid_to_idx, u_nodes)
    R = None
    if kernel == 11 and nlgeom:
        R, u_elem = _edge_frame_quad_numpy(coords, u_elem)
    basis = _eas_basis(coords)
    if basis is None:
        return None
    Bq, Mq, dVq = basis
    n = len(sdv4[0])
    base = [np.array(s, copy=True) for s in sdv4]
    # element-internal alpha solve from the converged SDVs (mirrors the kernel loop)
    alpha = np.zeros(_N_ENH)
    base_alpha, step, search, searching = np.zeros(_N_ENH), np.zeros(_N_ENH), np.zeros(7), False
    for _it in range(60):
        Kua = np.zeros((8, _N_ENH))
        Kaa = np.zeros((_N_ENH, _N_ENH))
        fu = np.zeros(8)
        fa = np.zeros(_N_ENH)
        ok = True
        for q in range(4):
            eps = Bq[q] @ u_elem + Mq[q] @ alpha
            try:
                sig, C, _, err = material_dispatch_2d(
                    int(mat_type), np.ascontiguousarray(props),
                    np.ascontiguousarray(base[q].copy()),
                    np.ascontiguousarray(eps), 0.0)
            except Exception:
                ok = False
                break
            if int(err) != 0:
                ok = False
                break
            CB = C @ Bq[q]
            CM = C @ Mq[q]
            for i in range(8):
                fu[i] += (Bq[q, 0, i] * sig[0] + Bq[q, 1, i] * sig[1] + Bq[q, 2, i] * sig[2]) * dVq[q]
                for j in range(_N_ENH):
                    Kua[i, j] += (Bq[q, 0, i] * CM[0, j] + Bq[q, 1, i] * CM[1, j] + Bq[q, 2, i] * CM[2, j]) * dVq[q]
            for i in range(_N_ENH):
                fa[i] += (Mq[q, 0, i] * sig[0] + Mq[q, 1, i] * sig[1] + Mq[q, 2, i] * sig[2]) * dVq[q]
                for j in range(_N_ENH):
                    Kaa[i, j] += (Mq[q, 0, i] * CM[0, j] + Mq[q, 1, i] * CM[1, j] + Mq[q, 2, i] * CM[2, j]) * dVq[q]
        if not ok:
            return None
        if float(np.sqrt(fa @ fa)) <= 1e-12 * max(float(np.sqrt(fu @ fu)), 1e-3):
            break
        if searching and not line_search.accept(search, float(fa @ step)):
            alpha = base_alpha + search[1] * step
            continue
        try:
            step = -np.linalg.solve(Kaa, fa)
            if float(fa @ step) >= 0.0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            try:
                step = -np.linalg.solve(Kaa + (1e-8 * np.trace(Kaa) / _N_ENH) * np.eye(_N_ENH), fa)
            except np.linalg.LinAlgError:
                return None
        base_alpha = alpha
        line_search.start(search, float(fa @ step))
        searching = True
        alpha = base_alpha + step
    else:
        if float(np.sqrt(fa @ fa)) > 1e-6 * max(float(np.sqrt(fu @ fu)), 1e-3):
            return None                     # not in equilibrium: no stress rather than a wrong one
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    for q in range(4):
        eps = Bq[q] @ u_elem + Mq[q] @ alpha
        S4 = _small_strain_cauchy(eps, mat_type, props, base[q])
        if S4 is None:
            return None
        stresses.append(S4)
        weights.append(dVq[q] * (1.0 + eps[0] + eps[1]) if nlgeom else dVq[q])
    avg = _wavg(stresses, weights)
    if avg is None:
        return None
    out = _rotate_stress_to_global(avg, R) if R is not None else avg
    if et in _CPS_TYPES:
        out[2] = 0.0
    return out


# ---------------------------------------------------------------------------
# CPE4R (k=2/13): Total-Lagrangian centroid F0, Green strain, push with F0
# ---------------------------------------------------------------------------

def _recover_cpe4r(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                   elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    mp = _mat_props_sdv(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None
    mat_type, props, sdv1 = mp
    coords, u_elem = _elem_coords_u(el, mesh, nid_to_idx, u_nodes)
    R = None
    if kernel == 13:
        R, u_elem = _edge_frame_quad_numpy(coords, u_elem)
    dN = _q4_derivs(0.0, 0.0)
    J0 = dN @ coords
    detJ0 = float(J0[0, 0] * J0[1, 1] - J0[0, 1] * J0[1, 0])
    if not np.isfinite(detJ0) or detJ0 <= 0.0:
        return None
    dNdx = np.linalg.inv(J0) @ dN
    bx, by = dNdx[0], dNdx[1]
    ux = u_elem[0::2]
    uy = u_elem[1::2]
    if kernel == 29:
        # A15: small-strain kernel -- uniform strain, Cauchy = C @ eps, no push
        eps01 = float(ux @ by) + float(uy @ bx)
        E6 = np.array([float(ux @ bx), float(uy @ by), 0.0, eps01, 0.0, 0.0])
        F3 = np.eye(3)
        try:
            S_voigt, _, _, err = material_dispatch_3d(
                int(mat_type), np.ascontiguousarray(props),
                np.ascontiguousarray(np.array(sdv1[0], copy=True)),
                np.ascontiguousarray(E6), np.ascontiguousarray(F3), 1.0, 0.0)
        except Exception:
            return None
        if int(err) != 0:
            return None
        out = np.array([S_voigt[0], S_voigt[1], S_voigt[2], S_voigt[3]])
        if et in _CPS_TYPES:
            out[2] = 0.0
        return out
    F00 = 1.0 + float(ux @ bx)
    F01 = float(ux @ by)
    F10 = float(uy @ bx)
    F11 = 1.0 + float(uy @ by)
    F2 = np.array([[F00, F01], [F10, F11]])
    # Green-Lagrange strain (kernel lines 195-201)
    E00 = 0.5 * (F00 * F00 + F10 * F10 - 1.0)
    E11 = 0.5 * (F01 * F01 + F11 * F11 - 1.0)
    E01 = F00 * F01 + F10 * F11
    E6 = np.array([E00, E11, 0.0, E01, 0.0, 0.0])
    F3 = np.eye(3)
    F3[:2, :2] = F2
    detF = float(np.linalg.det(F3))
    try:
        S_voigt, _, _, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props),
            np.ascontiguousarray(np.array(sdv1[0], copy=True)),
            np.ascontiguousarray(E6), np.ascontiguousarray(F3), float(detF), 0.0)
    except Exception:
        return None
    if int(err) != 0:
        return None
    out = _push_cauchy(np.array([S_voigt[0], S_voigt[1], S_voigt[2], S_voigt[3]]), F2)
    if R is not None:
        out = _rotate_stress_to_global(out, R)
    if et in _CPS_TYPES:
        out[2] = 0.0
    return out


# ---------------------------------------------------------------------------
# CPE4H (k=3/12): per-GP B-bar + pressure split
# ---------------------------------------------------------------------------

def _recover_cpe4h(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                   elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    mp = _mat_props_sdv(elem_mat_types, elem_props, elem_sdvs, e_idx, 4)
    if mp is None:
        return None
    mat_type, props, sdv4 = mp
    coords, u_elem = _elem_coords_u(el, mesh, nid_to_idx, u_nodes)
    R = None
    if kernel == 12 and nlgeom:
        R, u_elem = _edge_frame_quad_numpy(coords, u_elem)
    data = _cpe4h_data(coords)
    if data is None:
        return None
    B, dV, bvol_avg, tot_vol = data
    hyper = bool(is_hyperelastic_material(int(mat_type)))
    I3 = np.eye(3, dtype=np.float64)
    K_bulk = 0.0
    if hyper:
        try:
            z = np.zeros(max(int(np.asarray(sdv4[0]).size), 8), dtype=np.float64)
            _, C0, _, _ = material_dispatch_3d(
                int(mat_type), np.ascontiguousarray(props), np.ascontiguousarray(z),
                np.ascontiguousarray(np.zeros(6)), np.ascontiguousarray(I3), 1.0, 0.0)
            K_bulk = float((C0[0, 0] + C0[1, 1] + C0[2, 2]
                            + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0)
        except Exception:
            return None
        if not np.isfinite(K_bulk) or K_bulk <= 0.0:
            return None
    eps_vol_avg = float(bvol_avg @ u_elem)
    p_mean = K_bulk * eps_vol_avg if hyper else 0.0
    stresses: List[np.ndarray] = []
    weights: List[float] = []
    for q in range(4):
        Bs = np.zeros((4, 8))
        for m in range(8):
            d = (bvol_avg[m] - B[q, 0, m] - B[q, 1, m]) / 3.0
            Bs[0, m] = B[q, 0, m] + d
            Bs[1, m] = B[q, 1, m] + d
            Bs[2, m] = d
            Bs[3, m] = B[q, 2, m]
        eps = Bs @ u_elem  # [exx, eyy, ezz, exy]
        if hyper:
            E6, F_loc, detF = _hencky_to_green_numpy(
                np.array([eps[0], eps[1], eps[2], eps[3]]))
            try:
                S_voigt, _, _, err = material_dispatch_3d(
                    int(mat_type), np.ascontiguousarray(props),
                    np.ascontiguousarray(np.array(sdv4[q], copy=True)),
                    np.ascontiguousarray(E6), np.ascontiguousarray(F_loc), float(detF), 0.0)
            except Exception:
                return None
            if int(err) != 0:
                return None
            trS = (float(S_voigt[0]) + float(S_voigt[1]) + float(S_voigt[2])) / 3.0
            Sloc = np.array([[S_voigt[0] - trS, S_voigt[3], S_voigt[4]],
                             [S_voigt[3], S_voigt[1] - trS, S_voigt[5]],
                             [S_voigt[4], S_voigt[5], S_voigt[2] - trS]])
            try:
                sigloc = (F_loc @ Sloc @ F_loc.T) / max(float(detF), 1e-12)
            except Exception:
                return None
            S4 = np.array([sigloc[0, 0] + p_mean, sigloc[1, 1] + p_mean,
                           sigloc[2, 2] + p_mean, sigloc[0, 1]])
        else:
            E6 = np.array([eps[0], eps[1], eps[2], eps[3], 0.0, 0.0])
            try:
                S_voigt, _, _, err = material_dispatch_3d(
                    int(mat_type), np.ascontiguousarray(props),
                    np.ascontiguousarray(np.array(sdv4[q], copy=True)),
                    np.ascontiguousarray(E6), np.ascontiguousarray(I3), 1.0, 0.0)
            except Exception:
                return None
            if int(err) != 0:
                return None
            S4 = np.array([float(S_voigt[0]), float(S_voigt[1]),
                           float(S_voigt[2]), float(S_voigt[3])])
        stresses.append(S4)
        weights.append(dV[q] * (1.0 + eps[0] + eps[1] + eps[2]) if nlgeom else dV[q])
    avg = _wavg(stresses, weights)
    if avg is None:
        return None
    out = _rotate_stress_to_global(avg, R) if R is not None else avg
    if et in _CPS_TYPES:
        out[2] = 0.0
    return out


def _cpe4h_data(coords: np.ndarray):
    """Mirror of compute_cpe4h lines 117-142: B(4,3,8), dV, bvol_avg, tot_vol."""
    B = np.zeros((4, 3, 8))
    dV = np.zeros(4)
    bvol_avg = np.zeros(8)
    tot_vol = 0.0
    for q in range(4):
        dN = _q4_derivs(_Q4_GPS[q, 0], _Q4_GPS[q, 1])
        J = dN @ coords
        detJ = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None
        invJ = np.linalg.inv(J)
        dNdx = invJ @ dN
        for a in range(4):
            dx = dNdx[0, a]
            dy = dNdx[1, a]
            B[q, 0, 2 * a] = dx
            B[q, 1, 2 * a + 1] = dy
            B[q, 2, 2 * a] = dy
            B[q, 2, 2 * a + 1] = dx
            bvol_avg[2 * a] += dx * detJ * _Q4_WTS[q]
            bvol_avg[2 * a + 1] += dy * detJ * _Q4_WTS[q]
        dV[q] = detJ * _Q4_WTS[q]
        tot_vol += dV[q]
    if tot_vol <= 0.0:
        return None
    bvol_avg /= tot_vol
    return B, dV, bvol_avg, tot_vol


def _hencky_to_green_numpy(eps4: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Numpy mirror of ``_hencky_to_green_gl_numba`` for a [exx,eyy,ezz,exy] state."""
    e = np.zeros((3, 3), dtype=np.float64)
    e[0, 0], e[1, 1], e[2, 2] = float(eps4[0]), float(eps4[1]), float(eps4[2])
    e[0, 1] = e[1, 0] = 0.5 * float(eps4[3])
    vals, vecs = np.linalg.eigh(e)
    F = np.zeros((3, 3), dtype=np.float64)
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
                   2.0 * Egl[0, 1], 2.0 * Egl[1, 2], 2.0 * Egl[2, 0]], dtype=np.float64)
    return E6, F, float(detF)


# ---------------------------------------------------------------------------
# legacy centroid path (TRI3/CPE6/CPE8 families + k=4 F-bar + unknown kernels)
# ---------------------------------------------------------------------------

def _small_strain_cauchy(eps3: np.ndarray, mat_type: int, props: np.ndarray,
                         sdv_prev: np.ndarray) -> Optional[np.ndarray]:
    """Kernel-parity stress for small-strain laws: E=[exx,eyy,0,exy], F=I."""
    E6 = np.array([float(eps3[0]), float(eps3[1]), 0.0, float(eps3[2]), 0.0, 0.0])
    I3 = np.eye(3, dtype=np.float64)
    try:
        S_voigt, _C, _sdv_new, err = material_dispatch_3d(
            int(mat_type), np.ascontiguousarray(props), np.ascontiguousarray(sdv_prev),
            np.ascontiguousarray(E6), np.ascontiguousarray(I3), 1.0, 0.0)
    except Exception:
        return None
    if int(err) != 0:
        return None
    return np.array([float(S_voigt[0]), float(S_voigt[1]), float(S_voigt[2]),
                     float(S_voigt[3])], dtype=np.float64)


def _recover_centroid_fallback(el, et, e_idx, u_nodes, mesh, nid_to_idx,
                               elem_mat_types, elem_props, elem_sdvs, kernel, nlgeom):
    """Centroid small-strain path for non-quad families."""
    mp = _mat_props_sdv(elem_mat_types, elem_props, elem_sdvs, e_idx, 1)
    if mp is None:
        return None
    mat_type, props, sdv1 = mp
    eps3 = _centroid_small_strain_eps(el, u_nodes, mesh, nid_to_idx)
    if eps3 is None:
        return None
    node_ids = list(getattr(el, "node_ids", []))
    nn = len(node_ids)
    R = None
    if nlgeom and kernel in _LS_CR_KERNELS and nn in (3, 6, 8):
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y]
                           for nid in node_ids])
        u_elem = np.zeros(2 * nn)
        for a, nid in enumerate(node_ids):
            u_elem[2 * a:2 * a + 2] = u_nodes[nid_to_idx[nid]]
        R, u_loc = _ls_frame_numpy(coords, u_elem)
        tmp = np.zeros_like(u_nodes)
        tmp[:] = u_nodes
        loc = u_loc.reshape(-1, 2)
        for a, nid in enumerate(node_ids):
            tmp[nid_to_idx[nid]] = loc[a]
        eps3 = _centroid_small_strain_eps(el, tmp, mesh, nid_to_idx)
        if eps3 is None:
            return None
    elif nlgeom and kernel in (5, 11, 12, 13) and nn == 4:
        # Edge-frame CR kernels reaching the fallback (the dedicated
        # _recover_* functions handle these).  Mirror of
        # _extract_corotational_variational_quad2d -- the kernel runs its
        # small-strain law in this frame.
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y]
                           for nid in node_ids])
        u_elem = np.zeros(2 * nn)
        for a, nid in enumerate(node_ids):
            u_elem[2 * a:2 * a + 2] = u_nodes[nid_to_idx[nid]]
        R, u_loc = _edge_frame_quad_numpy(coords, u_elem)
        tmp = np.zeros_like(u_nodes)
        tmp[:] = u_nodes
        loc = u_loc.reshape(-1, 2)
        for a, nid in enumerate(node_ids):
            tmp[nid_to_idx[nid]] = loc[a]
        eps3 = _centroid_small_strain_eps(el, tmp, mesh, nid_to_idx)
        if eps3 is None:
            return None
    elif nlgeom and kernel == 14 and nn == 6:
        # CPE6M co-rotational: base-side frame (mirror of
        # _extract_corotational_frame_tri6_2d) -- the kernel runs its
        # small-strain law in this frame, so the recovery must too.
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y]
                           for nid in node_ids])
        u_elem = np.zeros(2 * nn)
        for a, nid in enumerate(node_ids):
            u_elem[2 * a:2 * a + 2] = u_nodes[nid_to_idx[nid]]
        x_curr = coords + u_elem.reshape(-1, 2)
        v_ref = coords[1] - coords[0]
        v_cur = x_curr[1] - x_curr[0]
        lr = float(np.hypot(v_ref[0], v_ref[1])) or 1e-14
        lc = float(np.hypot(v_cur[0], v_cur[1])) or 1e-14
        er, ec = v_ref / lr, v_cur / lc
        c = float(ec[0] * er[0] + ec[1] * er[1])
        s = float(ec[1] * er[0] - ec[0] * er[1])
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        xc_ref, xc_cur = coords.mean(axis=0), x_curr.mean(axis=0)
        loc = np.zeros_like(u_elem.reshape(-1, 2))
        for a in range(6):
            loc[a] = R @ (x_curr[a] - xc_cur) - (coords[a] - xc_ref)
        tmp = np.zeros_like(u_nodes)
        tmp[:] = u_nodes
        for a, nid in enumerate(node_ids):
            tmp[nid_to_idx[nid]] = loc[a]
        eps3 = _centroid_small_strain_eps(el, tmp, mesh, nid_to_idx)
        if eps3 is None:
            return None
    out = _small_strain_cauchy(eps3, mat_type, props, sdv1[0])
    if out is None:
        return None
    if R is not None:
        out = _rotate_stress_to_global(out, R)
    if et in _CPS_TYPES:
        out[2] = 0.0
    return out


def _centroid_small_strain_eps(el: Any, u_vec: np.ndarray, mesh: Any,
                               nid_to_idx: Dict[int, int]) -> Optional[np.ndarray]:
    """Small-strain [exx, eyy, exy] at the centroid with the kernel's own B."""
    node_ids = list(getattr(el, "node_ids", []))
    nn = len(node_ids)
    coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in node_ids], dtype=np.float64)
    u_elem = np.zeros(2 * nn, dtype=np.float64)
    for a, nid in enumerate(node_ids):
        u_elem[2 * a:2 * a + 2] = u_vec[nid_to_idx[nid]]
    if nn == 4:
        J0 = _Q4_DN_DXI_CENTROID @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        dNdx = np.linalg.inv(J0) @ _Q4_DN_DXI_CENTROID
    elif nn == 3:
        n0, n1, n2 = node_ids[0], node_ids[1], node_ids[2]
        x1, y1 = mesh.nodes[n0].x, mesh.nodes[n0].y
        x2, y2 = mesh.nodes[n1].x, mesh.nodes[n1].y
        x3, y3 = mesh.nodes[n2].x, mesh.nodes[n2].y
        detJ = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None
        b = np.array([(y2 - y3) / detJ, (y3 - y1) / detJ, (y1 - y2) / detJ])
        c = np.array([(x3 - x2) / detJ, (x1 - x3) / detJ, (x2 - x1) / detJ])
        ue = u_elem.reshape(-1, 2)
        exx = float(b @ ue[:, 0])
        eyy = float(c @ ue[:, 1])
        exy = float(c @ ue[:, 0] + b @ ue[:, 1])
        return np.array([exx, eyy, exy], dtype=np.float64)
    elif nn == 6:
        dN = _tri6_derivs(1.0 / 3.0, 1.0 / 3.0)
        J0 = dN @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        dNdx = np.linalg.inv(J0) @ dN
    elif nn == 8:
        dN = _quad8_derivs(0.0, 0.0)
        J0 = dN @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        dNdx = np.linalg.inv(J0) @ dN
    else:
        return None
    ue = u_elem.reshape(-1, 2)
    exx = float(sum(dNdx[0, a] * ue[a, 0] for a in range(nn)))
    eyy = float(sum(dNdx[1, a] * ue[a, 1] for a in range(nn)))
    exy = float(sum(dNdx[1, a] * ue[a, 0] + dNdx[0, a] * ue[a, 1] for a in range(nn)))
    return np.array([exx, eyy, exy], dtype=np.float64)


def _compute_2d_centroid_F(el: Any, u_nodes: np.ndarray, mesh: Any, nid_to_idx: Dict[int, int]) -> Optional[np.ndarray]:
    n_nodes = len(getattr(el, "node_ids", []))
    if n_nodes == 4:
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in el.node_ids], dtype=np.float64)
        dN_dxi = _Q4_DN_DXI_CENTROID
        J0 = dN_dxi @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        invJ0 = np.linalg.inv(J0)
        dN_dX = invJ0 @ dN_dxi  # (2, 4)

        u_elem = np.zeros((4, 2), dtype=np.float64)
        for a, nid in enumerate(el.node_ids):
            i2 = nid_to_idx[nid]
            u_elem[a] = u_nodes[i2]

        F = np.eye(2, dtype=np.float64)
        for a in range(4):
            F += np.outer(u_elem[a], dN_dX[:, a])
        if not np.all(np.isfinite(F)):
            return None
        return F

    if n_nodes == 3:
        n0, n1, n2 = el.node_ids[0], el.node_ids[1], el.node_ids[2]
        x1, y1 = mesh.nodes[n0].x, mesh.nodes[n0].y
        x2, y2 = mesh.nodes[n1].x, mesh.nodes[n1].y
        x3, y3 = mesh.nodes[n2].x, mesh.nodes[n2].y
        detJ = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
        if not np.isfinite(detJ) or detJ <= 0.0:
            return None
        b1, b2, b3 = (y2 - y3) / detJ, (y3 - y1) / detJ, (y1 - y2) / detJ
        c1, c2, c3 = (x3 - x2) / detJ, (x1 - x3) / detJ, (x2 - x1) / detJ
        u1 = u_nodes[nid_to_idx[n0]]
        u2 = u_nodes[nid_to_idx[n1]]
        u3 = u_nodes[nid_to_idx[n2]]
        dudx = b1 * u1[0] + b2 * u2[0] + b3 * u3[0]
        dudy = c1 * u1[0] + c2 * u2[0] + c3 * u3[0]
        dvdx = b1 * u1[1] + b2 * u2[1] + b3 * u3[1]
        dvdy = c1 * u1[1] + c2 * u2[1] + c3 * u3[1]
        F = np.array([[1.0 + dudx, dudy], [dvdx, 1.0 + dvdy]], dtype=np.float64)
        if not np.all(np.isfinite(F)):
            return None
        return F

    if n_nodes == 6:
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in el.node_ids], dtype=np.float64)
        dN = _tri6_derivs(1.0 / 3.0, 1.0 / 3.0)
        J0 = dN @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        dNdx = np.linalg.inv(J0) @ dN
        F = np.eye(2, dtype=np.float64)
        for a, nid in enumerate(el.node_ids):
            u_a = u_nodes[nid_to_idx[nid]]
            F += np.outer(u_a, dNdx[:, a])
        if not np.all(np.isfinite(F)):
            return None
        return F

    if n_nodes == 8:
        coords = np.array([[mesh.nodes[nid].x, mesh.nodes[nid].y] for nid in el.node_ids], dtype=np.float64)
        dN = _quad8_derivs(0.0, 0.0)
        J0 = dN @ coords
        detJ0 = float(np.linalg.det(J0))
        if not np.isfinite(detJ0) or detJ0 <= 0.0:
            return None
        dNdx = np.linalg.inv(J0) @ dN
        F = np.eye(2, dtype=np.float64)
        for a, nid in enumerate(el.node_ids):
            u_a = u_nodes[nid_to_idx[nid]]
            F += np.outer(u_a, dNdx[:, a])
        if not np.all(np.isfinite(F)):
            return None
        return F

    # Unsupported topology (truss/cohesive/...): NaN downstream, never silent 0.
    return None


def _average_2d_to_nodes(
    elem_data: np.ndarray,
    elements: List[Any],
    n_nodes: int,
    nid_to_idx: Dict[int, int]
) -> np.ndarray:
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


def _q4_derivs(xi: float, eta: float) -> np.ndarray:
    dN = np.zeros((2, 4), dtype=np.float64)
    dN[0, 0] = -0.25 * (1.0 - eta)
    dN[0, 1] = 0.25 * (1.0 - eta)
    dN[0, 2] = 0.25 * (1.0 + eta)
    dN[0, 3] = -0.25 * (1.0 + eta)
    dN[1, 0] = -0.25 * (1.0 - xi)
    dN[1, 1] = -0.25 * (1.0 + xi)
    dN[1, 2] = 0.25 * (1.0 + xi)
    dN[1, 3] = 0.25 * (1.0 - xi)
    return dN


def _shape_derivs_cpe4i(xi: float, eta: float) -> np.ndarray:
    dN = np.zeros((2, 4), dtype=np.float64)
    dN[0, 0] = -0.25 * (1.0 - eta)
    dN[0, 1] = 0.25 * (1.0 - eta)
    dN[0, 2] = 0.25 * (1.0 + eta)
    dN[0, 3] = -0.25 * (1.0 + eta)
    dN[1, 0] = -0.25 * (1.0 - xi)
    dN[1, 1] = -0.25 * (1.0 + xi)
    dN[1, 2] = 0.25 * (1.0 + xi)
    dN[1, 3] = 0.25 * (1.0 - xi)
    return dN


def _tri6_derivs(xi: float, eta: float) -> np.ndarray:
    lam1 = 1.0 - xi - eta
    lam2 = xi
    lam3 = eta
    dN = np.zeros((2, 6), dtype=np.float64)
    dN[0, 0] = -(4.0 * lam1 - 1.0)
    dN[0, 1] = 4.0 * lam2 - 1.0
    dN[0, 2] = 0.0
    dN[0, 3] = 4.0 * (lam1 - lam2)
    dN[0, 4] = 4.0 * lam3
    dN[0, 5] = -4.0 * lam3
    dN[1, 0] = -(4.0 * lam1 - 1.0)
    dN[1, 1] = 0.0
    dN[1, 2] = 4.0 * lam3 - 1.0
    dN[1, 3] = -4.0 * lam2
    dN[1, 4] = 4.0 * lam2
    dN[1, 5] = 4.0 * (lam1 - lam3)
    return dN


def _quad8_derivs(xi: float, eta: float) -> np.ndarray:
    dN = np.zeros((2, 8), dtype=np.float64)
    dN[0, 0] = 0.25 * (1.0 - eta) * (2.0 * xi + eta)
    dN[0, 1] = 0.25 * (1.0 - eta) * (2.0 * xi - eta)
    dN[0, 2] = 0.25 * (1.0 + eta) * (2.0 * xi + eta)
    dN[0, 3] = 0.25 * (1.0 + eta) * (2.0 * xi - eta)
    dN[0, 4] = -xi * (1.0 - eta)
    dN[0, 5] = 0.5 * (1.0 - eta * eta)
    dN[0, 6] = -xi * (1.0 + eta)
    dN[0, 7] = -0.5 * (1.0 - eta * eta)
    dN[1, 0] = 0.25 * (1.0 - xi) * (xi + 2.0 * eta)
    dN[1, 1] = 0.25 * (1.0 + xi) * (-xi + 2.0 * eta)
    dN[1, 2] = 0.25 * (1.0 + xi) * (xi + 2.0 * eta)
    dN[1, 3] = 0.25 * (1.0 - xi) * (-xi + 2.0 * eta)
    dN[1, 4] = -0.5 * (1.0 - xi * xi)
    dN[1, 5] = -eta * (1.0 + xi)
    dN[1, 6] = 0.5 * (1.0 - xi * xi)
    dN[1, 7] = -eta * (1.0 - xi)
    return dN
