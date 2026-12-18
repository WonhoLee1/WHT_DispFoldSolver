"""Assembly definition and high-performance global flattening engine."""

from __future__ import annotations
from dataclasses import dataclass, field
import inspect
from typing import Dict, List, Tuple, Sequence, Optional, Any, Union
import numpy as np
from dispsolver.model.names import CaseInsensitiveDict
from dispsolver.model.dof_map import DofMap, InactiveDofError

from dispsolver.model.constraint import Tie
from dispsolver.model.part import Part
from dispsolver.model.instance import Instance
from dispsolver.model.set import NodeSet, ElementSet, Surface, SetScope
from dispsolver._jit_cache import njit_cached


@njit_cached
def _build_topology_indices_numba(elem_conn_0based: np.ndarray, dof_per_node: int):
    """Numba-accelerated 2-pass topology builder for sparsity pattern (rows_topo, cols_topo)."""
    n_elems = elem_conn_0based.shape[0]
    max_nodes = elem_conn_0based.shape[1]
    
    # Pass 1: count total entries
    total_entries = 0
    for e in range(n_elems):
        nv = 0
        for a in range(max_nodes):
            if elem_conn_0based[e, a] != -1:
                nv += 1
        total_entries += (nv * dof_per_node) * (nv * dof_per_node)
        
    rows = np.empty(total_entries, dtype=np.int32)
    cols = np.empty(total_entries, dtype=np.int32)
    
    # Pass 2: fill row/col indices
    idx = 0
    for e in range(n_elems):
        for a in range(max_nodes):
            na = elem_conn_0based[e, a]
            if na == -1:
                continue
            for da in range(dof_per_node):
                r = na * dof_per_node + da
                for b in range(max_nodes):
                    nb = elem_conn_0based[e, b]
                    if nb == -1:
                        continue
                    for db in range(dof_per_node):
                        c = nb * dof_per_node + db
                        rows[idx] = r
                        cols[idx] = c
                        idx += 1
    return rows, cols


@njit_cached
def _build_topology_indices_mapped_numba(elem_conn_0based: np.ndarray, transl_dofs: np.ndarray):
    """Numba-accelerated sparsity builder for variable-DOF translational mapping."""
    n_elems = elem_conn_0based.shape[0]
    max_nodes = elem_conn_0based.shape[1]
    dim = transl_dofs.shape[1]

    total_entries = 0
    for e in range(n_elems):
        cnt = 0
        for a in range(max_nodes):
            na = elem_conn_0based[e, a]
            if na != -1:
                for da in range(dim):
                    if transl_dofs[na, da] >= 0:
                        cnt += 1
        total_entries += cnt * cnt

    rows = np.empty(total_entries, dtype=np.int32)
    cols = np.empty(total_entries, dtype=np.int32)

    idx = 0
    for e in range(n_elems):
        for a in range(max_nodes):
            na = elem_conn_0based[e, a]
            if na == -1:
                continue
            for da in range(dim):
                r = transl_dofs[na, da]
                if r < 0:
                    continue
                for b in range(max_nodes):
                    nb = elem_conn_0based[e, b]
                    if nb == -1:
                        continue
                    for db in range(dim):
                        c = transl_dofs[nb, db]
                        if c < 0:
                            continue
                        rows[idx] = r
                        cols[idx] = c
                        idx += 1
    return rows, cols


@dataclass
class FlattenedSolverSystem:
    """Production-ready Flat Solver Bundle directly consumable by DynamicSolver / DynamicSolver3D."""
    # 1. Global Coordinates & Connectivity
    coords: np.ndarray                      # (N_global, dim) float64
    elem_conn_0based: np.ndarray            # (Ne_global, nodes_per_elem) int64
    elem_types: List[str]                   # (Ne_global,) element type string per element
    dim: int                                # 2 or 3
    
    # 2. Material & Property IDs
    elem_pids: np.ndarray                   # (Ne_global,) int32
    materials_by_pid: Dict[int, Any]        # pid -> Material object or Numba props dict
    material_names_by_pid: Dict[int, str]   # pid -> Deck Material name
    
    # 3. ID Mappings (Bidirectional Traceability)
    node_local_to_global: Dict[Tuple[str, int], int]  # (instance_name, local_nid) -> global_nid
    elem_local_to_global: Dict[Tuple[str, int], int]  # (instance_name, local_eid) -> global_eid
    nid_to_idx: Dict[int, int]                        # global_nid -> 0-based contiguous index
    
    # 4. Global Qualified Sets & Surfaces ("INSTANCE_NAME.SET_NAME")
    global_nsets: Dict[str, np.ndarray]     # qualified name -> 0-based global node indices
    global_elsets: Dict[str, np.ndarray]    # qualified name -> 0-based global element indices
    
    # 5. Precomputed Sparse Matrix Topology (Instant CSR/CSC, zero-overhead in Numba)
    rows_topo: np.ndarray                   # Flat int32 row indices
    cols_topo: np.ndarray                   # Flat int32 col indices
    num_dofs: int                           # Total system DOFs (N_nodes * dim)
    
    # 6. Constraints mapped to Global DOFs
    constraints: List[Any] = field(default_factory=list)

    # 7. Predefined Fields (Initial Conditions)
    predefined_fields: List[Any] = field(default_factory=list)

    # 8. Nodal Coordinate Transformation System (*TRANSFORM in Abaqus)
    node_transforms: Optional[np.ndarray] = None
    has_transforms: bool = False

    # 9. SectionControls per PID and per Element (*SECTION CONTROLS in Abaqus)
    controls_by_pid: Dict[int, Any] = field(default_factory=dict)
    elem_controls: Optional[np.ndarray] = None

    # bare part-level set names defined by several instances: kind -> {bare: [qualified...]}
    ambiguous_names: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)

    # 10. Variable DOF CSR map (node-major Abaqus labels 1-6, 11)
    dof_map: Optional[DofMap] = None

    # 11. Section out-of-plane thickness per PID (*SOLID SECTION data line for 2D)
    thickness_by_pid: Dict[int, float] = field(default_factory=dict)

    def to_mesh3d(self):
        """Construct a Mesh3D instance for DynamicSolver3D."""
        from dispsolver.mesh3d import Mesh3D
        mesh = Mesh3D()
        for gid, idx in self.nid_to_idx.items():
            c = self.coords[idx]
            z = c[2] if self.dim >= 3 else 0.0
            mesh.add_node(gid, c[0], c[1], z)
            
        inv_nid = {idx: g for g, idx in self.nid_to_idx.items()}
        for e_idx in range(len(self.elem_conn_0based)):
            gid = e_idx + 1
            conn_0 = self.elem_conn_0based[e_idx]
            valid_conn = conn_0[conn_0 != -1]
            ordered_conn = [inv_nid[idx] for idx in valid_conn]
            mesh.add_element(gid, ordered_conn, self.elem_types[e_idx], pid=int(self.elem_pids[e_idx]))
            
        if self.elem_controls is not None:
            mesh.elem_controls = self.elem_controls
        return mesh

    def to_mesh2d(self):
        """Construct a modern Mesh2D instance for DynamicSolver2D."""
        from dispsolver.mesh2d import Mesh2D
        mesh = Mesh2D()
        inv_nid = {idx: g for g, idx in self.nid_to_idx.items()}
        for gid, idx in self.nid_to_idx.items():
            c = self.coords[idx]
            mesh.add_node(gid, c[0], c[1])
            
        for e_idx in range(len(self.elem_conn_0based)):
            gid = e_idx + 1
            conn_0 = self.elem_conn_0based[e_idx]
            valid_conn = conn_0[conn_0 != -1]
            ordered_conn = [inv_nid[idx] for idx in valid_conn]
            mesh.add_element(gid, ordered_conn, self.elem_types[e_idx], pid=int(self.elem_pids[e_idx]))
            
        if self.elem_controls is not None:
            mesh.elem_controls = self.elem_controls
        if self.thickness_by_pid:
            mesh.thickness_by_pid = dict(self.thickness_by_pid)
        return mesh

    def to_legacy_mesh2d(self):
        """Construct a legacy 2D Mesh instance for DynamicSolver."""
        from dispsolver.mesh import Mesh, Node, Element
        mesh = Mesh()
        inv_nid = {idx: g for g, idx in self.nid_to_idx.items()}
        for gid, idx in self.nid_to_idx.items():
            c = self.coords[idx]
            mesh.nodes[gid] = Node(gid, c[0], c[1])
            mesh.coords[idx] = c[:2]
            mesh.nid_to_idx[gid] = idx
            
        for e_idx in range(len(self.elem_conn_0based)):
            gid = e_idx + 1
            conn_0 = self.elem_conn_0based[e_idx]
            valid_conn = conn_0[conn_0 != -1]
            ordered_conn = [inv_nid[idx] for idx in valid_conn]
            mesh.elements[gid] = Element(gid, ordered_conn, self.elem_types[e_idx], pid=int(self.elem_pids[e_idx]))
            
        if self.elem_controls is not None:
            mesh.elem_controls = self.elem_controls
        if self.thickness_by_pid:
            mesh.thickness_by_pid = dict(self.thickness_by_pid)
        return mesh


# Element families that carry no *SOLID/*SHELL SECTION material.
_SECTIONLESS_ELEMENT_PREFIXES = ("R2D", "R3D", "RAX", "MASS", "ROTARYI", "SPRING", "DASHPOT",
                                 "CONN", "DCOUP", "GAP", "ITS", "IRS", "ISL", "JOINT", "RB")


class Assembly:
    """Root Assembly managing Part Instances, interactions, and global flattening."""

    def __init__(self, name: str = "Assembly", dim: int = 3):
        self.name = str(name)
        self.dim = int(dim)
        self.instances: Dict[str, Instance] = CaseInsensitiveDict()
        self.node_sets: Dict[str, NodeSet] = CaseInsensitiveDict()
        self.element_sets: Dict[str, ElementSet] = CaseInsensitiveDict()
        self.surfaces: Dict[str, Surface] = CaseInsensitiveDict()
        self.ties: List[Dict[str, Any]] = []
        self.rigid_bodies: List[Dict[str, Any]] = []

    def create_instance(self, name: str, part: Part, dependent: bool = True) -> Instance:
        """Instantiate a Part in this Assembly."""
        inst = Instance(name=str(name), part=part, dependent=dependent)
        self.instances[str(name)] = inst
        return inst

    def Instance(self, name: str, part: Part, dependent: bool = True) -> Instance:
        """Abaqus-style Instance factory alias."""
        return self.create_instance(name=name, part=part, dependent=dependent)

    def Set(
        self,
        name: str,
        nodes: Optional[Sequence[int]] = None,
        elements: Optional[Sequence[int]] = None
    ) -> Any:
        """Abaqus-compatible Set factory on Assembly."""
        if nodes is not None:
            nset = NodeSet(name=str(name), node_ids=[int(n) for n in nodes], scope=SetScope.ASSEMBLY)
            self.node_sets[str(name)] = nset
            return nset
        elif elements is not None:
            elset = ElementSet(name=str(name), element_ids=[int(e) for e in elements], scope=SetScope.ASSEMBLY)
            self.element_sets[str(name)] = elset
            return elset
        return None

    def add_tie(self, name: str, master: str, slave: str, position_tolerance: float = 0.0) -> None:
        """Define a surface tie constraint between two surfaces."""
        self.ties.append({
            "name": str(name),
            "master": str(master),
            "slave": str(slave),
            "position_tolerance": float(position_tolerance)
        })

    def add_rigid_body(self, name: str, ref_node: Union[int, Tuple[str, int]], region: str) -> None:
        """Bind a region to move rigidly with a reference node."""
        self.rigid_bodies.append({
            "name": str(name),
            "ref_node": ref_node,
            "region": str(region)
        })

    def build_solver_system(self, model: Any, resolve_materials: bool = True, *,
                            solver_dim: Optional[int] = None) -> FlattenedSolverSystem:
        """Flatten instances into global contiguous solver arrays and CSR sparsity topology.

        Guarantees:
        1. Zero-collision global node/element ID reassignment.
        2. Exact Section/Material -> PID resolution with sharing optimization.
        3. 3D affine transformation applied to all node coordinates.
        4. Instant CSR Sparsity Topology pre-calculation (Numba-compatible).

        resolve_materials=False skips the Numba material catalog (materials_by_pid
        then holds the Material objects themselves). Only for a caller that builds
        its own material instances -- io.legacy_adapter, whose legacy JAX materials
        are a different set from the catalog's (e.g. ViscoelasticMaterial consumes
        a *TRS WLF shift the Numba kernels do not).

        solver_dim numbers the DOFs for a 2D or 3D solver; Model.dim defaults to 3
        whatever the elements are. Materials and transforms keep Model.dim.
        """
        dim = self.dim
        dof_dim = dim if solver_dim is None else int(solver_dim)
        dof_per_node = dof_dim

        global_nid_counter = 1
        global_eid_counter = 1

        node_local_to_global: Dict[Tuple[str, int], int] = {}
        elem_local_to_global: Dict[Tuple[str, int], int] = {}

        all_coords_list: List[np.ndarray] = []
        all_elem_conn: List[List[int]] = []
        all_elem_types: List[str] = []
        all_elem_pids: List[int] = []

        # Decks get Abaqus' rules (every element needs a section, every section
        # a defined material); programmatic models keep the default material.
        from_deck = bool(getattr(model, "from_deck", False))
        missing_section: Dict[str, List[int]] = {}
        # Section -> PID cache to ensure elements sharing section/material share PID
        section_to_pid: Dict[str, int] = {}
        materials_by_pid: Dict[int, Any] = {}
        material_names_by_pid: Dict[int, str] = {}
        controls_by_pid: Dict[int, Any] = {}
        thickness_by_pid: Dict[int, float] = {}
        current_pid = 0

        # 1. Flatten Instances
        for inst_name, inst in self.instances.items():
            part = inst.part
            local_nids = sorted(part.nodes.keys())
            
            # (A) Transform coordinates to world space.
            # Abaqus *INSTANCE order is translation BEFORE rotation:
            # x' = R(axis, angle) @ (x + t) about the axis point.
            # Same composition as Instance.get_world_coordinates.
            raw_coords = np.array([part.nodes[nid] for nid in local_nids], dtype=np.float64)
            shifted = raw_coords + np.asarray(inst.transform.translation[:dim], dtype=np.float64)
            rot_only = inst.transform.copy()
            rot_only.translation = np.zeros_like(rot_only.translation)
            if (rot_only.rotation_axis is not None
                    and abs(rot_only.rotation_angle_rad) > 1e-15
                    and float(np.linalg.norm(rot_only.rotation_axis)) < 1e-12):
                rot_only.rotation_axis = None
            world_coords = rot_only.apply(shifted)
            all_coords_list.append(world_coords)

            # (B) Map Node IDs
            inst_nid_map: Dict[int, int] = {}
            for idx, local_nid in enumerate(local_nids):
                gid = global_nid_counter
                global_nid_counter += 1
                node_local_to_global[(inst_name, local_nid)] = gid
                inst_nid_map[local_nid] = gid

            # (C) Build Element -> Section lookup for this Part
            elem_to_section: Dict[int, str] = {}
            for sa in part.section_assignments:
                elset = part.element_sets.get(sa.region)
                if elset is None:
                    from dispsolver.model.regions import describe
                    raise ValueError(describe(
                        sa, f"section assignment of {sa.section_name!r} in part "
                            f"{getattr(part, 'name', '?')!r}: element set {sa.region!r} is not defined"))
                for eid in elset.element_ids:
                    elem_to_section[eid] = sa.section_name

            # Element mapping dictionary for Abaqus element compatibility
            ABAQUS_ELEM_MAP = {
                "CPE4": "CPE4", "CPS4": "CPS4", "CPE4I": "CPE4I", "CPS4I": "CPS4I", "CPE4R": "CPE4R", "CPE4H": "CPE4H",
                "CAX4": "CAX4", "CAX4R": "CAX4R", "CAX4I": "CAX4I", "CAX4IH": "CAX4IH", "CAX4H": "CAX4H",
                "CPE8": "CPE8", "CPS8": "CPS8", "CPS8R": "CPS8R", "CPE8R": "CPE8R",
                "CPE3": "CPE3", "CPS3": "CPS3", "CPE6": "CPE6", "CPE6H": "CPE6H", "CPS6": "CPS6",
                "S4": "S4", "S4R": "S4R", "M3D4": "M3D4", "M3D4R": "M3D4R",
                "C3D8": "C3D8", "C3D8I": "C3D8I", "C3D8H": "C3D8H", "C3D8R": "C3D8R",
                "C3D4": "C3D4", "C3D10": "C3D10", "C3D10M": "C3D10M", "C3D6": "C3D6",
            }

            # (D) Map Elements and Assign PIDs
            for local_eid, (etype, conn_local) in part.elements.items():
                gid = global_eid_counter
                global_eid_counter += 1
                elem_local_to_global[(inst_name, local_eid)] = gid

                conn_global = [inst_nid_map[nid] for nid in conn_local if nid in inst_nid_map]
                etype_upper = etype.upper()
                mapped_etype = ABAQUS_ELEM_MAP.get(etype_upper, etype_upper)

                # Trim quadratic elements down only if explicitly mapped to 4-node or 3-node
                if mapped_etype == "CPE4" and len(conn_global) >= 8:
                    conn_global = conn_global[:4]
                elif mapped_etype == "CPE3" and len(conn_global) >= 6:
                    conn_global = conn_global[:3]

                all_elem_conn.append(conn_global)
                all_elem_types.append(mapped_etype)

                sec_name = elem_to_section.get(local_eid, "__DEFAULT__")
                if (sec_name == "__DEFAULT__" and from_deck
                        and not etype_upper.startswith(_SECTIONLESS_ELEMENT_PREFIXES)):
                    missing_section.setdefault(inst_name, []).append(local_eid)
                if sec_name not in section_to_pid:
                    section_to_pid[sec_name] = current_pid
                    current_pid += 1
                    assigned_pid = section_to_pid[sec_name]
                    
                    sec_obj = model.sections.get(sec_name)
                    mat_name = sec_obj.material_name if sec_obj else "DEFAULT"
                    mat_obj = model.materials.get(mat_name)
                    ctrl_spec = getattr(sec_obj, "controls", None) if sec_obj is not None else None
                    if isinstance(ctrl_spec, str) and hasattr(model, "section_controls") and ctrl_spec in model.section_controls:
                        controls_by_pid[assigned_pid] = model.section_controls[ctrl_spec]
                    elif hasattr(ctrl_spec, "to_control_array"):
                        controls_by_pid[assigned_pid] = ctrl_spec
                    ori_name = getattr(sec_obj, "orientation_name", None) if sec_obj is not None else None
                    if ori_name and ori_name not in model.orientations:
                        # Checked here (where the section is consumed), not in
                        # HomogeneousSolidSection: the orientation may legally be
                        # defined after the section and is back-filled then.
                        loc = getattr(sec_obj, "source_location", None)
                        raise ValueError(f"section {sec_name!r}" + (f" [{loc}]" if loc else "")
                                         + f" refers to orientation {ori_name!r}, which the model does not define")
                    if mat_obj is None and sec_obj is not None:
                        loc = getattr(sec_obj, "source_location", None)
                        raise ValueError(f"section {sec_name!r}" + (f" [{loc}]" if loc else "")
                                         + f" refers to material {mat_name!r}, which the deck does not define")
                    
                    if mat_obj is not None and ori_name and not etype_upper.startswith("C3D20"):
                        # a section orientation rotates an orthotropic stiffness (C3D20 keeps its own path)
                        from dispsolver.material.orientation import oriented_material
                        mat_obj = oriented_material(mat_obj, model.orientations[ori_name], dim,
                                                    f"section {sec_name!r}")
                    elif (mat_obj is not None and ori_name and etype_upper.startswith("C3D20")
                          and "engineering_constants" in (getattr(mat_obj, "extra_params", None) or {})):
                        raise NotImplementedError(
                            f"section {sec_name!r}: C3D20 reads orthotropic ENGINEERING CONSTANTS through its own path "
                            f"and takes no section orientation (*ORIENTATION {ori_name}); solving it unrotated would be "
                            f"a different model than the deck describes")
                    elif (mat_obj is not None and dim == 3 and not etype_upper.startswith("C3D20")
                          and "engineering_constants" in (getattr(mat_obj, "extra_params", None) or {})):
                        # no orientation: the material axes are the global axes
                        from dispsolver.material.orientation import oriented_material
                        mat_obj = oriented_material(mat_obj, type("GlobalAxes", (), {"frame": np.eye(3)})(), dim,
                                                    f"section {sec_name!r}")
                    if mat_obj is not None and not resolve_materials:
                        materials_by_pid[assigned_pid] = mat_obj
                    elif mat_obj is not None:
                        # A material the catalog cannot map (or has not implemented in
                        # this dimension) raises here, naming the deck location (A5).
                        from dispsolver.material.resolve import resolve_material, MaterialProps
                        resolve_material(mat_obj, dim, f"material {mat_name!r}")
                        # The flattened props dict stays what contact-stiffness code reads,
                        # but it remembers its Material: the solvers resolve id + props
                        # from that object (catalog only), see material.resolve.MaterialProps.
                        if hasattr(mat_obj, "to_numba_props"):
                            materials_by_pid[assigned_pid] = MaterialProps(mat_obj.to_numba_props(), mat_obj)
                        else:
                            materials_by_pid[assigned_pid] = mat_obj
                    else:
                        materials_by_pid[assigned_pid] = {"E": 4000.0, "nu": 0.3}
                    material_names_by_pid[assigned_pid] = mat_name
                    thickness_by_pid[assigned_pid] = (
                        float(getattr(sec_obj, "thickness", getattr(sec_obj, "out_of_plane_thickness", 1.0)))
                        if sec_obj is not None
                        else 1.0
                    )

                all_elem_pids.append(section_to_pid[sec_name])

        if missing_section:
            # Abaqus rejects elements without a section property; this used to
            # give them a made-up default material (E=4000, nu=0.3) silently.
            desc = "; ".join(f"{inst}: {len(ids)} element(s), e.g. {sorted(ids)[:5]}"
                             for inst, ids in missing_section.items())
            raise ValueError(f"elements without a section assignment ({desc})")

        # 2. Finalize Global Arrays
        global_coords = np.vstack(all_coords_list) if all_coords_list else np.zeros((0, dim), dtype=np.float64)
        n_nodes = len(global_coords)
        num_dofs = n_nodes * dof_per_node

        nid_to_idx = {gid: idx for idx, gid in enumerate(range(1, n_nodes + 1))}

        max_nodes_per_elem = max(len(conn) for conn in all_elem_conn) if all_elem_conn else 0
        elem_conn_0based = np.full((len(all_elem_conn), max_nodes_per_elem), -1, dtype=np.int64)
        for e_idx, conn in enumerate(all_elem_conn):
            n_c = len(conn)
            elem_conn_0based[e_idx, :n_c] = [nid_to_idx[nid] for nid in conn]

        # 3. Resolve Qualified Sets (e.g. "INST_NAME.SET_NAME")
        global_nsets: Dict[str, np.ndarray] = CaseInsensitiveDict()
        for inst_name, inst in self.instances.items():
            for sname, nset in inst.part.node_sets.items():
                qual_name = f"{inst_name}.{sname}"
                gids = [node_local_to_global[(inst_name, nid)] for nid in nset.node_ids if (inst_name, nid) in node_local_to_global]
                global_nsets[qual_name] = np.array(sorted([nid_to_idx[g] for g in gids]), dtype=np.int64)

        # Assembly-level node sets: labels are instance-local. Deck sets carry
        # (instance, label) members; a set without an instance is only
        # meaningful in a single-instance model (Abaqus requires INSTANCE=).
        def _asm_members(aset, kind):
            mem = getattr(aset, "members", None)
            ids = aset.node_ids if kind == "node" else aset.element_ids
            if mem is None:
                mem = [(None, int(i)) for i in ids]
            out = []
            for inst, lab in mem:
                if inst is None:
                    if len(self.instances) != 1:
                        raise ValueError(f"assembly {kind} set {aset.name!r}: label {lab} without INSTANCE= "
                                         f"in a model with {len(self.instances)} instances")
                    inst = next(iter(self.instances))
                out.append((inst, lab))
            return out

        for sname, nset in self.node_sets.items():
            idx = []
            for inst, lab in _asm_members(nset, "node"):
                g = node_local_to_global.get((inst, lab))
                if g is None:
                    raise ValueError(f"assembly node set {sname!r}: node {inst}.{lab} does not exist")
                idx.append(nid_to_idx[g])
            global_nsets[sname] = np.array(sorted(set(idx)), dtype=np.int64)

        global_elsets: Dict[str, np.ndarray] = CaseInsensitiveDict()
        for inst_name, inst in self.instances.items():
            for sname, elset in inst.part.element_sets.items():
                qual_name = f"{inst_name}.{sname}"
                gids = [elem_local_to_global[(inst_name, eid)] for eid in elset.element_ids if (inst_name, eid) in elem_local_to_global]
                global_elsets[qual_name] = np.array(sorted([g - 1 for g in gids]), dtype=np.int64)

        # Assembly-level element sets (instance-local labels, as above)
        for sname, elset in self.element_sets.items():
            idx = []
            for inst, lab in _asm_members(elset, "element"):
                g = elem_local_to_global.get((inst, lab))
                if g is None:
                    raise ValueError(f"assembly element set {sname!r}: element {inst}.{lab} does not exist")
                idx.append(g - 1)
            global_elsets[sname] = np.array(sorted(set(idx)), dtype=np.int64)

        # Also resolve GeneralSets with associative resolution
        for inst_name, inst in self.instances.items():
            for sname, gset in inst.part.sets.items():
                qual_name = f"{inst_name}.{sname}"
                # Nodes (associative resolution from elements if needed)
                resolved_nodes = gset.get_nodes(include_elements=True)
                if len(resolved_nodes) > 0 and qual_name not in global_nsets:
                    gids = [node_local_to_global[(inst_name, nid)] for nid in resolved_nodes if (inst_name, nid) in node_local_to_global]
                    global_nsets[qual_name] = np.array(sorted([nid_to_idx[g] for g in gids]), dtype=np.int64)
                # Elements
                resolved_elems = gset.get_elements()
                if len(resolved_elems) > 0 and qual_name not in global_elsets:
                    gids = [elem_local_to_global[(inst_name, eid)] for eid in resolved_elems if (inst_name, eid) in elem_local_to_global]
                    global_elsets[qual_name] = np.array(sorted([g - 1 for g in gids]), dtype=np.int64)

        # Resolve Part Surfaces into global_nsets (e.g. "INST_NAME.SURF_NAME")
        for inst_name, inst in self.instances.items():
            for sname, surf in inst.part.surfaces.items():
                qual_name = f"{inst_name}.{sname}"
                snodes = surf.get_nodes(inst.part) if hasattr(surf, "get_nodes") else []
                if snodes:
                    gids = [node_local_to_global[(inst_name, nid)] for nid in snodes if (inst_name, nid) in node_local_to_global]
                    if gids:
                        global_nsets[qual_name] = np.array(sorted([nid_to_idx[g] for g in gids if g in nid_to_idx]), dtype=np.int64)

        # Resolve Assembly-level Surfaces into global_nsets
        for sname, surf in self.surfaces.items():
            if hasattr(surf, "inst_nodes") and surf.inst_nodes:
                gids = [node_local_to_global[(iname, nid)] for iname, nid in surf.inst_nodes if (iname, nid) in node_local_to_global]
                if gids:
                    global_nsets[sname] = np.array(sorted([nid_to_idx[g] for g in gids if g in nid_to_idx]), dtype=np.int64)
            elif hasattr(surf, "node_ids") and surf.node_ids:
                gids = [nid for nid in surf.node_ids if nid in nid_to_idx]
                if gids:
                    global_nsets[sname] = np.array(sorted([nid_to_idx[g] for g in gids]), dtype=np.int64)

        # Register a bare part-level set name ("FIX_X0") as an alias of its
        # instance-qualified name ("INST.FIX_X0") only when exactly one
        # instance defines it. Abaqus itself requires the qualified name; the
        # alias is a convenience for single-instance and non-assembly decks.
        # It used to take the FIRST instance on a collision, silently putting
        # a BC meant for one part on another; ambiguous names are now recorded
        # so the region resolver can refuse them with a useful message.
        ambiguous_names: Dict[str, Dict[str, List[str]]] = {"nset": {}, "elset": {}}
        for kind, table in (("nset", global_nsets), ("elset", global_elsets)):
            by_bare: Dict[str, List[str]] = {}
            for k in list(table.keys()):
                if "." in k and k.split(".", 1)[0] in self.instances:
                    by_bare.setdefault(k.split(".", 1)[1].upper(), []).append(k)
            for bare_u, quals in by_bare.items():
                bare = quals[0].split(".", 1)[1]
                if bare in table:
                    continue  # an assembly-level set of that name wins
                if len(quals) == 1:
                    table[bare] = table[quals[0]]
                else:
                    ambiguous_names[kind][bare] = sorted(quals)

        # 3b. Activation Pass -> Variable DOF CSR Table (DofMap)
        from dispsolver.model.regions import RegionError, make_view, resolve_single_node
        bind_view = make_view(nid_to_idx, global_nsets, node_local_to_global, global_elsets,
                              ambiguous_names, self.name)
        active_per_node = [set(range(1, dof_dim + 1)) for _ in range(n_nodes)]
        if hasattr(model, "constraints") and n_nodes > 0:
            for constraint in model.constraints.values():
                ref = getattr(constraint, "ref_point", None)
                if ref is None:
                    continue
                ref_str = str(ref).strip()
                if not ref_str:
                    continue
                try:
                    rp_idx = int(resolve_single_node(bind_view, ref_str, what="activation pass ref_point"))
                except RegionError:
                    continue
                if hasattr(constraint, "uses_rp_rotation"):
                    if constraint.uses_rp_rotation(dof_dim):
                        active_per_node[rp_idx].update((6,) if dof_dim == 2 else (4, 5, 6))
                elif hasattr(constraint, "tie_nodes"):
                    if dof_dim == 2:
                        active_per_node[rp_idx].add(6)
                    elif dof_dim == 3:
                        active_per_node[rp_idx].update((4, 5, 6))

        dof_map = DofMap.from_active_sets(n_nodes, dof_dim, active_per_node)
        num_dofs = dof_map.num_dofs

        # 4. Precompute Global CSR/CSC Sparsity Topology (rows_topo, cols_topo)
        n_elems = len(elem_conn_0based)
        if n_elems > 0 and max_nodes_per_elem > 0:
            if dof_map.is_uniform_translational:
                rows_topo, cols_topo = _build_topology_indices_numba(elem_conn_0based, dof_per_node)
            else:
                rows_topo, cols_topo = _build_topology_indices_mapped_numba(elem_conn_0based, dof_map.transl_dofs)
        else:
            rows_topo = np.zeros(0, dtype=np.int32)
            cols_topo = np.zeros(0, dtype=np.int32)

        # 5. Compile Constraints from Model and Assembly
        compiled_constraints: List[Any] = []
        bind_view.elem_types, bind_view.elem_local_to_global = all_elem_types, elem_local_to_global
        if hasattr(model, "constraints"):
            # *TIE first: ADJUST moves nodes of global_coords, which the other constraints copy
            for cname, constraint in sorted(model.constraints.items(), key=lambda kv: not isinstance(kv[1], Tie)):
                bind = getattr(constraint, "bind", None)
                if callable(bind):
                    bind_kwargs: Dict[str, Any] = {"sys": bind_view}
                    try:
                        sig = inspect.signature(bind)
                        if "coords" in sig.parameters:
                            bind_kwargs["coords"] = (global_coords[:, :dof_dim] if dof_dim != dim
                                                     else global_coords)
                        if "dof_map" in sig.parameters:
                            bind_kwargs["dof_map"] = dof_map
                        if "model" in sig.parameters:
                            bind_kwargs["model"] = model
                    except (TypeError, ValueError):
                        pass
                    try:
                        ok = bind(nid_to_idx, global_nsets, node_local_to_global, dof_dim, global_elsets,
                                  elem_conn_0based, **bind_kwargs)
                    except (RegionError, InactiveDofError):
                        raise                      # unresolved / ambiguous / inactive-DOF reference: say which
                    except Exception:
                        ok = False
                    if not ok:
                        if from_deck:
                            # a deck constraint that silently vanished used to be
                            # only a warning here
                            raise ValueError(f"constraint {cname}: node/dof references do not resolve")
                        import warnings
                        warnings.warn(
                            f"Constraint {cname}: node/dof references unresolvable, "
                            "dropped from assembly")
                        continue
                compiled_constraints.append(constraint)

        # 6. Rotational DOFs no bound constraint stiffens, and their lever arms
        if not dof_map.is_uniform_translational:
            stiffened = np.zeros(num_dofs, dtype=bool)
            zero = np.zeros(num_dofs)
            for c in compiled_constraints:
                if getattr(c, "supports_dof_map", False):
                    _, (r_idx, c_idx, vals), _ = c.assemble(zero)
                    stiffened[r_idx[(r_idx == c_idx) & (vals != 0.0)]] = True
                    # a constraint that eliminates DOFs (exact, no penalty stiffness) names what it stiffens
                    stiffened[np.asarray(getattr(c, "stiffened_dofs", lambda: [])(), dtype=np.int64)] = True
                for gd, lever in getattr(c, "rotation_levers", lambda: [])():
                    dof_map.rot_lever[gd] = max(dof_map.rot_lever[gd], lever)
            dof_map.inert_dofs = np.flatnonzero(dof_map.field_mask("moment") & ~stiffened)

        # 7. Compile Predefined Fields from InitialStep
        compiled_predefined_fields = []
        if hasattr(model, "initial_step"):
            compiled_predefined_fields = list(model.initial_step.predefined_fields.values())

        # 8. Build Element-level SectionControls array (*SECTION CONTROLS in Abaqus)
        n_elems_total = len(all_elem_pids)
        elem_controls = np.zeros((n_elems_total, 8), dtype=np.float64)
        elem_controls[:, 0] = 1.0   # distortion_control default ON
        elem_controls[:, 1] = 0.1   # length_ratio default 0.1
        elem_controls[:, 2] = 0.0   # viscous_damping default 0.0
        elem_controls[:, 3] = 1.0   # anti_inversion_barrier default ON
        elem_controls[:, 4] = 0.02  # min_det_f default 0.02
        elem_controls[:, 5] = 3.0   # hourglass_control not given: STIFFNESS, ENHANCED for hyperelastic (per material)
        elem_controls[:, 6] = 0.0   # 0 = kernel default: 3D Flanagan-Belytschko alpha 0.05, 2D scale 1.0 (the slot means alpha in 3D)
        for e_idx, pid in enumerate(all_elem_pids):
            if pid in controls_by_pid:
                elem_controls[e_idx] = controls_by_pid[pid].to_control_array()

        sys = FlattenedSolverSystem(
            coords=global_coords,
            elem_conn_0based=elem_conn_0based,
            elem_types=all_elem_types,
            dim=dim,
            elem_pids=np.array(all_elem_pids, dtype=np.int32),
            materials_by_pid=materials_by_pid,
            material_names_by_pid=material_names_by_pid,
            node_local_to_global=node_local_to_global,
            elem_local_to_global=elem_local_to_global,
            nid_to_idx=nid_to_idx,
            global_nsets=global_nsets,
            global_elsets=global_elsets,
            rows_topo=rows_topo,
            cols_topo=cols_topo,
            num_dofs=num_dofs,
            constraints=compiled_constraints,
            predefined_fields=compiled_predefined_fields,
            controls_by_pid=controls_by_pid,
            elem_controls=elem_controls,
            dof_map=dof_map,
            thickness_by_pid=thickness_by_pid,
        )

        from dispsolver.model.nodal_transform import build_nodal_transforms
        sys.ambiguous_names = ambiguous_names
        sys.assembly_name = self.name
        node_transforms, has_transforms = build_nodal_transforms(sys, model)
        sys.node_transforms = node_transforms
        sys.has_transforms = has_transforms
        return sys


