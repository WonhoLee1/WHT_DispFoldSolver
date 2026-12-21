"""StepPlan -- the step's boundary conditions and loads, lowered once.

``lower_step`` is called at the start of each solver's ``solve()``; it
resolves every region / amplitude / surface of the step's active BCs and
loads to solver indices (raising, with the deck location, on anything that
does not resolve) and precomputes everything geometry-independent. Per
increment the solver then asks the plan for

  * ``prescribed(t, u_step_start)`` -> (dof indices, values) of the Dirichlet
    DOFs, and
  * ``f_ext(t, u)`` -> the external force vector.

One implementation serves the 2D and the 3D solver (``dim``), so twin decks
give the same vectors by construction.

Semantics (unchanged from the former per-solver code unless noted):
  * BC: ``UserFunctionBC`` per node; displacement BC = target * amplitude(t);
    without an amplitude the step's default variation applies: RAMP from the
    step-start displacement, ``u0 + (target - u0) * clamp(t / time_period)``,
    or STEP, the target at once.
  * Loads without an amplitude: the same default variation, RAMP from zero.
  * The default variation is ``step.amplitude`` (*STEP, AMPLITUDE=), else the
    Abaqus procedure default: RAMP for STATIC/QUASISTATIC, STEP otherwise.
  * Pressure (element face P1.. on an elset, or an element-based surface):
    integrated through ``dispsolver.loads.face_pressure_forces``. With
    NLGEOM on it is a follower load integrated on X + u (u = the
    displacement passed in, the increment-start displacement, so a lagged
    follower with no load stiffness); with NLGEOM off, on X.
  * 3D gravity / body force: consistent weights (``body_force_weights``);
    GRAV is scaled by the element's own density and raises if it has none.
    2D body loads are still refused (the plane-thickness convention of the
    weights is unit thickness and is not settled).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from dispsolver.loads import body_force_weights, face_pressure_forces, load_type
from dispsolver.model.dof_map import DofMap, inert_rotations_to_hold, refuse_inert_rotation, resolve_bc_targets
from dispsolver.model.amplitude import UserFunctionAmplitude
from dispsolver.model.step import EntityStatus, validate_step_procedure
from dispsolver.model.regions import (
    describe as _describe,
    node_ids_of,
    resolve_elem_region,
    resolve_node_region,
)

_STATIC_PROCS = ("STATIC", "QUASISTATIC")


def _is_static(step: Any) -> bool:
    return str(getattr(step, "procedure", "STATIC")).upper() in _STATIC_PROCS


def _ramps_by_default(step: Any) -> bool:
    """Whether loads and BCs without an amplitude ramp over the step."""
    amplitude = getattr(step, "amplitude", None)
    if amplitude is not None:
        return str(amplitude).upper() == "RAMP"
    return _is_static(step)


def _clamp_ramp(t: float, period: float) -> float:
    return min(max(t / max(period, 1e-12), 0.0), 1.0)


def _load_ramp(step: Any, load: Any, t: float, period: float) -> float:
    """Default variation (*STEP, AMPLITUDE= or the procedure's own) of a load
    without an amplitude; 1 when the load has one."""
    if getattr(load, "amplitude", None) is None and _ramps_by_default(step):
        return _clamp_ramp(t, period)
    return 1.0


def step_start_total_time(step: Any) -> float:
    """Total time at the start of ``step``: the periods of the steps before it."""
    total, parent = 0.0, getattr(step, "parent_step", None)
    while parent is not None:
        total += float(getattr(parent, "time_period", 0.0))
        parent = getattr(parent, "parent_step", None)
    return total


def _amplitude_time(step: Any, attr: str, name: str, amplitude: Any, t: float) -> float:
    """Time at which the amplitude of a load or BC is evaluated at step time t.

    A total time amplitude (TIME=TOTAL TIME) is read at the total time, in every
    step that keeps the condition.  Otherwise it is a function of step time, and
    Abaqus: a prescribed condition that refers to one and is not redefined in
    a later step stays constant at its magnitude at the end of the previous
    step.  So a condition propagated into this step uses the end time of the
    step that last defined it.  User function amplitudes keep following t."""
    if amplitude is None or isinstance(amplitude, UserFunctionAmplitude):
        return t
    if getattr(amplitude, "time_type", "STEP") == "TOTAL":
        return step_start_total_time(step) + t
    origin = step
    while True:
        entry = getattr(origin, attr, {}).get(name)
        parent = getattr(origin, "parent_step", None)
        if entry is None or parent is None or entry.status is not EntityStatus.PROPAGATED:
            break
        origin = parent
    return t if origin is step else float(getattr(origin, "time_period", 1.0))


# ----------------------------------------------------------------- regions
def _node_gids(sys: Any, mesh: Any, region: Any, step: Any, what: str) -> List[int]:
    """Global node ids of a BC/load region; raises if it does not resolve."""
    if sys is not None and hasattr(sys, "global_nsets"):
        return node_ids_of(sys, resolve_node_region(sys, region, step, what=what))
    # model-less use (solver built directly from a mesh): mesh sets only
    if isinstance(region, str) and region.upper() == "ALL":
        return list(mesh.nodes.keys())
    for attr in ("node_sets", "sets"):
        for k, v in (getattr(mesh, attr, {}) or {}).items():
            if str(k).upper() == str(region).upper():
                return list(v.node_ids)
    if isinstance(region, (int, np.integer)) or (isinstance(region, str) and region.isdigit()):
        if int(region) in mesh.nodes:
            return [int(region)]
    raise ValueError(f"{what}: node region {region!r} does not resolve")


def _elements_of(sys: Any, mesh: Any, region: Any, what: str, allow_blank_all: bool = False) -> list:
    """Element objects of an element region (an elset, or a single element)."""
    elems = list(mesh.elements.values())
    if sys is not None and hasattr(sys, "global_elsets"):
        rows = resolve_elem_region(sys, region, what=what, allow_blank_all=allow_blank_all)
        return [elems[int(r)] for r in rows]
    if region in (None, "") or (isinstance(region, str) and region.upper() == "ALL"):
        if region in (None, "") and not allow_blank_all:
            raise ValueError(f"{what}: empty element region")
        return elems
    for k, v in (getattr(mesh, "element_sets", {}) or {}).items():
        if str(k).upper() == str(region).upper():
            return [mesh.elements[e] for e in v if e in mesh.elements]
    if isinstance(region, (int, np.integer)) or (isinstance(region, str) and region.isdigit()):
        if int(region) in mesh.elements:
            return [mesh.elements[int(region)]]
    raise ValueError(f"{what}: element region {region!r} needs the model system or a mesh element set")


def _surface_faces(region: Any, sys: Any, model: Any):
    """Element-based surface -> [(global element id, 1-based face id)], or None
    when `region` is not a surface. Accepts an assembly surface name or an
    instance-qualified part surface ("INST.SURF")."""
    if model is None or sys is None or not isinstance(region, str):
        return None
    asm = getattr(model, "root_assembly", None)
    l2g = getattr(sys, "elem_local_to_global", {})
    out = []
    if asm is not None and region in getattr(asm, "surfaces", {}):
        for inst, local_eid, fid in getattr(asm.surfaces[region], "inst_faces", None) or []:
            gid = l2g.get((inst, local_eid))
            if gid is not None:
                out.append((gid, fid))
        return out or None
    if "." in region and asm is not None:
        inst_name, surf_name = region.split(".", 1)
        inst = getattr(asm, "instances", {}).get(inst_name)
        part = getattr(inst, "part", inst)
        surf = getattr(part, "surfaces", {}).get(surf_name) if part is not None else None
        if surf is None:
            return None
        for ef in getattr(surf, "faces", None) or []:
            eid = ef.element_id if hasattr(ef, "element_id") else ef[0]
            fid = ef.face_id if hasattr(ef, "face_id") else ef[1]
            gid = l2g.get((inst_name, eid))
            if gid is not None:
                out.append((gid, fid))
        return out or None
    return None


# ------------------------------------------------------------------ terms
class _UserBC:
    """UserFunctionBC: evaluated per node every call."""

    def __init__(self, bc: Any, label: str, nodes: np.ndarray, coords: np.ndarray, dim: int,
                 dof_map: Optional[DofMap] = None):
        self.bc, self.label, self.nodes, self.coords, self.dim = bc, label, nodes, coords, dim
        self.dof_map = dof_map

    def prescribed(self, t: float, u0: Optional[np.ndarray], total_time: float):
        dofs: List[int] = []
        vals: List[float] = []
        dm = self.dof_map
        for n_idx, xy in zip(self.nodes, self.coords):
            res = self.bc.evaluate_node(xy, t, step_time=t)
            if res is None:
                continue
            for d in range(self.dim):
                v = res[d] if len(res) > d else None
                if v is not None:
                    gd = dm.global_dof(int(n_idx), d + 1, strict=True) if dm is not None else (self.dim * int(n_idx) + d)
                    dofs.append(gd)
                    vals.append(float(v))
        return np.array(dofs, dtype=np.int64), np.array(vals, dtype=np.float64)


class _DispBC:
    """Displacement BC: fixed (dof, target) pairs plus amplitude / ramp."""

    def __init__(self, bc: Any, label: str, dofs: np.ndarray, targets: np.ndarray,
                 amp: Any, step: Any, name: str = ""):
        self.step, self.name = step, name
        self.bc, self.label, self.dofs, self.targets, self.amp = bc, label, dofs, targets, amp
        self.ramps = _ramps_by_default(step)

    def prescribed(self, t: float, u0: Optional[np.ndarray], total_time: float):
        if self.amp is not None:
            t = _amplitude_time(self.step, "boundary_conditions", self.name, self.amp, t)
            return self.dofs, self.targets * self.amp.evaluate(t, step_time=t, total_time=total_time)
        if self.ramps:
            s = _clamp_ramp(t, total_time)
            base = u0[self.dofs] if u0 is not None else np.zeros(len(self.dofs))
            return self.dofs, base + (self.targets - base) * s
        return self.dofs, self.targets * 1.0


class _NodalLoad:
    def __init__(self, name: str, load: Any, label: str, nodes: np.ndarray, dim: int):
        self.name = name
        self.load, self.label, self.nodes, self.dim = load, label, nodes, dim


def _face_thickness(mesh: Any, sys: Any, elem: Any, dim: int) -> float:
    """Out-of-plane thickness of one element's face load (A14). 2D only: face
    pressure is force per unit thickness on a plane element. CAX (axisymmetric),
    T2D2 (section area) and COH2D4 keep their own convention (factor 1)."""
    if dim != 2:
        return 1.0
    et = str(getattr(elem, "elem_type", "")).upper()
    if et.startswith(("CAX", "CGAX")) or et in ("T2D2", "COH2D4"):
        return 1.0
    tmap = getattr(mesh, "thickness_by_pid", None) or getattr(sys, "thickness_by_pid", None) or {}
    return float(tmap.get(getattr(elem, "pid", 0), 1.0))


class _PressureLoad:
    """Face pressure: faces = [(node index array of the element, elem_type,
    face, thickness)]. `dofs`/`unit` hold the p = 1 reference forces when the
    load is not a follower load."""

    def __init__(self, name: str, load: Any, label: str, faces: list):
        self.name = name
        self.load, self.label, self.faces = load, label, faces
        self.dofs: Optional[np.ndarray] = None
        self.unit: Optional[np.ndarray] = None


class _BodyLoad:
    def __init__(self, name: str, load: Any, label: str, is_grav: bool, node_idx: np.ndarray,
                 weights: np.ndarray, scale: np.ndarray):
        self.name = name
        self.load, self.label, self.is_grav = load, label, is_grav
        self.node_idx, self.weights, self.scale = node_idx, weights, scale


# ------------------------------------------------------------------- plan
class _TemperatureTerm:
    """One *TEMPERATURE data line: node rows, magnitude, amplitude (None: the step's default variation)."""

    def __init__(self, name: str, rows: np.ndarray, magnitude: float, amp: Any):
        self.name, self.rows, self.magnitude, self.amp = name, rows, float(magnitude), amp


def _temperature_terms(step: Any, sys: Any, mesh: Any, model: Any) -> List[_TemperatureTerm]:
    """The *TEMPERATURE lines of `step`, in input order (a later line wins on a shared node)."""
    nid_map = mesh.node_id_to_index()
    terms = []
    for name, pf in getattr(step, "predefined_fields", {}).items():
        if str(getattr(pf, "field_type", "")).upper() != "TEMPERATURE":
            continue
        label = f"*TEMPERATURE {pf.region}"
        rows = np.array([nid_map[g] for g in _node_gids(sys, mesh, pf.region, step, label)], dtype=np.int64)
        amp = getattr(pf, "amplitude", None)
        if isinstance(amp, str):
            found = (getattr(model, "amplitudes", None) or {}).get(amp)
            if found is None:
                raise ValueError(f"{label}: amplitude {amp!r} is not defined")
            amp = found
        terms.append(_TemperatureTerm(name, rows, float(pf.values), amp))
    return terms


def initial_nodal_temperature(sys: Any, mesh: Any, fields: Any) -> np.ndarray:
    """Nodal initial temperatures (*INITIAL CONDITIONS, TYPE=TEMPERATURE): 0 at a node without one."""
    nid_map = mesh.node_id_to_index()
    T = np.zeros(len(nid_map), dtype=np.float64)
    for pf in fields:
        if str(getattr(pf, "field_type", "")).upper() != "TEMPERATURE":
            continue
        if not np.isscalar(pf.values):
            raise NotImplementedError(f"initial temperature {pf.name}: only one value per node is represented")
        gids = _node_gids(sys, mesh, pf.region, None, f"initial temperature {pf.name}")
        T[[nid_map[g] for g in gids]] = float(pf.values)
    return T


class StepPlan:
    def __init__(self, step: Any, dim: int, num_dofs: int, nlgeom: bool, total_time: float,
                 coords: np.ndarray, dof_map: Optional[DofMap] = None):
        self.step = step
        self.dim = dim
        self.num_dofs = num_dofs
        self.nlgeom = bool(nlgeom)
        self.total_time = float(total_time)
        self.model = getattr(step, "parent_model", None)
        self._coords = coords
        self.dof_map: DofMap = dof_map if dof_map is not None else DofMap.uniform(len(coords), dim)
        self.bcs: list = []
        self.nodal: List[_NodalLoad] = []
        self.pressures: List[_PressureLoad] = []
        self.bodies: List[_BodyLoad] = []
        self.previous: Optional["StepPlan"] = None   # loads of the previous step, when this step ramps from them
        self.temperatures: List[_TemperatureTerm] = []          # *TEMPERATURE lines of this step
        self.temperature_op_new = False                          # *TEMPERATURE, OP=NEW in this step
        self.held_total_time: List[Tuple[int, _TemperatureTerm]] = []   # earlier lines on a total time amplitude

    # -------------------------------------------------------------- BCs
    def prescribed(self, t: float, u_step_start: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """(DOF indices, prescribed values) at time t. Later BCs come later in
        the arrays, so a solver applying them in order lets them override."""
        dofs = [np.zeros(0, dtype=np.int64)]
        vals = [np.zeros(0, dtype=np.float64)]
        for term in self.bcs:
            d, v = term.prescribed(t, u_step_start, self.total_time)
            dofs.append(np.asarray(d, dtype=np.int64))
            vals.append(np.asarray(v, dtype=np.float64))
        return np.concatenate(dofs), np.concatenate(vals)

    # ------------------------------------------------------- temperature
    def temperature(self, t: float, T_start: np.ndarray, T_initial: np.ndarray) -> np.ndarray:
        """Nodal temperatures at step time t (Keywords Guide *TEMPERATURE; Analysis Guide, Predefined Fields).

        T_start: the temperatures at the start of the step; T_initial: the initial conditions (0 where none).
        A line without AMPLITUDE follows the step's default variation: RAMP from T_start to its
        magnitude in a static step, or the magnitude at once (*STEP, AMPLITUDE=STEP). A line with
        AMPLITUDE is magnitude x amplitude. A node no line of this step names keeps T_start, unless an
        earlier step gave it a total time amplitude (it keeps following it) or this step has OP=NEW
        (it goes back to T_initial with the step's default variation)."""
        T_start = np.asarray(T_start, dtype=np.float64)
        period = float(getattr(self.step, "time_period", 1.0))
        ramp = _clamp_ramp(t, period) if _ramps_by_default(self.step) else 1.0
        total = step_start_total_time(self.step) + t
        if self.temperature_op_new:
            T = T_start + ramp * (np.asarray(T_initial, dtype=np.float64) - T_start)
        else:
            T = T_start.copy()
            for row, term in self.held_total_time:
                T[row] = term.magnitude * term.amp.evaluate(total, step_time=t, total_time=total)
        for term in self.temperatures:
            if term.amp is None:
                T[term.rows] = T_start[term.rows] + ramp * (term.magnitude - T_start[term.rows])
            else:
                ta = total if getattr(term.amp, "time_type", "STEP") == "TOTAL" else t
                T[term.rows] = term.magnitude * term.amp.evaluate(ta, step_time=t, total_time=total)
        return T

    # ------------------------------------------------------------ loads
    def f_ext(self, t: float, u: Optional[np.ndarray]) -> np.ndarray:
        """External force vector at time t. `u` (the increment-start
        displacement) is used only by follower pressure terms.

        A load without an amplitude ramps from its value at the end of the
        previous step (zero when it is new) to its magnitude in this step, and
        a load removed in this step ramps to zero."""
        f = np.zeros(self.num_dofs, dtype=np.float64)
        self._add_loads(f, t, u, lambda name: 1.0)
        if self.previous is not None:
            rest = 1.0 - _clamp_ramp(t, float(getattr(self.step, "time_period", 1.0)))
            if rest > 0.0:
                own = {term.name for term in self.nodal + self.bodies + self.pressures
                       if getattr(term.load, "amplitude", None) is not None}
                end = float(getattr(self.previous.step, "time_period", 1.0))
                self.previous._add_loads(f, end, u, lambda name: 0.0 if name in own else rest)
        return f

    def _add_loads(self, f: np.ndarray, t: float, u: Optional[np.ndarray],
                   weight: Callable[[str], float]) -> None:
        """Add weight(load name) times the loads of this step at time t to f."""
        dim = self.dim
        dm = self.dof_map
        period = float(getattr(self.step, "time_period", 1.0))
        model = self.model

        def when(term: Any) -> float:
            amp = getattr(term.load, "amplitude", None)
            if isinstance(amp, str):
                amp = (getattr(model, "amplitudes", None) or {}).get(amp, amp)
            return _amplitude_time(self.step, "loads", term.name, amp, t)

        for term in self.nodal:
            load, ta = term.load, when(term)
            if hasattr(load, "get_dof_loads"):
                dof_vals = load.get_dof_loads(t=ta, step_time=ta, model=model)
                ramp = _load_ramp(self.step, load, t, period) * weight(term.name)
                for label, mag in dof_vals.items():
                    scaled = float(mag) * ramp
                    gdofs = np.array([dm.global_dof(int(n_idx), label, strict=True) for n_idx in term.nodes],
                                     dtype=np.int64)
                    np.add.at(f, gdofs, scaled)
            else:
                f_vec = np.asarray(load.get_force_vector(t=ta, step_time=ta, model=model), dtype=np.float64)
                f_vec = f_vec * _load_ramp(self.step, load, t, period) * weight(term.name)
                for d in range(dim):
                    np.add.at(f, dm.transl_dofs[term.nodes, d], f_vec[d])

        for term in self.bodies:
            load, ta = term.load, when(term)
            if term.is_grav:
                vec = np.asarray(load.get_acceleration_vector(t=ta, step_time=ta, model=model), dtype=np.float64)
            else:
                vec = np.asarray(load.get_force_vector(t=ta, step_time=ta, model=model), dtype=np.float64)
            vec = vec * _load_ramp(self.step, load, t, period) * weight(term.name)
            contrib = (term.weights * term.scale)[:, None] * vec[None, :dim]
            for d in range(dim):
                gdofs = dm.transl_dofs[term.node_idx, d]
                valid = gdofs >= 0
                if np.any(valid):
                    np.add.at(f, gdofs[valid], contrib[valid, d])

        for term in self.pressures:
            load, ta = term.load, when(term)
            if hasattr(load, "get_magnitude"):
                p = float(load.get_magnitude(t=ta, step_time=ta, model=model))
            else:
                p = float(getattr(load, "magnitude", 0.0))
            p *= _load_ramp(self.step, load, t, period) * weight(term.name)
            if p == 0.0:
                continue
            if term.unit is not None:
                np.add.at(f, term.dofs, p * term.unit)
                continue
            # follower: integrate on X + u
            U = None if u is None else dm.gather_translational(u).reshape(-1, dim)
            for conn, etype, face, t_face in term.faces:
                Xe = self._coords[conn] + (0.0 if U is None else U[conn])
                loc, forces = self._face(Xe, etype, face, 1.0, term)
                if t_face != 1.0:
                    forces = np.asarray(forces, dtype=np.float64) * t_face
                nodes = conn[loc]
                for d in range(dim):
                    gdofs = dm.transl_dofs[nodes, d]
                    np.add.at(f, gdofs, p * forces[:, d])

    def _face(self, Xe, etype, face, p, term):
        try:
            return face_pressure_forces(Xe, etype, face, p)
        except (KeyError, IndexError) as exc:
            raise ValueError(f"{term.label}: {etype} has no face {face}") from exc


# ------------------------------------------------------------------ lower
def _face_number(load: Any, label: str) -> int:
    face_name = getattr(load, "face", getattr(load, "face_name", None))
    if not face_name:
        raise ValueError(f"{label}: element face is not specified (expected P1..P6 / S1..S6)")
    spec = load_type("DLOAD", str(face_name).strip())
    if spec.kind != "face_pressure" or spec.face is None:
        raise ValueError(f"{label}: element face {face_name!r} is not a face number (expected P1..P6 / S1..S6)")
    return int(spec.face)


def lower_step(step: Any, sys: Any, mesh: Any, dim: int, nlgeom: bool, *,
               total_time: Optional[float] = None,
               explicit_density: Optional[Callable[[int], float]] = None) -> StepPlan:
    """Resolve `step`'s active BCs and loads against `sys` / `mesh` once.

    total_time defaults to step.time_period. explicit_density(row) is the
    density the deck gives element `row` (0.0 when its material has none);
    needed only for *DLOAD GRAV.
    """
    if total_time is None:
        total_time = getattr(step, "time_period", 1.0)
    validate_step_procedure(step)
    nid_map = mesh.node_id_to_index()
    coords = np.asarray(mesh.nodes_array(), dtype=np.float64)
    dof_map = getattr(sys, "dof_map", None) if sys is not None else None
    if dof_map is None:
        dof_map = DofMap.uniform(len(nid_map), dim)
    plan = StepPlan(step, dim, dof_map.num_dofs, nlgeom, total_time, coords, dof_map=dof_map)
    model = plan.model
    bc_fields = ((1, "u1"), (2, "u2"), (3, "u3"), (4, "ur1"), (5, "ur2"), (6, "ur3"))

    # ---- BCs
    if hasattr(step, "get_active_bcs"):
        for bc_name, bc in step.get_active_bcs().items():
            label = _describe(bc, f"BC {bc_name}")
            gids = _node_gids(sys, mesh, bc.region, step, label)
            nodes = np.array([nid_map[g] for g in gids], dtype=np.int64)
            if hasattr(bc, "evaluate_node"):
                plan.bcs.append(_UserBC(bc, label, nodes, coords[nodes], dim, dof_map=dof_map))
            elif any(getattr(bc, attr, None) is not None for _, attr in bc_fields) or any(
                hasattr(bc, attr) for _, attr in bc_fields[:dim]
            ):
                amp = None
                if bc.amplitude is not None:
                    if isinstance(bc.amplitude, str):
                        amps = getattr(model, "amplitudes", None)
                        amp = amps.get(bc.amplitude, None) if amps is not None else None
                    elif hasattr(bc.amplitude, "evaluate"):
                        amp = bc.amplitude
                    if amp is None:
                        raise ValueError(f"{label}: amplitude {bc.amplitude!r} is not defined")
                dofs, targets = resolve_bc_targets(dof_map, nodes, bc, dim)
                plan.bcs.append(_DispBC(bc, label, dofs, targets, amp, step, bc_name))

    disp = [term for term in plan.bcs if isinstance(term, _DispBC)]
    held = inert_rotations_to_hold(
        dof_map,
        np.concatenate([term.dofs for term in disp]) if disp else np.zeros(0, dtype=np.int64),
        np.concatenate([term.targets for term in disp]) if disp else np.zeros(0))
    if held.size:
        plan.bcs.append(_DispBC(None, "unstiffened rotations", held, np.zeros(held.size), None, step))

    _lower_loads(plan, sys, mesh, explicit_density)
    parent = getattr(step, "parent_step", None)
    plan.temperatures = _temperature_terms(step, sys, mesh, model)
    plan.temperature_op_new = bool(getattr(step, "temperature_op_new", False))
    earlier, p = [], parent
    while p is not None:
        earlier.append(p)
        p = getattr(p, "parent_step", None)
    held = {}                       # node row -> the line of an earlier step that defines it now
    for s in reversed(earlier):
        if getattr(s, "temperature_op_new", False):
            held.clear()
        for term in _temperature_terms(s, sys, mesh, model):
            for row in term.rows:
                held[int(row)] = term
    plan.held_total_time = [(row, term) for row, term in held.items()
                            if term.amp is not None and getattr(term.amp, "time_type", "STEP") == "TOTAL"]
    if parent is not None and _ramps_by_default(step) and getattr(parent, "loads", None):
        plan.previous = StepPlan(parent, dim, dof_map.num_dofs, nlgeom, getattr(parent, "time_period", 1.0),
                                 coords, dof_map=dof_map)
        plan.previous.model = model
        _lower_loads(plan.previous, sys, mesh, explicit_density)
    return plan


def _lower_loads(plan: StepPlan, sys: Any, mesh: Any, explicit_density: Optional[Callable[[int], float]]) -> None:
    """Resolve the active loads of plan.step into plan."""
    step, dim, coords, dof_map, model = plan.step, plan.dim, plan._coords, plan.dof_map, plan.model
    nid_map = mesh.node_id_to_index()
    cload_fields = ((1, "cf1"), (2, "cf2"), (3, "cf3"), (4, "cm1"), (5, "cm2"), (6, "cm3"))
    if hasattr(step, "get_active_loads"):
        for load_name, load in step.get_active_loads().items():
            is_grav = hasattr(load, "get_acceleration_vector")
            if is_grav or type(load).__name__ == "BodyForce" or hasattr(load, "b1"):
                label = _describe(load, f"load {load_name}")
                if dim == 2:
                    # A19: plane elements take BX/BY/GRAV (force per unit volume,
                    # weights are per unit out-of-plane thickness and scaled by t
                    # below). The out-of-plane (BZ / g3) component has no 2D DOF,
                    # and axisymmetric elements take GRAV only (ring weights).
                    z_comp = float(getattr(load, "b3", 0.0) or 0.0) if not is_grav \
                        else float(getattr(load, "comp3", 0.0) or 0.0)
                    if z_comp != 0.0:
                        raise NotImplementedError(f"{label}: out-of-plane body force component "
                                                  f"is not applicable to 2D elements")
                elems = _elements_of(sys, mesh, load.region, label, allow_blank_all=is_grav)
                row_of = {e.id if hasattr(e, "id") else e.eid: r for r, e in enumerate(mesh.elements.values())}
                node_idx: List[int] = []
                weights: List[float] = []
                scale: List[float] = []
                for e in elems:
                    if dim == 2:
                        et_up = str(e.elem_type).upper()
                        if et_up.startswith(("CAX", "CGAX")) and not is_grav:
                            raise NotImplementedError(f"{label}: BX/BY body force on axisymmetric "
                                                      f"element {e.id if hasattr(e, 'id') else e.eid} "
                                                      f"is not implemented (use GRAV; BR/BZ labels are not read)")
                        if et_up in ("T2D2", "COH2D4") or et_up.startswith("COH"):
                            raise NotImplementedError(f"{label}: body force on {e.elem_type} "
                                                      f"is not implemented in the 2D solver")
                    conn = np.array([nid_map[n] for n in e.node_ids], dtype=np.int64)
                    w = body_force_weights(coords[conn], e.elem_type)
                    s = 1.0
                    if is_grav:
                        row = row_of[e.id if hasattr(e, "id") else e.eid]
                        s = float(explicit_density(row)) if explicit_density is not None else 0.0
                        if s <= 0.0:
                            raise ValueError(f"{label}: *DLOAD GRAV on element row {row} whose "
                                             f"material has no *DENSITY")
                    # A14/A19: plane weights are per unit thickness; CAX weights are
                    # already ring volumes (factor 1 from _face_thickness).
                    s *= _face_thickness(mesh, sys, e, dim)
                    node_idx.extend(conn.tolist())
                    weights.extend(np.asarray(w, dtype=np.float64).tolist())
                    scale.extend([s] * len(conn))
                plan.bodies.append(_BodyLoad(load_name, load, label, is_grav, np.array(node_idx, dtype=np.int64),
                                             np.array(weights), np.array(scale)))

            elif hasattr(load, "get_force_vector"):
                label = _describe(load, f"load {load_name}")
                gids = _node_gids(sys, mesh, load.region, step, label)
                target_nodes = np.array([nid_map[g] for g in gids], dtype=np.int64)
                for dof_lab, attr in cload_fields:
                    if getattr(load, attr, None) is not None:
                        for n_idx in target_nodes:
                            gd = dof_map.global_dof(int(n_idx), dof_lab, strict=True)
                            refuse_inert_rotation(dof_map, gd, float(getattr(load, attr)))
                plan.nodal.append(_NodalLoad(load_name, load, label, target_nodes, dim))

            elif (hasattr(load, "get_magnitude") or hasattr(load, "magnitude")
                  or type(load).__name__ == "Pressure") and hasattr(load, "region"):
                label = _describe(load, f"pressure load {load_name!r}")
                faces: list = []
                surf = _surface_faces(load.region, sys, model)
                if surf is not None:
                    for gid, fid in surf:
                        e = mesh.elements[gid]
                        faces.append((np.array([nid_map[n] for n in e.node_ids], dtype=np.int64),
                                      e.elem_type, int(fid), _face_thickness(mesh, sys, e, dim)))
                else:
                    face = _face_number(load, label)
                    for e in _elements_of(sys, mesh, load.region, label):
                        faces.append((np.array([nid_map[n] for n in e.node_ids], dtype=np.int64),
                                      e.elem_type, face, _face_thickness(mesh, sys, e, dim)))
                if not faces:
                    raise ValueError(f"{label}: region {load.region!r} resolved to no element faces")
                term = _PressureLoad(load_name, load, label, faces)
                if not plan.nlgeom:
                    d_all: List[np.ndarray] = []
                    f_all: List[np.ndarray] = []
                    for conn, etype, face, t_face in faces:
                        loc, forces = plan._face(coords[conn], etype, face, 1.0, term)
                        if t_face != 1.0:
                            forces = np.asarray(forces, dtype=np.float64) * t_face
                        nodes = conn[loc]
                        d_all.append(dof_map.transl_dofs[nodes, :].ravel())
                        f_all.append(np.asarray(forces, dtype=np.float64).ravel())
                    term.dofs = np.concatenate(d_all)
                    term.unit = np.concatenate(f_all)
                plan.pressures.append(term)
