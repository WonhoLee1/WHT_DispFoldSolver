"""Step, Boundary Condition, Load, Interaction, and PredefinedField definitions for CAE model hierarchy."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Sequence, Any, Union
import numpy as np


class EntityStatus(Enum):
    """Lifecycle status of a BC, Load, or Interaction within an Analysis Step."""
    CREATED = "CREATED"          # Newly created in this step
    PROPAGATED = "PROPAGATED"    # Inherited from parent step without change
    MODIFIED = "MODIFIED"        # Modified in this step (amplitude, magnitude, etc.)
    DEACTIVATED = "DEACTIVATED"  # Turned off (inactive) in this step
    REACTIVATED = "REACTIVATED"  # Re-enabled in this step after being deactivated


from dispsolver.model.amplitude import Amplitude, TabularAmplitude, SmoothStepAmplitude, UserFunctionAmplitude
from dispsolver.model.bc import BoundaryCondition, DisplacementBC, VelocityBC, UserFunctionBC
from dispsolver.model.load import Load, ConcentratedForce, ConcentratedLoad, Pressure, Gravity, BodyForce
from dispsolver.model.sensor import Sensor, SensorManager, IterationHook, ControlAction
from dispsolver.model.control import SolutionControl




@dataclass
class PredefinedField:
    """Predefined field condition assigned in InitialStep (Initial Stress, Velocity, SDVs, etc.)."""
    name: str
    field_type: str  # "STRESS", "STRAIN", "VELOCITY", "TEMPERATURE", "SDV"
    region: str       # Set name or "ALL"
    values: Any       # Scalar, vector, or tensor values
    amplitude: Any = None   # *TEMPERATURE, AMPLITUDE= (a name or an Amplitude); None: the step's default variation


@dataclass
class StepStateEntry:
    """Tracks an entity instance alongside its step lifecycle status and local modifications."""
    entity: Any
    status: EntityStatus = EntityStatus.CREATED
    modified_params: Dict[str, Any] = field(default_factory=dict)

    def is_active(self) -> bool:
        """Return True if entity is active in the current step."""
        return self.status in [EntityStatus.CREATED, EntityStatus.PROPAGATED, EntityStatus.MODIFIED, EntityStatus.REACTIVATED]


SUPPORTED_STEP_PROCEDURES = frozenset({"STATIC", "QUASISTATIC", "DYNAMIC"})

# Canonical (normalized) Abaqus procedure keywords in abaqus_keyword_index.json
# other than STATIC and DYNAMIC. Kept explicit so non-procedure step keywords
# (*BOUNDARY, *CLOAD, etc.) are not misclassified as procedures when unsupported.
UNSUPPORTED_PROCEDURE_KEYWORDS = frozenset({
    "ANNEAL",
    "BUCKLE",
    "COMPLEX FREQUENCY",
    "COUPLED TEMPERATURE DISPLACEMENT",
    "COUPLED THERMAL ELECTRICAL",
    "COUPLED THERMAL ELECTROCHEMICAL",
    "DIRECT CYCLIC",
    "DYNAMIC TEMPERATURE DISPLACEMENT",
    "ELECTROMAGNETIC",
    "FREQUENCY",
    "GEOSTATIC",
    "HEAT TRANSFER",
    "MAGNETOSTATIC",
    "MASS DIFFUSION",
    "MATRIX GENERATE",
    "MODAL DYNAMIC",
    "ONE STEP INVERSE",
    "RANDOM RESPONSE",
    "RESPONSE SPECTRUM",
    "SOILS",
    "STEADY STATE DYNAMICS",
    "STEADY STATE TRANSPORT",
    "SUBSTRUCTURE GENERATE",
    "VISCO",
})


class Step:
    """Analysis Step definition (Static, Dynamic, Visco, etc.) with parent-child step tree hierarchy."""

    def __init__(
        self,
        name: str,
        procedure: str = "STATIC",
        time_period: float = 1.0,
        parent_step: Optional[Step] = None,
        nlgeom: bool = True,
        dt_init: float = 0.02,
        dt_min: float = 1e-5,
        dt_max: float = 0.05,
        stabilize: Optional[Union[bool, float, dict]] = None,
        factor: Optional[float] = None,
        allsdvtol: Optional[float] = None,
        amplitude: Optional[str] = None
    ):
        self.name = str(name)
        self.procedure = str(procedure).upper()
        # Variation over the step of loads and BCs without an amplitude of their own
        # (*STEP, AMPLITUDE=STEP|RAMP); None: the procedure's Abaqus default.
        self.amplitude: Optional[str] = None
        if amplitude is not None:
            self.amplitude = str(amplitude).strip().upper()
            if self.amplitude not in ("STEP", "RAMP"):
                raise ValueError(f"step {self.name!r}: amplitude must be 'STEP' or 'RAMP', got {amplitude!r}")
        self.time_period = float(time_period)
        self.nlgeom = bool(nlgeom)
        self.dt_init = float(dt_init)
        self.dt_min = float(dt_min)
        self.dt_max = float(dt_max)
        # *STEP, EXTRAPOLATION= (initial-solution estimate of the automatic
        # incrementation; None = the Abaqus default LINEAR applies). Read by
        # DynamicSolver2D.solve / DynamicSolver3D.solve.
        self.extrapolation: Optional[str] = None
        # Time integration the procedure requires, applied by the solver's solve(step):
        # {"name": "quasistatic"} (*STATIC) or {"name": "hht-tf"|"hht-md", "alpha", "beta",
        # "gamma", "initial_acceleration"} (*DYNAMIC). None (the Python API default): the
        # solver keeps the time_integrator it was constructed with.
        self.time_integration: Optional[Dict[str, Any]] = None

        # Viscous stabilization (*STATIC, STABILIZE)
        self.stabilize: Optional[Dict[str, Any]] = None
        if stabilize is not None:
            self._set_stabilize(stabilize, factor=factor, allsdvtol=allsdvtol)

        self.parent_step: Optional[Step] = parent_step
        self.child_steps: List[Step] = []

        if parent_step is not None:
            parent_step.child_steps.append(self)

        self.boundary_conditions: Dict[str, StepStateEntry] = {}
        self.loads: Dict[str, StepStateEntry] = {}
        self.interactions: Dict[str, StepStateEntry] = {}
        # *CONTACT INTERFERENCE of this step (constraint3d/interference.py); OP=NEW sets the flag
        self.contact_interferences: List[Any] = []
        self.removes_contact_interferences: bool = False
        self.predefined_fields: Dict[str, PredefinedField] = {}
        self.step_nsets: Dict[str, List[int]] = {}
        self.step_elsets: Dict[str, List[int]] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.iteration_hooks: Dict[str, IterationHook] = {}
        self.field_output_requests: Dict[str, Any] = {}
        self.history_output_requests: Dict[str, Any] = {}

        # Source deck location and refused procedure tracking (A2)
        self.source_location: Optional[str] = None
        self.procedure_location: Optional[str] = None
        self.refused_procedures: List[Tuple[str, Optional[str], str]] = []
        self._has_explicit_procedure: bool = True

        # Abaqus Solution Controls
        self.control: SolutionControl = SolutionControl()

        # Abaqus Parity: Default Output Requests on creation
        if self.procedure != "INITIAL":
            self._init_default_output_requests()

        # If created from a parent step, propagate active entities from parent
        if parent_step is not None:
            self.propagate_from_parent(parent_step)

    def _set_stabilize(self, val: Any, factor: Optional[float] = None, allsdvtol: Optional[float] = None) -> None:
        """Internal helper to configure viscous stabilization settings dictionary."""
        if isinstance(val, dict):
            self.stabilize = {
                "enabled": bool(val.get("enabled", True)),
                "factor": float(val.get("factor", 0.0002)),
                "allsdvtol": float(val.get("allsdvtol", 0.05)),
            }
        elif isinstance(val, bool):
            if val:
                self.stabilize = {
                    "enabled": True,
                    "factor": float(factor) if factor is not None else 0.0002,
                    "allsdvtol": float(allsdvtol) if allsdvtol is not None else 0.05,
                }
            else:
                self.stabilize = None
        elif isinstance(val, (int, float)):
            self.stabilize = {
                "enabled": True,
                "factor": float(val),
                "allsdvtol": float(allsdvtol) if allsdvtol is not None else 0.05,
            }

    def setValues(self, **kwargs) -> None:
        """Set step parameters and solution controls with Abaqus API parity."""
        if "stabilize" in kwargs:
            self._set_stabilize(kwargs.pop("stabilize"), factor=kwargs.pop("factor", None), allsdvtol=kwargs.pop("allsdvtol", None))
        if "solutionControls" in kwargs:
            val = kwargs.pop("solutionControls")
            if isinstance(val, SolutionControl):
                self.control = val
            elif isinstance(val, str):
                self.control.apply_preset(val)
        if any(k in kwargs for k in ("preset", "adaptiveConvergence", "maxRelaxFactor", "displacementField", "timeIncrementation", "lineSearch")):
            self.control.setValues(**kwargs)
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)

    def record_refused_procedure(
        self,
        label: str,
        location: Optional[str] = None,
        reason: str = "",
        procedure_name: Optional[str] = None,
    ) -> None:
        """Record an unsupported analysis procedure or procedure-changing option on this step."""
        loc_str = str(location) if location is not None else None
        entry = (str(label), loc_str, str(reason))
        if entry not in self.refused_procedures:
            self.refused_procedures.append(entry)
        if loc_str and not self.procedure_location:
            self.procedure_location = loc_str
        if procedure_name:
            self.procedure = str(procedure_name).upper()

    def propagate_from_parent(self, parent: Step) -> None:
        """Propagate active BCs, Loads, and Interactions from parent step as PROPAGATED, and inactive as DEACTIVATED."""
        import copy
        for name, entry in parent.boundary_conditions.items():
            status = EntityStatus.PROPAGATED if entry.is_active() else EntityStatus.DEACTIVATED
            self.boundary_conditions[name] = StepStateEntry(
                entity=copy.copy(entry.entity),
                status=status,
                modified_params=dict(entry.modified_params)
            )

        for name, entry in parent.loads.items():
            status = EntityStatus.PROPAGATED if entry.is_active() else EntityStatus.DEACTIVATED
            self.loads[name] = StepStateEntry(
                entity=copy.copy(entry.entity),
                status=status,
                modified_params=dict(entry.modified_params)
            )

        for name, entry in parent.interactions.items():
            status = EntityStatus.PROPAGATED if entry.is_active() else EntityStatus.DEACTIVATED
            self.interactions[name] = StepStateEntry(
                entity=copy.copy(entry.entity),
                status=status,
                modified_params=dict(entry.modified_params)
            )

    # ─── BOUNDARY CONDITION LIFECYCLE ──────────────────────────────────

    def add_boundary_condition(self, bc: DisplacementBC) -> DisplacementBC:
        """Create and activate a new Boundary Condition in this Step."""
        self.boundary_conditions[bc.name] = StepStateEntry(entity=bc, status=EntityStatus.CREATED)
        return bc

    def deactivate_bc(self, bc_name: str) -> None:
        """Deactivate (turn OFF) a Boundary Condition in this Step."""
        if bc_name in self.boundary_conditions:
            self.boundary_conditions[bc_name].status = EntityStatus.DEACTIVATED

    def modify_bc(self, bc_name: str, **kwargs) -> None:
        """Modify parameters of an existing Boundary Condition in this Step."""
        if bc_name in self.boundary_conditions:
            entry = self.boundary_conditions[bc_name]
            entry.status = EntityStatus.MODIFIED
            entry.modified_params.update(kwargs)
            for k, v in kwargs.items():
                if hasattr(entry.entity, k):
                    setattr(entry.entity, k, v)

    def reactivate_bc(self, bc_name: str) -> None:
        """Re-enable a previously deactivated Boundary Condition in this Step."""
        if bc_name in self.boundary_conditions:
            self.boundary_conditions[bc_name].status = EntityStatus.REACTIVATED

    # ─── LOAD LIFECYCLE ────────────────────────────────────────────────

    def add_load(self, load: Any) -> Any:
        """Create and activate a new Load in this Step."""
        self.loads[load.name] = StepStateEntry(entity=load, status=EntityStatus.CREATED)
        return load

    def deactivate_load(self, load_name: str) -> None:
        """Deactivate a Load in this Step."""
        if load_name in self.loads:
            self.loads[load_name].status = EntityStatus.DEACTIVATED

    def modify_load(self, load_name: str, **kwargs) -> None:
        """Modify parameters of a Load in this Step."""
        if load_name in self.loads:
            entry = self.loads[load_name]
            entry.status = EntityStatus.MODIFIED
            entry.modified_params.update(kwargs)
            for k, v in kwargs.items():
                if hasattr(entry.entity, k):
                    setattr(entry.entity, k, v)

    def reactivate_load(self, load_name: str) -> None:
        """Re-enable a previously deactivated Load in this Step."""
        if load_name in self.loads:
            self.loads[load_name].status = EntityStatus.REACTIVATED

    # ─── INTERACTION LIFECYCLE ─────────────────────────────────────────

    def add_interaction(self, interaction: Any) -> Any:
        """Create and activate a new Interaction (e.g. SurfaceTie) in this Step."""
        self.interactions[interaction.name] = StepStateEntry(entity=interaction, status=EntityStatus.CREATED)
        return interaction

    def deactivate_interaction(self, interaction_name: str) -> None:
        """Deactivate an Interaction in this Step."""
        if interaction_name in self.interactions:
            self.interactions[interaction_name].status = EntityStatus.DEACTIVATED

    def modify_interaction(self, interaction_name: str, **kwargs) -> None:
        """Modify parameters of an Interaction in this Step."""
        if interaction_name in self.interactions:
            entry = self.interactions[interaction_name]
            entry.status = EntityStatus.MODIFIED
            entry.modified_params.update(kwargs)
            for k, v in kwargs.items():
                if hasattr(entry.entity, k):
                    setattr(entry.entity, k, v)

    def reactivate_interaction(self, interaction_name: str) -> None:
        """Re-enable a previously deactivated Interaction in this Step."""
        if interaction_name in self.interactions:
            self.interactions[interaction_name].status = EntityStatus.REACTIVATED

    # ─── PREDEFINED FIELDS (INITIAL STEP ONLY) ─────────────────────────

    def add_predefined_field(self, field: PredefinedField) -> PredefinedField:
        """Add a Predefined Field (Initial Stress, Velocity, SDVs, etc.)."""
        self.predefined_fields[field.name] = field
        return field

    def get_active_bcs(self) -> Dict[str, DisplacementBC]:
        """Return dict of active DisplacementBCs in this step."""
        return {name: entry.entity for name, entry in self.boundary_conditions.items() if entry.is_active()}

    def get_active_loads(self) -> Dict[str, Any]:
        """Return dict of active Loads in this step."""
        return {name: entry.entity for name, entry in self.loads.items() if entry.is_active()}

    def get_active_interactions(self) -> Dict[str, Any]:
        """Return dict of active Interactions in this step."""
        return {name: entry.entity for name, entry in self.interactions.items() if entry.is_active()}

    # ─── OUTPUT REQUESTS (ABAQUS PARITY) ───────────────────────────────

    def _init_default_output_requests(self) -> None:
        """Initialize standard default Abaqus Field and History output requests."""
        from dispsolver.output.requests import FieldOutputRequest, HistoryOutputRequest
        self.field_output_requests["F-Output-1"] = FieldOutputRequest(
            name="F-Output-1",
            create_step_name=self.name,
            variables=["U", "RF", "S", "LE", "PEEQ"],
            frequency=1
        )
        self.history_output_requests["H-Output-1"] = HistoryOutputRequest(
            name="H-Output-1",
            create_step_name=self.name,
            variables=["ALLIE", "ALLSE", "ALLPD", "ALLVD", "ALLKE", "ALLWK", "ETOTAL"],
            frequency=1
        )

    def FieldOutputRequest(
        self,
        name: str = "F-Output-1",
        variables: Optional[Sequence[str]] = None,
        frequency: Optional[int] = 1,
        num_intervals: Optional[int] = None,
        time_interval: Optional[float] = None,
        time_points: Optional[Sequence[float]] = None,
        exact_time_points: bool = True,
        position: str = "INTEGRATION_POINTS",
        region: Optional[str] = None,
        modes: str = "ALL",
        condition: Optional[Any] = None
    ) -> Any:
        """Create or configure a FieldOutputRequest in this Step (Abaqus parity)."""
        from dispsolver.output.requests import FieldOutputRequest
        req = FieldOutputRequest(
            name=str(name),
            create_step_name=self.name,
            variables=list(variables) if variables is not None else ["U", "RF", "S", "LE", "PEEQ"],
            frequency=frequency,
            num_intervals=num_intervals,
            time_interval=time_interval,
            time_points=time_points,
            exact_time_points=exact_time_points,
            position=position,
            region=region,
            modes=modes,
            condition=condition
        )
        self.field_output_requests[str(name)] = req
        return req

    def HistoryOutputRequest(
        self,
        name: str = "H-Output-1",
        variables: Optional[Sequence[str]] = None,
        frequency: Optional[int] = 1,
        num_intervals: Optional[int] = None,
        time_interval: Optional[float] = None,
        region: Optional[str] = None,
        section_name: Optional[str] = None
    ) -> Any:
        """Create or configure a HistoryOutputRequest in this Step (Abaqus parity)."""
        from dispsolver.output.requests import HistoryOutputRequest
        req = HistoryOutputRequest(
            name=str(name),
            create_step_name=self.name,
            variables=list(variables) if variables is not None else ["ALLIE", "ALLSE", "ALLPD", "ALLVD", "ALLWK", "ETOTAL"],
            frequency=frequency,
            num_intervals=num_intervals,
            time_interval=time_interval,
            region=region,
            section_name=section_name
        )
        self.history_output_requests[str(name)] = req
        return req


class InitialStep(Step):
    """Initial Step (t=0) for defining base boundary conditions and PredefinedFields."""

    def __init__(self, name: str = "Initial"):
        super().__init__(name=name, procedure="INITIAL", time_period=0.0, parent_step=None)


def validate_step_procedure(step: Any) -> None:
    """Single validation gate refusing unsupported or missing step analysis procedures.

    Called before lowering a step or creating a solver from a model. Reading
    (.inp -> Model) intentionally succeeds; execution refuses here so unsupported
    procedures never fall back silently to a static solve.
    """
    if step is None:
        return
    step_name = str(getattr(step, "name", "<unknown>"))
    refused = getattr(step, "refused_procedures", None) or []
    if refused:
        parts = []
        for label, loc, reason in refused:
            at = f" at {loc}" if loc else ""
            why = f" ({reason})" if reason else ""
            parts.append(f"{label}{at}{why}")
        raise NotImplementedError(
            f"step {step_name!r}: unsupported analysis procedure "
            + "; ".join(parts)
            + " (supported: *STATIC, *DYNAMIC)"
        )

    proc = str(getattr(step, "procedure", "") or "").strip().upper()
    if isinstance(step, InitialStep) or (proc == "INITIAL" and step_name == "Initial"):
        return

    loc = getattr(step, "procedure_location", None) or getattr(step, "source_location", None)
    at = f" at {loc}" if loc else ""
    if not proc or not getattr(step, "_has_explicit_procedure", True):
        raise NotImplementedError(
            f"step {step_name!r}{at}: missing analysis procedure "
            f"(no supported procedure keyword such as *STATIC or *DYNAMIC was specified)"
        )
    if proc not in SUPPORTED_STEP_PROCEDURES:
        raise NotImplementedError(
            f"step {step_name!r}{at}: unsupported analysis procedure *{proc} "
            f"(supported: *STATIC, *DYNAMIC)"
        )

