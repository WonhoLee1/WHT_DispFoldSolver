"""Top-level Model container for CAE model hierarchy."""

from __future__ import annotations
from typing import Dict, Optional, Any, Union
import warnings
import numpy as np
from dispsolver.model.regions import describe, resolve_node_region, resolve_elem_region
from dispsolver.model.names import CaseInsensitiveDict

from dispsolver.model.part import Part
from dispsolver.model.material import Material
from dispsolver.model.control import SolutionControl
from dispsolver.model.section import Section, SolidSection, ShellSection, CohesiveSection, SectionControls, MaterialOrientation
from dispsolver.model.assembly import Assembly, FlattenedSolverSystem
from dispsolver.model.step import Step, InitialStep, PredefinedField, validate_step_procedure
from dispsolver.model.amplitude import Amplitude, DecayAmplitude, TabularAmplitude, SmoothStepAmplitude, UserFunctionAmplitude
from dispsolver.model.bc import BoundaryCondition, DisplacementBC, VelocityBC, UserFunctionBC
from dispsolver.model.constraint import (
    Constraint,
    RigidBody,
    Tie,
    Coupling,
    KinematicCoupling,
    DistributingCoupling,
    EquationConstraint,
    MPC,
)
from dispsolver.model.load import (
    Load,
    ConcentratedForce,
    Pressure,
    Gravity,
    BodyForce,
)
from dispsolver.model.interaction import (
    ContactProperty,
    ContactPair,
    GeneralContact,
    ContactStd,
    SurfaceToSurfaceContactStd,
    ContactControl,
    ContactStabilization,
    HARD,
    TABULAR,
    EXPONENTIAL,
    LINEAR,
    PENALTY,
    FRICTIONLESS,
    AUTOMATIC,
    DAMPING_COEFFICIENT,
    CRITICAL_DAMPING_FRACTION,
    STIFFNESS_RATIO,
    DEFAULT,
)


class _UnimplementedConstraint:
    """Stands in for a model constraint record that has no solver
    implementation (no assemble(): *MPC records today; *RIGID BODY and *TIE
    are eliminated exactly, see solver/elimination.py).
    The solver can be built and the model inspected, but the first assembly
    raises -- the record used to be skipped silently by the 2D solver and to
    crash with an AttributeError deep in the 3D Newton loop."""

    def __init__(self, record: Any):
        self.record = record
        self.name = getattr(record, "name", type(record).__name__)

    def assemble(self, u):
        raise NotImplementedError(
            f"constraint {self.name!r} of type {type(self.record).__name__} has no solver implementation "
            f"(it cannot be enforced, so the analysis would solve a different model)")


def _solver_constraint(c: Any) -> Any:
    return c if callable(getattr(c, "assemble", None)) else _UnimplementedConstraint(c)


class Model:
    """Top-level CAE Model container corresponding to Abaqus mdb.models['Model-1']."""

    def __init__(self, name: str = "Model-1", dim: int = 3):
        self.name = str(name)
        self.dim = int(dim)
        self.parts: Dict[str, Part] = CaseInsensitiveDict()
        self.materials: Dict[str, Material] = CaseInsensitiveDict()
        self.sections: Dict[str, Section] = CaseInsensitiveDict()
        self.section_controls: Dict[str, SectionControls] = CaseInsensitiveDict()
        self.orientations: Dict[str, MaterialOrientation] = CaseInsensitiveDict()
        # *RESTART: model-level WRITE request and the READ request, set by the reader (restart_kw)
        self.restart_write: Optional[Dict[str, Any]] = None
        self.restart_read: Optional[Dict[str, Any]] = None
        self.transforms: Dict[str, Dict[str, Any]] = CaseInsensitiveDict()
        self.amplitudes: Dict[str, Amplitude] = CaseInsensitiveDict()
        self.constraints: Dict[str, Constraint] = CaseInsensitiveDict()
        self.contact_properties: Dict[str, ContactProperty] = CaseInsensitiveDict()
        self.contact_controls: Dict[str, ContactControl] = CaseInsensitiveDict()
        # *CONTACT CONTROLS without MASTER/SLAVE/CPSET: penetration tolerances for every pair.
        self.default_contact_control: Optional[ContactControl] = None
        self.contact_stabilizations: Dict[str, ContactStabilization] = CaseInsensitiveDict()
        self.analytical_rigid_surfaces: Dict[str, Any] = CaseInsensitiveDict()
        self.interactions: Dict[str, Any] = CaseInsensitiveDict()

        # Abaqus API parity aliases
        self.interactionProperties = self.contact_properties
        self.solution_controls: Dict[str, SolutionControl] = CaseInsensitiveDict()
        self.solutionControls = self.solution_controls

        self.initial_step: InitialStep = InitialStep(name="Initial")
        self.steps: Dict[str, Step] = {"Initial": self.initial_step}
        self.root_assembly: Assembly = Assembly(name="rootAssembly", dim=self.dim)



    def _require_step(self, name: Any) -> Any:
        """Step named `name` (case-insensitive); the initial step for its own name.

        An unknown name raises KeyError -- it used to attach silently to the
        Initial step, i.e. a misspelled createStepName changed the model.
        """
        key = str(name)
        if key in self.steps:
            return self.steps[key]
        folded = key.upper()
        for k, st in self.steps.items():
            if k.upper() == folded:
                return st
        if folded == str(self.initial_step.name).upper():
            return self.initial_step
        raise KeyError(f"Step '{key}' does not exist in model '{self.name}' (defined: {list(self.steps)}).")

    # ─── FACTORY & REGISTRATION METHODS ────────────────────────────────

    def Part(self, name: str, dim: Optional[int] = None) -> Part:
        """Create and register a new Part in this Model."""
        d = dim if dim is not None else self.dim
        p = Part(name=str(name), dim=d)
        self.parts[str(name)] = p
        return p

    def Material(self, name: str, mat_type: str = "ELASTIC") -> Material:
        """Create and register a new Material in this Model."""
        m = Material(name=str(name), mat_type=mat_type)
        self.materials[str(name)] = m
        return m

    def HomogeneousSolidSection(self, name: str, material: str, thickness: float = 1.0,
                                orientation: Optional[str] = None,
                                controls: Optional[Union[str, SectionControls]] = None) -> SolidSection:
        """Create and register a SolidSection in this Model (Abaqus parity)."""
        sec = SolidSection(name=str(name), material_name=str(material), thickness=float(thickness), controls=controls)
        if orientation is not None:
            sec.orientation_name = str(orientation)
            ori = self.orientations.get(str(orientation))
            if ori is not None and ori.frame is not None:
                sec.orientation = np.array(ori.frame, dtype=np.float64)
        self.sections[str(name)] = sec
        return sec

    def Orientation(self, name: str, system: str = "RECTANGULAR",
                    definition: str = "COORDINATES",
                    frame: Optional[np.ndarray] = None,
                    raw_rows: tuple = (),
                    node_ids: tuple = (),
                    local_directions: int = 1) -> MaterialOrientation:
        """Create and register a material orientation (*ORIENTATION in Abaqus)."""
        ori = MaterialOrientation(
            name=str(name), system=str(system).upper(),
            definition=str(definition).upper(),
            frame=np.array(frame, dtype=np.float64) if frame is not None else None,
            raw_rows=tuple(raw_rows), node_ids=tuple(node_ids),
            local_directions=int(local_directions))
        self.orientations[str(name)] = ori
        for sec in self.sections.values():
            if getattr(sec, "orientation_name", None) == str(name) and ori.frame is not None:
                sec.orientation = np.array(ori.frame, dtype=np.float64)
        return ori

    def Transform(self, name: str, nset: str, transform_type: str = "R",
                  points: tuple = ()) -> Dict[str, Any]:
        """Create and register a nodal transform (*TRANSFORM in Abaqus)."""
        spec = {"name": str(name), "nset": str(nset),
                "type": str(transform_type).upper(),
                "points": tuple(tuple(float(v) for v in row) for row in points)}
        self.transforms[str(name)] = spec
        return spec

    def SectionControls(
        self,
        name: str,
        distortion_control: bool = True,
        length_ratio: float = 0.1,
        hourglass_control: str = "DEFAULT",
        viscous_damping: float = 0.0,
        anti_inversion_barrier: bool = True,
        min_det_f: float = 0.02,
        **kwargs
    ) -> SectionControls:
        """Create and register a SectionControls definition in this Model (*SECTION CONTROLS in Abaqus)."""
        if "distortionControl" in kwargs:
            distortion_control = (kwargs["distortionControl"] in [True, "ON", "YES", 1])
        if "lengthRatio" in kwargs:
            length_ratio = float(kwargs["lengthRatio"])
        if "hourglassControl" in kwargs:
            hourglass_control = str(kwargs["hourglassControl"])
        if "viscousDamping" in kwargs:
            viscous_damping = float(kwargs["viscousDamping"])
        if "antiInversionBarrier" in kwargs:
            anti_inversion_barrier = (kwargs["antiInversionBarrier"] in [True, "ON", "YES", 1])
        if "minDetF" in kwargs:
            min_det_f = float(kwargs["minDetF"])

        ctrl = SectionControls(
            name=str(name),
            distortion_control=distortion_control,
            length_ratio=length_ratio,
            hourglass_control=hourglass_control,
            viscous_damping=viscous_damping,
            anti_inversion_barrier=anti_inversion_barrier,
            min_det_f=min_det_f
        )
        self.section_controls[str(name)] = ctrl
        return ctrl

    def SolidSection(
        self,
        name: str,
        material: str,
        thickness: float = 1.0,
        controls: Optional[Union[str, SectionControls]] = None
    ) -> SolidSection:
        """Create and register a SolidSection in this Model."""
        sec = SolidSection(
            name=str(name),
            material_name=str(material),
            thickness=float(thickness),
            controls=controls
        )
        self.sections[str(name)] = sec
        return sec

    def ShellSection(self, name: str, material: str, thickness: float = 1.0, num_int_pts: int = 5) -> ShellSection:
        """Create and register a ShellSection in this Model."""
        sec = ShellSection(
            name=str(name),
            material_name=str(material),
            thickness=float(thickness),
            num_int_pts=int(num_int_pts)
        )
        self.sections[str(name)] = sec
        return sec

    def CohesiveSection(
        self,
        name: str,
        material: str,
        response: str = "TRACTION SEPARATION",
        initial_thickness: float = 1.0,
        out_of_plane_thickness: float = 1.0,
        controls: Optional[Union[str, SectionControls]] = None
    ) -> CohesiveSection:
        """Create and register a CohesiveSection in this Model (*COHESIVE SECTION in Abaqus)."""
        sec = CohesiveSection(
            name=str(name),
            material_name=str(material),
            response=str(response),
            initial_thickness=float(initial_thickness),
            out_of_plane_thickness=float(out_of_plane_thickness),
            controls=controls
        )
        self.sections[str(name)] = sec
        return sec

    def Step(
        self,
        name: str,
        previous: Optional[Union[str, Step]] = "Initial",
        procedure: str = "STATIC",
        time_period: float = 1.0,
        dt_init: float = 0.02,
        dt_min: float = 1e-5,
        dt_max: float = 0.05,
        parent_step: Optional[Step] = None,
        **kwargs
    ) -> Step:
        """Create and register an analysis Step in this Model, inheriting from previous step."""
        parent = parent_step
        if parent is None:
            if isinstance(previous, Step):
                parent = previous
            elif isinstance(previous, str):
                parent = self._require_step(previous)
            else:
                parent = self.initial_step

        st = Step(
            name=str(name),
            procedure=procedure,
            time_period=time_period,
            parent_step=parent,
            dt_init=dt_init,
            dt_min=dt_min,
            dt_max=dt_max,
            **kwargs
        )
        st.parent_model = self      # resolves amplitude names when the step is solved directly
        self.steps[str(name)] = st
        return st

    def create_step_branch(
        self,
        branch_name: str,
        parent_step_name: str,
        procedure: str = "STATIC",
        time_period: float = 1.0,
        dt_init: float = 0.02,
        dt_min: float = 1e-5,
        dt_max: float = 0.05
    ) -> Step:
        """Create an explicit branch Step off parent_step_name for scenario testing."""
        return self.Step(
            name=branch_name,
            previous=parent_step_name,
            procedure=procedure,
            time_period=time_period,
            dt_init=dt_init,
            dt_min=dt_min,
            dt_max=dt_max
        )

    def StaticStep(
        self,
        name: str,
        previous: Optional[Union[str, Step]] = "Initial",
        time_period: float = 1.0,
        dt_init: float = 0.02,
        dt_min: float = 1e-5,
        dt_max: float = 0.05,
        **kwargs
    ) -> Step:
        """Create and register a StaticStep in this Model (Abaqus Python API parity)."""
        return self.Step(
            name=name,
            previous=previous,
            procedure="STATIC",
            time_period=time_period,
            dt_init=dt_init,
            dt_min=dt_min,
            dt_max=dt_max,
            **kwargs
        )

    def SolutionControl(
        self,
        name: str,
        preset: str = "STANDARD",
        **kwargs
    ) -> SolutionControl:
        """Create and register a SolutionControl in this Model (Abaqus Python API parity)."""
        ctrl = SolutionControl(name=str(name), preset=preset, **kwargs)
        self.solution_controls[str(name)] = ctrl
        return ctrl

    def PredefinedField(self, name: str, field_type: str, region: str, values: Any) -> PredefinedField:
        """Create and assign a Predefined Field (Initial Stress, Velocity, SDVs) to InitialStep."""
        pf = PredefinedField(name=str(name), field_type=field_type, region=str(region), values=values)
        self.initial_step.add_predefined_field(pf)
        return pf

    def Amplitude(self, name: str, data: Optional[list] = None, smooth: bool = True) -> Amplitude:
        """Create and register a SmoothStep/Tabular Amplitude in this Model."""
        if smooth:
            amp = SmoothStepAmplitude(name=str(name), data=data if data is not None else [])
        else:
            amp = TabularAmplitude(name=str(name), data=data if data is not None else [])
        self.amplitudes[str(name)] = amp
        return amp

    def TabularAmplitude(self, name: str, data: List[Tuple[float, float]]) -> TabularAmplitude:
        """Create and register a TabularAmplitude (*AMPLITUDE, TYPE=TABULAR)."""
        amp = TabularAmplitude(name=str(name), data=data)
        self.amplitudes[str(name)] = amp
        return amp

    def DecayAmplitude(self, name: str, a0: float, a: float, t0: float, td: float) -> DecayAmplitude:
        """Create and register a DecayAmplitude (*AMPLITUDE, DEFINITION=DECAY)."""
        amp = DecayAmplitude(name=str(name), a0=float(a0), a=float(a), t0=float(t0), td=float(td))
        self.amplitudes[str(name)] = amp
        return amp

    def SmoothStepAmplitude(self, name: str, data: List[Tuple[float, float]]) -> SmoothStepAmplitude:
        """Create and register a SmoothStepAmplitude (*AMPLITUDE, TYPE=SMOOTH STEP)."""
        amp = SmoothStepAmplitude(name=str(name), data=data)
        self.amplitudes[str(name)] = amp
        return amp

    def UserFunctionAmplitude(
        self,
        name: str,
        py_func: Optional[Callable[[float, float, float], float]] = None,
        numba_func: Optional[Any] = None
    ) -> UserFunctionAmplitude:
        """Create and register a UserFunctionAmplitude with Python or Numba @njit kernel."""
        amp = UserFunctionAmplitude(name=str(name), py_func=py_func, numba_func=numba_func)
        self.amplitudes[str(name)] = amp
        return amp

    def DisplacementBC(
        self,
        name: str,
        createStepName: str,
        region: str,
        u1: Optional[float] = None,
        u2: Optional[float] = None,
        u3: Optional[float] = None,
        ur1: Optional[float] = None,
        ur2: Optional[float] = None,
        ur3: Optional[float] = None,
        amplitude: Optional[Union[str, Amplitude]] = None,
        named_type: Optional[str] = None,
    ) -> DisplacementBC:
        """Create and assign a DisplacementBC to a Step."""
        amp_name = amplitude.name if hasattr(amplitude, "name") else amplitude
        bc = DisplacementBC(
            name=str(name),
            region=str(region),
            u1=u1,
            u2=u2,
            u3=u3,
            ur1=ur1,
            ur2=ur2,
            ur3=ur3,
            amplitude=amp_name,
            named_type=named_type,
        )
        step = self._require_step(createStepName)
        step.add_boundary_condition(bc)
        return bc

    def UserFunctionBC(
        self,
        name: str,
        createStepName: str,
        region: str,
        py_func: Optional[Callable[[np.ndarray, float, float], Any]] = None,
        numba_func: Optional[Any] = None
    ) -> UserFunctionBC:
        """Create and assign a UserFunctionBC with Python or Numba @njit kernel to a Step."""
        bc = UserFunctionBC(
            name=str(name),
            region=str(region),
            py_func=py_func,
            numba_func=numba_func
        )
        step = self._require_step(createStepName)
        step.add_boundary_condition(bc)
        return bc

    def FieldOutputRequest(
        self,
        name: str,
        createStepName: str,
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
        """Create and assign a FieldOutputRequest to a Step (*OUTPUT, FIELD in Abaqus)."""
        step = self.steps.get(str(createStepName), None)
        if step is None:
            raise KeyError(f"Step '{createStepName}' does not exist in model '{self.name}'.")
        return step.FieldOutputRequest(
            name=name,
            variables=variables,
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

    def HistoryOutputRequest(
        self,
        name: str,
        createStepName: str,
        variables: Optional[Sequence[str]] = None,
        frequency: Optional[int] = 1,
        num_intervals: Optional[int] = None,
        time_interval: Optional[float] = None,
        region: Optional[str] = None,
        section_name: Optional[str] = None
    ) -> Any:
        """Create and assign a HistoryOutputRequest to a Step (*OUTPUT, HISTORY in Abaqus)."""
        step = self.steps.get(str(createStepName), None)
        if step is None:
            raise KeyError(f"Step '{createStepName}' does not exist in model '{self.name}'.")
        return step.HistoryOutputRequest(
            name=name,
            variables=variables,
            frequency=frequency,
            num_intervals=num_intervals,
            time_interval=time_interval,
            region=region,
            section_name=section_name
        )

    def Sensor(
        self,
        name: str,
        entity_type: str = "node",
        entity_id: Any = None,
        variable: str = "U",
        comp: str = "MAG"
    ) -> Sensor:
        """Create and return a Sensor instance."""
        from dispsolver.model.sensor import Sensor
        return Sensor(
            name=str(name),
            entity_type=entity_type,
            entity_id=entity_id,
            variable=variable,
            comp=comp
        )

    def IterationHook(
        self,
        name: str,
        callback: Callable[[int, float, Any, Dict[str, float]], Any]
    ) -> IterationHook:
        """Create and return an IterationHook instance."""
        from dispsolver.model.sensor import IterationHook
        return IterationHook(name=str(name), callback=callback)

    # ─── CONSTRAINT FACTORY METHODS ────────────────────────────────────

    def RigidBody(
        self,
        name: str,
        refPoint: Any = None,
        tieNset: Optional[Any] = None,
        pinNset: Optional[Any] = None,
        elset: Optional[Any] = None,
        **kwargs
    ) -> RigidBody:
        """Create and register a RigidBody constraint (*RIGID BODY in Abaqus).

        The slaves are eliminated exactly (u_s = u_RP + (R - I)(X_s - X_RP)). Options that would change
        the model are refused, not ignored: ISOTHERMAL, POSITION=CENTER OF MASS; unknown keywords raise TypeError.
        """
        known = {"ref_point", "tie_nodes", "pin_nodes", "body_elements", "is_analytic", "isothermal", "position"}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"RigidBody() got unexpected keyword argument(s) {unknown}")
        if kwargs.get("isothermal"):
            raise NotImplementedError(f"*RIGID BODY {name}: ISOTHERMAL is not implemented (thermal DOFs of a rigid body)")
        position = kwargs.get("position")
        if position is not None and str(position).upper().replace("_", " ").strip() not in ("INPUT", ""):
            raise NotImplementedError(
                f"*RIGID BODY {name}: POSITION={position} is not implemented (the reference point stays where it is given; "
                f"only POSITION=INPUT)")
        rp = refPoint if refPoint is not None else kwargs.get("ref_point")
        tn = tieNset if tieNset is not None else kwargs.get("tie_nodes")
        pn = pinNset if pinNset is not None else kwargs.get("pin_nodes")
        be = elset if elset is not None else kwargs.get("body_elements")
        
        rb = RigidBody(
            name=str(name),
            ref_point=rp,
            tie_nodes=tn,
            pin_nodes=pn,
            body_elements=be,
            is_analytic=bool(kwargs.get("is_analytic", False))
        )
        self.constraints[str(name)] = rb
        return rb

    def Tie(
        self,
        name: str,
        master: Any,
        slave: Any,
        positionTolerance: Optional[float] = None,
        adjust: bool = True,
        tieRotations: bool = True,
        tiedNset: Optional[str] = None,
        **kwargs
    ) -> Tie:
        """Create and register a Tie constraint (*TIE in Abaqus). Omitted options take the Abaqus default."""
        unknown = sorted(set(kwargs) - {"position_tolerance", "tie_rotations", "tied_nset", "constraint_enforcement"})
        if unknown:
            raise TypeError(f"Tie() got unexpected keyword argument(s) {unknown}")
        pos_tol = positionTolerance if positionTolerance is not None else kwargs.get("position_tolerance")
        tie_rot = kwargs.get("tie_rotations", tieRotations)

        tie = Tie(
            name=str(name),
            master=master,
            slave=slave,
            position_tolerance=pos_tol,
            adjust=bool(adjust),
            tie_rotations=bool(tie_rot),
            tied_nset=tiedNset if tiedNset is not None else kwargs.get("tied_nset"),
            constraint_enforcement=str(kwargs.get("constraint_enforcement", "SURFACE_TO_SURFACE"))
        )
        self.constraints[str(name)] = tie
        return tie

    def Coupling(
        self,
        name: str,
        refPoint: Any = None,
        surface: Any = None,
        couplingType: str = "KINEMATIC",
        influenceRadius: Optional[float] = None,
        u1: bool = True,
        u2: bool = True,
        u3: bool = True,
        ur1: bool = True,
        ur2: bool = True,
        ur3: bool = True,
        weightingMethod: str = "UNIFORM",
        **kwargs
    ) -> Coupling:
        """Create and register a Coupling constraint (*COUPLING in Abaqus)."""
        rp = refPoint if refPoint is not None else kwargs.get("ref_point")
        surf = surface if surface is not None else kwargs.get("surface")
        c_type = couplingType if "couplingType" in kwargs or couplingType != "KINEMATIC" else kwargs.get("coupling_type", "KINEMATIC")
        
        w_method = kwargs.get("weighting_method", weightingMethod)
        c = Coupling(
            name=str(name),
            ref_point=rp,
            surface=surf,
            coupling_type=str(c_type).upper(),
            influence_radius=influenceRadius if influenceRadius is not None else kwargs.get("influence_radius"),
            u1=bool(u1), u2=bool(u2), u3=bool(u3),
            ur1=bool(ur1), ur2=bool(ur2), ur3=bool(ur3),
            weighting_method=str(w_method).upper()
        )
        self.constraints[str(name)] = c
        return c

    def KinematicCoupling(self, name: str, refPoint: Any = None, surface: Any = None, **kwargs) -> KinematicCoupling:
        """Create and register a KinematicCoupling constraint (RBE2)."""
        kwargs["coupling_type"] = "KINEMATIC"
        c = self.Coupling(name=name, refPoint=refPoint, surface=surface, **kwargs)
        kc = KinematicCoupling(
            name=c.name, ref_point=c.ref_point, surface=c.surface,
            influence_radius=c.influence_radius, u1=c.u1, u2=c.u2, u3=c.u3,
            ur1=c.ur1, ur2=c.ur2, ur3=c.ur3, weighting_method=c.weighting_method
        )
        self.constraints[str(name)] = kc
        return kc

    def DistributingCoupling(self, name: str, refPoint: Any = None, surface: Any = None, **kwargs) -> DistributingCoupling:
        """Create and register a DistributingCoupling constraint (RBE3)."""
        kwargs["coupling_type"] = "DISTRIBUTING"
        c = self.Coupling(name=name, refPoint=refPoint, surface=surface, **kwargs)
        dc = DistributingCoupling(
            name=c.name, ref_point=c.ref_point, surface=c.surface,
            influence_radius=c.influence_radius, u1=c.u1, u2=c.u2, u3=c.u3,
            ur1=c.ur1, ur2=c.ur2, ur3=c.ur3, weighting_method=c.weighting_method
        )
        self.constraints[str(name)] = dc
        return dc

    def MPC(
        self,
        name: str,
        mpcType: str = "PIN",
        firstPoint: Any = None,
        secondPoint: Optional[Any] = None,
        **kwargs
    ) -> MPC:
        """Create and register a Multi-Point Constraint (*MPC in Abaqus)."""
        m_type = mpcType if "mpcType" in kwargs or mpcType != "PIN" else kwargs.get("mpc_type", "PIN")
        fp = firstPoint if firstPoint is not None else kwargs.get("first_point")
        sp = secondPoint if secondPoint is not None else kwargs.get("second_point")
        
        mpc = MPC(
            name=str(name),
            mpc_type=str(m_type).upper(),
            first_point=fp,
            second_point=sp,
            dofs=kwargs.get("dofs"),
            coefficients=kwargs.get("coefficients"),
            constant=float(kwargs.get("constant", 0.0))
        )
        self.constraints[str(name)] = mpc
        return mpc

    def Equation(
        self,
        name: str,
        terms: Any = None,
        constant: float = 0.0,
        penalty_stiffness: float = 1e6,
        pair_index: Optional[int] = None,
    ) -> EquationConstraint:
        """Create and register a linear equation constraint (*EQUATION in Abaqus)."""
        eq = EquationConstraint(
            name=str(name),
            terms=[(t[0], int(t[1]), float(t[2])) for t in (terms or [])],
            constant=float(constant),
            penalty_stiffness=float(penalty_stiffness),
            pair_index=pair_index,
        )
        self.constraints[str(name)] = eq
        return eq

    # ─── INTERACTION & CONTACT FACTORY METHODS ─────────────────────────

    def ContactProperty(
        self,
        name: str,
        normal_behavior: str = "HARD",
        friction: Optional[float] = None,
        softness_scale: float = 1.0,
        allowable_penetration: Optional[float] = None,
        **kwargs
    ) -> ContactProperty:
        """Create and register a ContactProperty (*SURFACE INTERACTION in Abaqus)."""
        prop = ContactProperty(
            name=str(name),
            normal_behavior=str(normal_behavior).upper(),
            friction=friction,
            softness_scale=softness_scale,
            allowable_penetration=allowable_penetration,
            **kwargs
        )
        self.contact_properties[str(name)] = prop
        return prop

    def ContactControl(
        self,
        name: str,
        stabilize: Optional[Union[str, float]] = "AUTOMATIC",
        factor: float = 1.0,
        dampingCoefficient: Optional[float] = None,
        damping_coefficient: Optional[float] = None,
        tangentFraction: float = 0.0,
        tangent_fraction: float = 0.0,
        rampDownFactor: float = 0.0,
        ramp_down_factor: float = 0.0,
        clearance: Optional[float] = None,
        **kwargs
    ) -> ContactControl:
        """Create and register a ContactControl (*CONTACT CONTROLS, STABILIZE in Abaqus)."""
        ctrl = ContactControl(
            name=str(name),
            stabilize=stabilize,
            factor=factor,
            dampingCoefficient=dampingCoefficient,
            damping_coefficient=damping_coefficient,
            tangentFraction=tangentFraction,
            tangent_fraction=tangent_fraction,
            rampDownFactor=rampDownFactor,
            ramp_down_factor=ramp_down_factor,
            clearance=clearance,
            **kwargs
        )
        self.contact_controls[str(name)] = ctrl
        return ctrl

    def ContactStabilization(
        self,
        name: str,
        definition: str = "AUTOMATIC",
        dampingFactor: float = 1.0,
        factor: float = 1.0,
        dampingCoefficient: Optional[float] = None,
        damping_coefficient: Optional[float] = None,
        tangentFraction: float = 0.0,
        tangent_fraction: float = 0.0,
        rampDownFactor: float = 0.0,
        ramp_down_factor: float = 0.0,
        clearance: Optional[float] = None,
        **kwargs
    ) -> ContactStabilization:
        """Create and register a ContactStabilization (*CONTACT STABILIZATION in Abaqus)."""
        stab = ContactStabilization(
            name=str(name),
            definition=definition,
            dampingFactor=dampingFactor,
            factor=factor,
            dampingCoefficient=dampingCoefficient,
            damping_coefficient=damping_coefficient,
            tangentFraction=tangentFraction,
            tangent_fraction=tangent_fraction,
            rampDownFactor=rampDownFactor,
            ramp_down_factor=ramp_down_factor,
            clearance=clearance,
            **kwargs
        )
        self.contact_stabilizations[str(name)] = stab
        return stab

    def ContactStd(
        self,
        name: str,
        createStepName: str = "Initial",
        useAllExterior: bool = True,
        includedPairs: Optional[List[Tuple[Any, Any]]] = None,
        excludedPairs: Optional[List[Tuple[Any, Any]]] = None,
        interactionProperty: Optional[Union[str, ContactProperty]] = None,
        contactControls: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        contactStabilization: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        **kwargs
    ) -> GeneralContact:
        """Create and register a General Contact interaction (*CONTACT, GENERAL in Abaqus).

        Parameters
        ----------
        name : str
            Interaction name.
        createStepName : str
            Step in which this contact is activated (defaults to "Initial").
        useAllExterior : bool
            If True, automatically includes all exterior surface faces of the model.
        includedPairs : Optional[List[Tuple[Any, Any]]]
            Explicit surface/part pairs to include.
        excludedPairs : Optional[List[Tuple[Any, Any]]]
            Explicit surface/part pairs to exclude.
        interactionProperty : Optional[Union[str, ContactProperty]]
            Contact property definition.
        contactControls : Optional[Union[str, ContactControl, ContactStabilization]]
            Contact controls definition (*CONTACT CONTROLS).
        contactStabilization : Optional[Union[str, ContactControl, ContactStabilization]]
            Contact stabilization configuration (*CONTACT STABILIZATION).
        """
        prop = interactionProperty
        if isinstance(prop, str):
            prop = self.contact_properties.get(prop, None)   # forward references are legal in a deck; build_runtime_constraint resolves *_ref or raises

        ctrl = contactControls if contactControls is not None else kwargs.get("contact_controls")
        if ctrl is None:
            ctrl = contactStabilization if contactStabilization is not None else kwargs.get("contact_stabilization")
        if isinstance(ctrl, str):
            if ctrl in self.contact_controls:
                ctrl = self.contact_controls[ctrl]
            elif ctrl in self.contact_stabilizations:
                ctrl = self.contact_stabilizations[ctrl]

        gc = GeneralContact(
            name=str(name),
            create_step_name=str(createStepName),
            use_all_exterior=bool(useAllExterior),
            included_pairs=includedPairs,
            excluded_pairs=excludedPairs,
            interaction_property=prop,
            contact_controls=ctrl,
            contact_enforcement=str(kwargs.get("contact_enforcement", kwargs.get("contactEnforcement", "PENALTY"))).upper(),
            normal_behavior=str(kwargs.get("normal_behavior", kwargs.get("normalBehavior", "HARD"))).upper(),
            gamma=float(kwargs.get("gamma", kwargs.get("penalty_stiffness", 1.0e8))),
            skin=float(kwargs.get("skin", 0.05)),
        )
        # the unresolved reference as written: the BIND pass (model/bind.py) checks it
        gc.interaction_property_ref = interactionProperty if isinstance(interactionProperty, str) else None
        self.interactions[str(name)] = gc
        step = self._require_step(createStepName)
        step.add_interaction(gc)
        return gc

    def SurfaceToSurfaceContactStd(
        self,
        name: str,
        createStepName: str = "Initial",
        main: Any = None,
        secondary: Any = None,
        interactionProperty: Optional[Union[str, ContactProperty]] = None,
        sliding: str = "FINITE",
        **kwargs
    ) -> ContactPair:
        """Create and register a Surface-to-Surface Contact Pair (*CONTACT PAIR in Abaqus)."""
        prop = interactionProperty
        if isinstance(prop, str):
            prop = self.contact_properties.get(prop, None)   # forward references are legal in a deck; build_runtime_constraint resolves *_ref or raises
        elif prop is None:
            prop = ContactProperty(name=f"{name}_Prop", normal_behavior="HARD")

        cp = ContactPair(
            name=str(name),
            interaction_property=prop,
            main=main if main is not None else kwargs.get("master"),
            secondary=secondary if secondary is not None else kwargs.get("slave"),
            sliding=str(sliding).upper(),
            constraint_enforcement=str(kwargs.get("constraint_enforcement", kwargs.get("constraintEnforcement", "PENALTY"))).upper(),
            adjust=bool(kwargs.get("adjust", True)),
            discretization=kwargs.get("discretizationMethod", kwargs.get("discretization", "NODE_TO_SURFACE")),
            contact_controls=kwargs.get("contactControls", kwargs.get("contact_controls")),
        )
        # the unresolved reference as written: the BIND pass (model/bind.py) checks it
        cp.interaction_property_ref = interactionProperty if isinstance(interactionProperty, str) else None
        self.interactions[str(name)] = cp
        step = self._require_step(createStepName)
        step.add_interaction(cp)
        return cp

    # Abaqus API parity aliases
    ContactPair = SurfaceToSurfaceContactStd
    GeneralContact = ContactStd

    # ─── LOAD FACTORY METHODS ──────────────────────────────────────────


    def ConcentratedForce(
        self,
        name: str,
        createStepName: str = "Initial",
        region: Any = "",
        cf1: Optional[float] = None,
        cf2: Optional[float] = None,
        cf3: Optional[float] = None,
        cm1: Optional[float] = None,
        cm2: Optional[float] = None,
        cm3: Optional[float] = None,
        amplitude: Optional[Union[str, Amplitude]] = None,
        **kwargs
    ) -> ConcentratedForce:
        """Create and assign a ConcentratedForce to a Step (*CLOAD in Abaqus)."""
        amp_name = amplitude.name if hasattr(amplitude, "name") else amplitude
        load = ConcentratedForce(
            name=str(name),
            create_step_name=str(createStepName),
            region=str(region) if isinstance(region, str) else region,
            cf1=cf1, cf2=cf2, cf3=cf3,
            cm1=cm1, cm2=cm2, cm3=cm3,
            amplitude=amp_name
        )
        step = self._require_step(createStepName)
        step.add_load(load)
        return load

    def Pressure(
        self,
        name: str,
        createStepName: str = "Initial",
        region: Any = "",
        magnitude: float = 0.0,
        amplitude: Optional[Union[str, Amplitude]] = None,
        distribution: str = "UNIFORM",
        **kwargs
    ) -> Pressure:
        """Create and assign a surface Pressure load to a Step (*PRESSURE in Abaqus)."""
        amp_name = amplitude.name if hasattr(amplitude, "name") else amplitude
        load = Pressure(
            name=str(name),
            create_step_name=str(createStepName),
            region=str(region) if isinstance(region, str) else region,
            magnitude=float(magnitude),
            amplitude=amp_name,
            distribution=str(distribution).upper(),
            face=kwargs.get("face", "P1")
        )
        step = self._require_step(createStepName)
        step.add_load(load)
        return load

    def Gravity(
        self,
        name: str,
        createStepName: str = "Initial",
        comp1: float = 0.0,
        comp2: float = 0.0,
        comp3: float = 0.0,
        amplitude: Optional[Union[str, Amplitude]] = None,
        region: Optional[Any] = None,
        **kwargs
    ) -> Gravity:
        """Create and assign a Gravity body force load to a Step (*DLOAD, GRAV in Abaqus)."""
        amp_name = amplitude.name if hasattr(amplitude, "name") else amplitude
        load = Gravity(
            name=str(name),
            create_step_name=str(createStepName),
            comp1=float(comp1),
            comp2=float(comp2),
            comp3=float(comp3),
            amplitude=amp_name,
            region=region
        )
        step = self._require_step(createStepName)
        step.add_load(load)
        return load

    def BodyForce(
        self,
        name: str,
        createStepName: str = "Initial",
        region: Optional[Any] = None,
        b1: float = 0.0,
        b2: float = 0.0,
        b3: float = 0.0,
        amplitude: Optional[Union[str, Amplitude]] = None,
        **kwargs
    ) -> BodyForce:
        """Create and assign a volumetric BodyForce load to a Step."""
        amp_name = amplitude.name if hasattr(amplitude, "name") else amplitude
        load = BodyForce(
            name=str(name),
            create_step_name=str(createStepName),
            region=region,
            b1=float(b1), b2=float(b2), b3=float(b3),
            amplitude=amp_name
        )
        step = self._require_step(createStepName)
        step.add_load(load)
        return load

    def add_part(self, part: Part) -> Part:
        self.parts[part.name] = part
        return part

    def add_material(self, material: Material) -> Material:
        self.materials[material.name] = material
        return material

    def add_section(self, section: Section) -> Section:
        self.sections[section.name] = section
        return section

    def add_step(self, step: Step) -> Step:
        self.steps[step.name] = step
        return step

    # ─── SOLVER INTEGRATION ENGINE ──────────────────────────────────────

    def build_solver_system(self, *, solver_dim: Optional[int] = None) -> FlattenedSolverSystem:
        """Flatten root assembly into global solver structures."""
        return self.root_assembly.build_solver_system(self, solver_dim=solver_dim)

    def create_solver(self, step_name: Optional[str] = None, notices: Optional[list] = None, dim: Optional[int] = None,
                      nlgeom: Optional[bool] = None):
        """Create and configure a production DynamicSolver instance, auto-detecting 2D vs 3D.

        nlgeom: geometric nonlinearity the solver starts with. None takes it from ``step_name``, or True
        without a step. It selects the element kernels, and with them which materials are refused."""
        self._refuse_unwired_temperature(check_expansion=False)    # create_solver2d/3d check it
        if dim == 3:
            return self.create_solver3d(step_name=step_name, notices=notices, nlgeom=nlgeom)
        elif dim == 2:
            return self.create_solver2d(step_name=step_name, notices=notices, nlgeom=nlgeom)

        sys = self.build_solver_system()
        is_3d = False
        if sys.coords.shape[1] == 3:
            is_3d = True
        else:
            for part in self.parts.values():
                for elem in part.elements.values():
                    etype = getattr(elem, "elem_type", "")
                    if etype.startswith("C3D") or etype.startswith("S9") or etype.startswith("S8") or etype.startswith("S4") or etype.startswith("M3D"):
                        is_3d = True
                        break
                if is_3d:
                    break

        if is_3d:
            return self.create_solver3d(step_name=step_name, notices=notices, nlgeom=nlgeom)
        else:
            return self.create_solver2d(step_name=step_name, notices=notices, nlgeom=nlgeom)

    def _note(self, notices, msg):
        warnings.warn(msg)
        if notices is not None:
            notices.append(msg)

    def _get_nset_indices(self, sys, name: str) -> np.ndarray:
        """Node indices of a region (dispsolver.model.regions; raises if unresolved)."""
        return resolve_node_region(sys, name)

    def _get_elset_indices(self, sys, name: str) -> np.ndarray:
        """Element indices of a region (dispsolver.model.regions; raises if unresolved)."""
        return resolve_elem_region(sys, name)

    def _refuse_unwired_temperature(self, check_expansion: bool = True) -> None:
        """*TEMPERATURE / *INITIAL CONDITIONS, TYPE=TEMPERATURE reach the model
        as predefined fields, but nothing passes them to the solver
        (DynamicSolver3D.set_temperature exists and is never called from a
        deck). With an *EXPANSION material that silently drops the thermal
        strain, so refuse it until the wiring exists (keyword audit 2026-10-04)."""
        temps = [pf for st in self.steps.values() for pf in getattr(st, "predefined_fields", {}).values()
                 if str(getattr(pf, "field_type", "")).upper() == "TEMPERATURE"]
        def table(m, key):          # temperature-dependent rows (value, value, T), () when constant in T
            rows = (getattr(m, "extra_params", None) or {}).get(key) or ()
            return rows if len({row[2] for row in rows}) > 1 else ()
        hardening = [n for n, m in self.materials.items() if table(m, "temp_plastic_table")]
        if hardening:               # wrong at any temperature: the rows are read as one curve
            raise NotImplementedError(
                f"material(s) {hardening[:4]}: temperature-dependent *PLASTIC is not represented, rows of "
                f"different temperatures would form one hardening curve")
        elastic = {n: table(m, "temp_elastic_table") for n, m in self.materials.items()}
        # without a temperature field Abaqus reads the table at 0, the first row unless it starts below 0
        ignored = [n for n, rows in elastic.items() if rows and (temps or rows[0][2] < 0.0)]
        if ignored:
            raise NotImplementedError(
                f"material(s) {ignored[:4]}: temperature-dependent elasticity, but no temperature is passed "
                f"to the solver from the model, so the first table row would be used")
        if not temps:
            return
        def johnson_cook_thermal(m):        # *DAMAGE INITIATION, CRITERION=JOHNSON COOK with d5 != 0
            di = (getattr(m, "extra_params", None) or {}).get("damage_init") or {}
            return di.get("type") == 2 and len(di.get("p", ())) > 4 and di["p"][4] != 0.0
        thermal = [n for n, m in self.materials.items() if johnson_cook_thermal(m)]
        if thermal:
            raise NotImplementedError(
                f"material(s) {thermal[:4]}: the Johnson-Cook damage temperature term (d5) is set, but no "
                f"temperature is passed to the solver from the model")
        expanding = [n for n, m in self.materials.items() if getattr(m, "expansion", None)]
        if expanding and check_expansion:
            raise NotImplementedError(
                f"temperature field(s) {[pf.name for pf in temps][:4]} with *EXPANSION in material(s) "
                f"{expanding[:4]}: deck temperatures are not passed to the solver, so the thermal strain "
                f"would be silently dropped")

    # kernels that subtract the thermal strain at the material point or take sigma_th as initial stress (P5-1a)
    from dispsolver.model.element_catalog import (
        THERMAL_STRAIN_KERNELS_3D as _THERMAL_3D,
        THERMAL_STRAIN_KERNELS_2D as _THERMAL_2D,
    )
    THERMAL_STRAIN_KERNELS_3D = _THERMAL_3D
    THERMAL_STRAIN_KERNELS_2D = _THERMAL_2D

    def _refuse_unrepresented_thermal_strain(self, solver: Any) -> None:
        """A temperature field with *EXPANSION on an element whose kernel does not take the thermal
        strain would drop it silently: refuse (P5-1a, R5)."""
        temps = [pf for st in self.steps.values() for pf in getattr(st, "predefined_fields", {}).values()
                 if str(getattr(pf, "field_type", "")).upper() == "TEMPERATURE"]
        if not temps:
            return
        from dispsolver.mesh3d import Mesh3D
        from dispsolver.model.element_catalog import KERNELS as _CATALOG_KERNELS
        is_3d = isinstance(getattr(solver, "mesh", None), Mesh3D)
        dim = 3 if is_3d else 2
        supported = self.THERMAL_STRAIN_KERNELS_3D if is_3d else self.THERMAL_STRAIN_KERNELS_2D
        alpha = solver._element_expansion()
        row_kernel = getattr(solver, "_row_kernel", {})
        rows = [int(r) for r in np.flatnonzero(alpha)
                if row_kernel.get(int(r)) not in supported]
        if rows:
            labels = list(solver.mesh.elements)
            kern = row_kernel.get(rows[0])
            kname = _CATALOG_KERNELS[dim][kern].name if kern in _CATALOG_KERNELS.get(dim, {}) else "unknown"
            raise NotImplementedError(
                f"element(s) {[labels[r] for r in rows[:4]]}: *EXPANSION with a temperature field, but the element's "
                f"kernel {kern} ({kname}) does not take a thermal strain")
        if is_3d and bool(getattr(solver, "nlgeom", False)):
            from dispsolver.model.element_catalog import (
                THERMAL_STRAIN_NLGEOM_REFUSED_KERNELS_3D as _NL_REFUSED_3D,
                THERMAL_STRAIN_NLGEOM_REFUSED_REASON_3D as _NL_REASON_3D,
            )
            rows = [int(r) for r in np.flatnonzero(alpha)
                    if row_kernel.get(int(r)) in _NL_REFUSED_3D]
            if rows:
                labels = list(solver.mesh.elements)
                elements_list = list(solver.mesh.elements.values())
                etype = str(getattr(elements_list[rows[0]], "elem_type", "?")).upper()
                raise NotImplementedError(
                    f"element(s) {[labels[r] for r in rows[:4]]}: *EXPANSION with a temperature field on "
                    f"{etype} with NLGEOM=YES is not supported: {_NL_REASON_3D}")
        # Only the elastic laws take eps - eps_th I so far; hyperelastic (J_el) and plastic (eps_pl) are T4.
        from dispsolver.material3d.numba_materials import MAT_CUSTOM_ELASTIC, MAT_LINEAR_ELASTIC
        mat_types = getattr(solver, "elem_mat_types", None)
        if mat_types is not None:
            rows = [int(r) for r in np.flatnonzero(alpha)
                    if int(mat_types[r]) not in (MAT_LINEAR_ELASTIC, MAT_CUSTOM_ELASTIC)]
            if rows:
                labels = list(solver.mesh.elements)
                raise NotImplementedError(
                    f"element(s) {[labels[r] for r in rows[:4]]}: *EXPANSION with a temperature field on material "
                    f"type {int(mat_types[rows[0]])}, which does not take a thermal strain yet (only linear elasticity)")

    def _apply_step_bcs(self, solver: Any, sys: FlattenedSolverSystem, step_name: Optional[str]) -> None:
        """Apply step boundary conditions onto solver via ``sys.dof_map`` (raises on inactive explicit DOF)."""
        from dispsolver.model.dof_map import DofMap, inert_rotations_to_hold, resolve_bc_targets
        dm = getattr(sys, "dof_map", None) or DofMap.uniform(len(sys.coords), sys.dim)
        all_dofs, all_values = [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
        if step_name is not None and step_name in self.steps:
            st = self.steps[step_name]
            solver.nlgeom = bool(getattr(st, "nlgeom", True))
            for entry in st.boundary_conditions.values():
                if not entry.is_active():
                    continue
                bc = entry.entity
                global_node_indices = resolve_node_region(sys, bc.region, st, what=describe(bc, f"BC {bc.name}"))
                dofs, values = resolve_bc_targets(dm, global_node_indices, bc, dm.dim)
                all_dofs.append(dofs)
                all_values.append(values)
                for gd, val in zip(dofs, values):
                    solver.set_dirichlet_bc(int(gd), float(val))
        for gd in inert_rotations_to_hold(dm, np.concatenate(all_dofs), np.concatenate(all_values)):
            solver.set_dirichlet_bc(int(gd), 0.0)

    def _validate_step_procedures(self, step_name: Optional[str] = None) -> None:
        """Refuse unsupported or missing analysis procedures before creating a solver."""
        if step_name is not None:
            st = self.steps.get(step_name)
            if st is not None and st is not self.initial_step:
                validate_step_procedure(st)
            return
        for st in self.steps.values():
            if st is not self.initial_step:
                validate_step_procedure(st)

    def create_solver3d(self, step_name: Optional[str] = None, notices: Optional[list] = None,
                        nlgeom: Optional[bool] = None):
        """Create and configure a production DynamicSolver3D instance from this Model."""
        self._refuse_unwired_temperature(check_expansion=False)    # per kernel, once the solver exists
        self._validate_step_procedures(step_name)
        from dispsolver.solver3d.dynamic3d import DynamicSolver3D
        sys = self.build_solver_system(solver_dim=3)
        mesh3d = sys.to_mesh3d()
        
        st = self.steps.get(step_name) if step_name is not None and step_name in self.steps else None
        if nlgeom is not None:
            step_nlgeom = bool(nlgeom)
        elif st is not None and hasattr(st, "nlgeom"):
            step_nlgeom = bool(st.nlgeom)
        else:
            # No step named: take the first real (non-Initial) step's NLGEOM so a
            # NLGEOM=NO deck does not construct with the Step.nlgeom=True default
            # and refuse kernels that only exist for small strain (C3D4H).
            first = next((s for n, s in self.steps.items() if getattr(s, "procedure", "") != "INITIAL"), None)
            step_nlgeom = bool(first.nlgeom) if first is not None and hasattr(first, "nlgeom") else True

        solver = DynamicSolver3D(mesh=mesh3d, materials=sys.materials_by_pid, nlgeom=step_nlgeom, dof_map=sys.dof_map)
        if getattr(sys, "has_transforms", False) and getattr(sys, "node_transforms", None) is not None:
            solver.set_nodal_transforms(sys.node_transforms)

        # Note: DynamicSolver3D._setup_numba_topology() automatically builds the
        # correct heterogeneous kernel-grouped rows_topo and cols_topo.
        # Overwriting with sys.rows_topo corrupts the sparsity mapping for multi-material meshes.

        self._apply_step_bcs(solver, sys, step_name)

        # 2. Attach model and step constraints & interactions
        for constraint in sys.constraints:
            solver.add_constraint(_solver_constraint(constraint))

        active_steps = [self.initial_step]
        if step_name is not None and step_name in self.steps:
            st = self.steps[step_name]
            if st is not self.initial_step:
                active_steps.append(st)

        for s in active_steps:
            for entry in s.interactions.values():
                if hasattr(entry, "is_active") and entry.is_active():
                    inter = entry.entity
                    if hasattr(inter, "build_runtime_constraint"):
                        existing_names = [getattr(c, "name", "") for c in solver.constraints]
                        if inter.name not in existing_names:
                            rc = inter.build_runtime_constraint(
                                mesh=mesh3d,
                                nid_to_idx=sys.nid_to_idx,
                                coords=sys.coords,
                                model=self,
                                sys=sys,
                            )
                            solver.add_constraint(rc)

        # 3. Predefined fields: initial temperatures (*INITIAL CONDITIONS, TYPE=TEMPERATURE) as a nodal array
        from dispsolver.model.step_plan import initial_nodal_temperature
        solver.set_initial_temperature(initial_nodal_temperature(sys, solver.mesh, sys.predefined_fields))
        self._refuse_unrepresented_thermal_strain(solver)
        # initial stress goes to the per-element Gauss-point array the kernels read
        # element_catalog.KERNELS says which kernels apply the field ("native" or "added"); a kernel that
        # does not is refused rather than assumed.
        from dispsolver.model.element_catalog import KERNELS
        for pf in sys.predefined_fields:
            if pf.field_type.upper() != "STRESS":
                continue
            for idx in self._get_elset_indices(sys, pf.region):
                kern = solver._row_kernel.get(int(idx))
                s_vec = np.zeros(6, dtype=np.float64)
                if callable(pf.values):
                    # evaluated once at the element centroid, not per quadrature point
                    cx, cy, cz = np.mean(sys.coords[sys.elem_conn_0based[idx]], axis=0)
                    s_vec[:] = pf.values(cx, cy, cz)
                elif isinstance(pf.values, (list, np.ndarray, tuple)):
                    vals = np.asarray(pf.values, dtype=np.float64)
                    if vals.size > 6:
                        raise ValueError(f"initial stress for {pf.region!r}: {vals.size} values, "
                                         "at most 6 (S11 S22 S33 S12 S13 S23)")
                    s_vec[:vals.size] = vals       # omitted components are zero (Keywords Guide)
                else:
                    s_vec[:3] = float(pf.values)   # scalar -> hydrostatic
                # Abaqus orders the shears S12 S13 S23, the 3D kernels xy yz xz: swap the last two
                s_vec[4], s_vec[5] = s_vec[5], s_vec[4]
                # A16: history materials whose SDV[0:6] is the plastic strain
                # (engineering shear) get the initial stress seeded as
                # ep0 = -C_el^-1 s0, so the yield/flow/tangent see it and the
                # element is in equilibrium at t=0 through the material state.
                # The separate s0 force/output is then skipped (elem_stress_init
                # zeroed) to avoid double counting.  No kernel support needed.
                mt = int(solver.elem_mat_types[idx])
                if mt in (2, 7, 12, 13, 14, 15):
                    E_m = float(solver.elem_props[idx, 0])
                    nu_m = float(solver.elem_props[idx, 1])
                    a_c = (1.0 + nu_m) / E_m
                    b_c = nu_m / E_m
                    tr_s = s_vec[0] + s_vec[1] + s_vec[2]
                    ep0 = -np.array([
                        a_c * s_vec[0] - b_c * tr_s,
                        a_c * s_vec[1] - b_c * tr_s,
                        a_c * s_vec[2] - b_c * tr_s,
                        2.0 * a_c * s_vec[3],
                        2.0 * a_c * s_vec[4],
                        2.0 * a_c * s_vec[5],
                    ], dtype=np.float64)
                    solver.elem_sdvs[idx, :, 0:6] = ep0
                    solver.elem_stress_init[idx, :, :] = 0.0
                    continue
                if not KERNELS[3][kern].initial_stress:
                    supported = sorted(k for k, i in KERNELS[3].items() if i.initial_stress)
                    raise NotImplementedError(
                        f"initial stress (*INITIAL CONDITIONS, TYPE=STRESS, region {pf.region!r}): element row {idx} "
                        f"runs kernel {kern} ({KERNELS[3][kern].name}), which does not apply it; "
                        f"kernels that do: {supported}")
                solver.elem_stress_init[idx, :, :] = s_vec

        return solver, sys

    def create_solver2d(self, step_name: Optional[str] = None, notices: Optional[list] = None,
                        nlgeom: Optional[bool] = None):
        """Create and configure a production DynamicSolver2D instance from this Model."""
        self._refuse_unwired_temperature(check_expansion=False)    # per kernel, once the solver exists
        self._validate_step_procedures(step_name)
        from dispsolver.solver2d.dynamic2d import DynamicSolver2D
        sys = self.build_solver_system(solver_dim=2)
        mesh2d = sys.to_mesh2d()
        
        st = self.steps.get(step_name) if step_name is not None and step_name in self.steps else None
        if nlgeom is not None:
            step_nlgeom = bool(nlgeom)
        elif st is not None and hasattr(st, "nlgeom"):
            step_nlgeom = bool(st.nlgeom)
        else:
            # No step named: take the first real (non-Initial) step's NLGEOM so a
            # NLGEOM=NO deck does not construct with the Step.nlgeom=True default
            # and refuse kernels that only exist for small strain (CAX4/CAX8/C3D4H).
            first = next((s for n, s in self.steps.items() if getattr(s, "procedure", "") != "INITIAL"), None)
            step_nlgeom = bool(first.nlgeom) if first is not None and hasattr(first, "nlgeom") else True

        solver = DynamicSolver2D(mesh=mesh2d, materials=sys.materials_by_pid, nlgeom=step_nlgeom, dof_map=sys.dof_map)
        if getattr(sys, "has_transforms", False) and getattr(sys, "node_transforms", None) is not None:
            solver.set_nodal_transforms(sys.node_transforms)

        self._apply_step_bcs(solver, sys, step_name)

        # Attach model and step constraints & interactions
        for constraint in sys.constraints:
            solver.add_constraint(_solver_constraint(constraint))

        active_steps = [self.initial_step]
        if step_name is not None and step_name in self.steps:
            st = self.steps[step_name]
            if st is not self.initial_step:
                active_steps.append(st)

        for s in active_steps:
            for entry in s.interactions.values():
                if hasattr(entry, "is_active") and entry.is_active():
                    inter = entry.entity
                    if hasattr(inter, "build_runtime_constraint"):
                        existing_names = [getattr(c, "name", "") for c in solver.constraints]
                        if inter.name not in existing_names:
                            rc = inter.build_runtime_constraint(
                                mesh=mesh2d,
                                nid_to_idx=sys.nid_to_idx,
                                coords=sys.coords,
                                model=self,
                                sys=sys,
                            )
                            solver.add_constraint(rc)

        # Predefined fields: initial temperatures as a nodal array (*INITIAL CONDITIONS, TYPE=TEMPERATURE)
        from dispsolver.model.step_plan import initial_nodal_temperature
        solver.set_initial_temperature(initial_nodal_temperature(sys, solver.mesh, sys.predefined_fields))
        self._refuse_unrepresented_thermal_strain(solver)
        # Predefined fields: initial stress (plane strain, Abaqus order S11 S22 S33 S12), added by the assembly
        from dispsolver.model.element_catalog import KERNELS
        row_kernel = {}
        for g_key, rows in solver.elem_kernel_groups.items():
            for r in rows:
                row_kernel[int(r)] = g_key[0] if isinstance(g_key, tuple) else g_key
        for pf in sys.predefined_fields:
            if pf.field_type.upper() != "STRESS":
                continue
            for idx in self._get_elset_indices(sys, pf.region):
                s_vec = np.zeros(4, dtype=np.float64)
                if callable(pf.values):
                    # evaluated once at the element centroid, not per quadrature point
                    cx, cy = np.mean(sys.coords[sys.elem_conn_0based[idx]][:, :2], axis=0)
                    s_vec[:] = pf.values(cx, cy)
                elif isinstance(pf.values, (list, np.ndarray, tuple)):
                    vals = np.asarray(pf.values, dtype=np.float64)
                    if vals.size > 4:
                        raise ValueError(f"initial stress for {pf.region!r}: {vals.size} values, "
                                         "at most 4 (S11 S22 S33 S12)")
                    s_vec[:vals.size] = vals       # omitted components are zero (Keywords Guide)
                else:
                    s_vec[:3] = float(pf.values)   # scalar -> hydrostatic
                # A16 (2D mirror): history materials get ep0 = -C_el^-1 s0 seeded
                # into SDV[0:6] (3D std order; s33 enters slot 2), and the
                # separate s0 force/output is skipped.
                mt = int(solver.elem_mat_types[idx])
                if mt in (2, 7, 12, 13, 14, 15):
                    E_m = float(solver.elem_props[idx, 0])
                    nu_m = float(solver.elem_props[idx, 1])
                    a_c = (1.0 + nu_m) / E_m
                    b_c = nu_m / E_m
                    s3 = np.zeros(6, dtype=np.float64)
                    s3[:3] = s_vec[:3]
                    s3[3] = s_vec[3]
                    tr_s = s3[0] + s3[1] + s3[2]
                    ep0 = -np.array([
                        a_c * s3[0] - b_c * tr_s,
                        a_c * s3[1] - b_c * tr_s,
                        a_c * s3[2] - b_c * tr_s,
                        2.0 * a_c * s3[3],
                        2.0 * a_c * s3[4],
                        2.0 * a_c * s3[5],
                    ], dtype=np.float64)
                    solver.elem_sdvs[idx, :, 0:6] = ep0
                    solver.elem_stress_init[idx, :] = 0.0
                    continue
                kern = row_kernel[int(idx)]
                if not KERNELS[2][kern].initial_stress:
                    raise NotImplementedError(
                        f"initial stress (*INITIAL CONDITIONS, TYPE=STRESS, region {pf.region!r}): element {idx} runs "
                        f"2D kernel {kern} ({KERNELS[2][kern].name}), which does not apply it")
                solver.elem_stress_init[idx, :] = s_vec
        return solver, sys

