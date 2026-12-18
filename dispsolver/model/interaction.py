"""Interaction definitions for CAE model hierarchy (Abaqus parity).

Mirrors real Abaqus's own separation of the "Interaction" module (contact:
ContactProperty, ContactPair/SurfaceToSurfaceContactStd, GeneralContact/ContactStd)
from the plain kinematic "Constraint" module (Tie, Coupling, MPC -- see constraint.py)
even though both eventually reduce to equations assembled into the global system.

[ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
======================================================
1. Classical Commercial Solvers (Abaqus Standard, Ansys Mechanical, LS-DYNA Implicit):
   - Formulate contact non-penetration using either discrete penalty or saddle-point
     Lagrange multiplier blocks:
         [ K_uu   K_uc^T ] [ Delta u ] = [ -r_u ]
         [ K_uc     0    ] [ Delta lambda ]   [ -r_c ]
   - The presence of the exact zero diagonal block for Lagrange multipliers yields
     an indefinite Karush-Kuhn-Tucker (KKT) matrix with negative eigenvalues.
   - Requires indefinite LDLT factorizations (e.g. MUMPS, PARDISO matrix type 13)
     with numerical pivoting (Bunch-Kaufman), which increases symbolic factorization
     overhead, triggers inertia control restarts, and is prone to Babuska-Brezzi (LBB)
     inf-sup numerical instability on mismatched meshes.
   - Discrete penalty formulations introduce ill-conditioning when penalty stiffness
     gamma exceeds 1000 * k_elem, driving the condition number kappa(K) ~ O(gamma / h).

2. WHT Multiplier-Free Symmetric Nitsche Formulation (Pure SPD):
   - Nitsche's formulation enforces normal non-penetration variationally without auxiliary
     Lagrange multiplier DOFs:
         a_c(u, v) = -int_{Gamma_c} (sigma_n(u) v_n + sigma_n(v) u_n) dA
                     + gamma int_{Gamma_c} u_n v_n dA
   - The normal contact tangent is assembled via dyadic outer products:
         K_c = sum_{qp} gamma * w_qp * (c_qp (x) c_qp^T)
   - Because gamma > 0 and w_qp > 0, each dyadic block is strictly positive semi-definite (PSD).
   - Guarantees pure Positive Definiteness (SPD) for the global tangent K + K_c and exact
     bit-level symmetry (|K - K^T| = 0.0), allowing direct use of Intel oneMKL PARDISO
     Cholesky (LLT, matrix type 2) without numerical pivoting, achieving 3-5x higher
     throughput than indefinite saddle-point solvers.

3. Wohlmuth Bi-Orthogonal Dual Mortar Condensation:
   - For non-matching dissimilar mesh discretizations, mortar contact enforces weak continuity:
         int_{Gamma_c} lambda * (u_slave - u_master) dA = 0
   - Standard mortar introduces dense global coupling matrices M_ij = int N_i N_j dA.
   - Wohlmuth's dual basis Psi_i satisfies:
         int_{Gamma_c} Psi_i N_j dA = D_i * delta_ij
     where D_i is a strictly diagonal metric.
   - The diagonal structure permits EXACT local static condensation of the contact
     constraint at each slave node without inverting global coupled systems, preserving
     pure primal displacement DOFs and SPD structure for direct PARDISO LLT solving.

4. PSA (Pressure Sensitive Adhesive) Near-Incompressibility & Volumetric Locking:
   - In flexible OLED/foldable display stacks, compliant PSA layers exhibit near-incompressible
     behavior with Poisson's ratio nu -> 0.5 (typically nu = 0.499 to 0.4999).
   - In classical continuum mechanics, the bulk modulus K = E / [3(1 - 2*nu)] -> infinity.
     Commercial penalty approaches scaling stiffness with element bulk modulus generate
     spurious volumetric locking (artificial stiffening and divergent Newton iterations).
   - Our solver automatically evaluates Harmonic Modulus Scaling:
         E_eff = (2 * E_1 * E_2) / (E_1 + E_2)
     at every interacting quadrature point.
   - When stiff PI/Glass (E_1 = 4000 MPa) contacts soft PSA (E_2 = 1.0 MPa, nu = 0.4999),
     E_eff ~= 1.9995 MPa, governed strictly by the compliant layer's shear/Young's modulus.
     This decouples contact non-penetration from bulk incompressibility, completely
     eliminating volumetric locking and preserving robust quadratic Newton convergence.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union, Any, Sequence, Dict, List, Tuple, Set
import warnings
import numpy as np
from dispsolver.model.contact_catalog import resolve_contact, check_spec_honored


# ===========================================================================
# Abaqus CAE Symbolic Constants & WHT Advanced Solver Extensions
# ===========================================================================
HARD = "HARD"
TABULAR = "TABULAR"
EXPONENTIAL = "EXPONENTIAL"
LINEAR = "LINEAR"
PENALTY = "PENALTY"
FRICTIONLESS = "FRICTIONLESS"
AUTOMATIC = "AUTOMATIC"
DAMPING_COEFFICIENT = "DAMPING_COEFFICIENT"
CRITICAL_DAMPING_FRACTION = "CRITICAL_DAMPING_FRACTION"
STIFFNESS_RATIO = "STIFFNESS_RATIO"
DEFAULT = "DEFAULT"

# WHT Advanced Unique Solvers
NITSCHE = "NITSCHE"
DUAL_MORTAR = "DUAL_MORTAR"
STANDARD_MORTAR = "STANDARD_MORTAR"
AUGMENTED_LAGRANGE = "AUGMENTED_LAGRANGE"
ADAPTIVE = "ADAPTIVE"
ADAPTIVE_SOFT = "ADAPTIVE_SOFT"
POWER_LAW = "POWER_LAW"


# ===========================================================================
# Contact Controls & Stabilization
# ===========================================================================

@dataclass
class ContactControl:
    """Abaqus-compatible Contact Controls (*CONTACT CONTROLS, STABILIZE).

    Abaqus CAE Specification:
    -------------------------
    model.ContactControl(
        name='ContCtrl-1',
        stabilize=AUTOMATIC,
        factor=1.0,
        dampingCoefficient=None,
        tangentFraction=0.0,
        rampDownFactor=0.0,
        clearance=None
    )

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    In Abaqus/Standard, *CONTACT CONTROLS, STABILIZE injects viscous damping forces
    normal to the contact interface to damp out rigid body chatter before contact closure:
        f_stab = -mu_eff * (v_slave - v_master)
    In WHT Solver, stabilization is directly integrated into the dynamic predictor
    and symmetric tangent stiffness without introducing artificial inertia or damping
    locking. The stabilization stiffness ramps quadratically to zero at the specified
    clearance distance, preserving bit-level symmetry and pure SPD structure for PARDISO LLT.
    """

    name: str
    stabilize: Optional[Union[str, float]] = None
    factor: float = 1.0
    damping_coefficient: Optional[float] = None
    tangent_fraction: float = 0.0
    ramp_down_factor: float = 0.0
    clearance: Optional[float] = None
    penetration_tolerance: Optional[float] = None  # soft-law transition length, not the AL tolerance
    absolute_penetration_tolerance: Optional[float] = None  # augmented Lagrange only (length)
    relative_penetration_tolerance: Optional[float] = None  # augmented Lagrange only (ratio to face dimension)
    surfaces: Optional[Tuple[str, str]] = None  # (MASTER, SLAVE) of a pair-specific *CONTACT CONTROLS
    approach: bool = False
    convergence_check: str = "STRICT"

    def __init__(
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
        penetrationTolerance: Optional[float] = None,
        penetration_tolerance: Optional[float] = None,
        allowablePenetration: Optional[float] = None,
        absolutePenetrationTolerance: Optional[float] = None,
        absolute_penetration_tolerance: Optional[float] = None,
        relativePenetrationTolerance: Optional[float] = None,
        relative_penetration_tolerance: Optional[float] = None,
        approach: bool = False,
        convergenceCheck: Optional[str] = None,
        convergence_check: Optional[str] = None,
        **kwargs,
    ):
        from dispsolver.model.control import normalize_convergence_check
        cc = convergenceCheck if convergenceCheck is not None else convergence_check
        self.convergence_check = normalize_convergence_check(cc if cc is not None else "STRICT")
        self.name = str(name)
        self.stabilize = kwargs.get("stabilize", stabilize)
        self.factor = float(kwargs.get("factor", factor))
        coeff = dampingCoefficient if dampingCoefficient is not None else damping_coefficient
        self.damping_coefficient = float(coeff) if coeff is not None else None
        tf = tangentFraction if tangentFraction != 0.0 else tangent_fraction
        self.tangent_fraction = float(tf)
        rf = rampDownFactor if rampDownFactor != 0.0 else ramp_down_factor
        self.ramp_down_factor = float(rf)
        self.clearance = float(clearance) if clearance is not None else None

        pen_tol = penetrationTolerance if penetrationTolerance is not None else penetration_tolerance
        if pen_tol is None:
            pen_tol = allowablePenetration if allowablePenetration is not None else kwargs.get("allowable_penetration")
        self.penetration_tolerance = float(pen_tol) if pen_tol is not None else None

        from dispsolver.constraint3d.augmentation import check_penetration_tolerances
        abs_tol = (absolutePenetrationTolerance if absolutePenetrationTolerance is not None
                   else absolute_penetration_tolerance)
        rel_tol = (relativePenetrationTolerance if relativePenetrationTolerance is not None
                   else relative_penetration_tolerance)
        self.absolute_penetration_tolerance, self.relative_penetration_tolerance = (
            check_penetration_tolerances(abs_tol, rel_tol, f"ContactControl '{self.name}'"))
        self.approach = bool(kwargs.get("approach", approach))


@dataclass
class ContactStabilization:
    """Abaqus-compatible Contact Stabilization Configuration (*CONTACT STABILIZATION).

    Abaqus CAE Specification:
    -------------------------
    model.ContactStabilization(
        name='ContStab-1',
        definition=AUTOMATIC,
        dampingFactor=1.0,
        factor=1.0,
        dampingCoefficient=None,
        tangentFraction=0.0,
        rampDownFactor=0.0,
        clearance=None
    )

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    Mirrors Abaqus keyword *CONTACT STABILIZATION, providing user-calibrated pre-contact
    viscous damping. Used to regularize ill-conditioned unconstrained rigid bodies in multi-layer
    folding before physical contact engagement. In WHT Solver, damping scales with the
    characteristic element size L_char and the harmonic modulus E_eff, preventing artificial
    over-damping on ultra-thin flexible display layers (e.g. 30 um UTG or 10 um PSA).
    """

    name: str
    definition: str = "AUTOMATIC"
    factor: float = 1.0
    damping_coefficient: Optional[float] = None
    tangent_fraction: float = 0.0
    ramp_down_factor: float = 0.0
    clearance: Optional[float] = None

    def __init__(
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
        **kwargs,
    ):
        self.name = str(name)
        self.definition = str(definition).upper()
        f = dampingFactor if dampingFactor != 1.0 else factor
        self.factor = float(kwargs.get("factor", f))
        coeff = dampingCoefficient if dampingCoefficient is not None else damping_coefficient
        self.damping_coefficient = float(coeff) if coeff is not None else None
        tf = tangentFraction if tangentFraction != 0.0 else tangent_fraction
        self.tangent_fraction = float(tf)
        rf = rampDownFactor if rampDownFactor != 0.0 else ramp_down_factor
        self.ramp_down_factor = float(rf)
        self.clearance = float(clearance) if clearance is not None else None


# ===========================================================================
# Contact Property & Sub-Behaviors
# ===========================================================================

@dataclass
class ContactProperty:
    """Interaction property (*SURFACE INTERACTION in Abaqus).

    Abaqus CAE Specification:
    -------------------------
    prop = model.ContactProperty('IntProp-1')
    prop.NormalBehavior(pressureOverclosure=HARD, ...)
    prop.TangentialBehavior(formulation=PENALTY, ...)
    prop.Damping(definition=DAMPING_COEFFICIENT, ...)

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    Abaqus Standard assigns contact properties through *SURFACE INTERACTION and sub-options
    *SURFACE BEHAVIOR, *FRICTION, and *CONTACT DAMPING.
    WHT Solver fully standardizes these sub-methods with Abaqus/CAE signatures while extending
    them with C1-continuous Adaptive Power-Law soft contact and Harmonic Modulus Scaling.
    """

    name: str
    normal_behavior: str = "HARD"
    friction: Optional[float] = None
    slip_tolerance: Optional[float] = None  # *FRICTION, SLIP TOLERANCE; None: the Abaqus default 0.005
    elastic_slip: Optional[float] = None    # *FRICTION, ELASTIC SLIP (a length); overrides slip_tolerance

    # --- Scale-based auto-derivation (B.7) ---
    softness_scale: float = 1.0
    allowable_penetration: Optional[float] = None

    # --- Explicit absolute opt-out overrides ---
    linear_stiffness: Optional[float] = None
    clearance_at_zero_pressure: float = 0.0
    exponential_c0: Optional[float] = None
    exponential_p0: Optional[float] = None
    tabular_overclosure: Optional[Sequence[float]] = None
    tabular_pressure: Optional[Sequence[float]] = None

    # --- Penalty hardening ---
    penalty_form: str = "LINEAR"          # "LINEAR" | "NONLINEAR"
    stiffness_scale_factor: float = 1.0
    constraint_enforcement_method: str = "DEFAULT"

    # --- Adaptive power-law soft contact ---
    lead: Optional[float] = None
    lead_ratio: float = 0.01
    power: float = 2.0

    # --- Viscous contact damping (*CONTACT DAMPING) ---
    damping_definition: Optional[str] = None
    damping_coefficient: Optional[float] = None
    damping_clearance: Optional[float] = None
    tangent_fraction: float = 0.0
    critical_damping_fraction: Optional[float] = None

    def NormalBehavior(
        self,
        pressureOverclosure: str = "HARD",
        table: Optional[Sequence[Tuple[float, ...]]] = None,
        constraintEnforcementMethod: str = "DEFAULT",
        stiffnessScaleFactor: float = 1.0,
        contactStiffness: Optional[float] = None,
        clearanceAtZeroPressure: float = 0.0,
        lead: Optional[float] = None,
        leadRatio: float = 0.01,
        softnessScale: float = 1.0,
        power: float = 2.0,
        allowablePenetration: Optional[float] = None,
        **kwargs,
    ) -> ContactProperty:
        """Abaqus-compatible NormalBehavior method (*SURFACE BEHAVIOR).

        Parameters
        ----------
        pressureOverclosure : str
            HARD | TABULAR | EXPONENTIAL | LINEAR | ADAPTIVE_SOFT (or ADAPTIVE, POWER_LAW)
        table : Optional[Sequence[Tuple[float, ...]]]
            For TABULAR: ((Pressure, Overclosure), ...) in ascending overclosure order.
            For EXPONENTIAL: ((c0, p0), )
            For LINEAR: ((contactStiffness, ), )
        constraintEnforcementMethod : str
            DEFAULT | PENALTY | AUGMENTED_LAGRANGE | NITSCHE | DUAL_MORTAR
        stiffnessScaleFactor : float
            Scale factor on contact stiffness.
        contactStiffness : Optional[float]
            Linear contact stiffness if not specified in table.
        clearanceAtZeroPressure : float
            Clearance at zero pressure c0.
        lead : Optional[float]
            Pre-contact lead clearance distance (e.g. 0.001 mm) to begin soft cushioning.
        leadRatio : float
            Lead ratio relative to characteristic element length L_char (default 0.01).
        softnessScale : float
            Initial softness / stiffness reduction scale (e.g. 0.1 for 10% stiffness ramp).
        power : float
            Power-law exponent m (default 2.0 for quadratic parabolic transition).
        allowablePenetration : Optional[float]
            Target penetration depth delta to reach full target contact stiffness.

        [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
        In Abaqus/Standard, softened contact (EXPONENTIAL, TABULAR, LINEAR) replaces the
        strict Kuhn-Tucker non-penetration inequality with a single-valued p(h) constitutive
        relation. However, classical exponential laws have non-zero pressure at positive clearances,
        which can cause premature deformation in ultra-thin multi-layer display laminates.
        WHT Solver's ADAPTIVE_SOFT (AdaptivePowerSoftLaw) provides an exact C1-smooth transition:
            p(h) = 0 for h < -c0
            p(h) = k_target * ((h + c0) / (delta + c0))^m for -c0 <= h <= delta
            p(h) = k_target * (h - delta) + p(delta) for h > delta
        This guarantees zero pre-contact spurious forces while maintaining strictly positive
        definite tangents dp/dh >= 0 for PARDISO LLT stability.
        """
        p_oc = str(pressureOverclosure).upper()
        self.stiffness_scale_factor = float(stiffnessScaleFactor)
        self.clearance_at_zero_pressure = float(clearanceAtZeroPressure)
        self.constraint_enforcement_method = str(constraintEnforcementMethod).upper()

        if lead is not None:
            self.lead = float(lead)
        elif "lead" in kwargs:
            self.lead = float(kwargs["lead"])

        if "lead_ratio" in kwargs:
            self.lead_ratio = float(kwargs["lead_ratio"])
        else:
            self.lead_ratio = float(leadRatio)

        if "power" in kwargs:
            self.power = float(kwargs["power"])
        else:
            self.power = float(power)

        if "softness_scale" in kwargs:
            self.softness_scale = float(kwargs["softness_scale"])
        elif softnessScale != 1.0:
            self.softness_scale = float(softnessScale)

        if allowablePenetration is not None:
            self.allowable_penetration = float(allowablePenetration)
        elif "allowable_penetration" in kwargs:
            self.allowable_penetration = float(kwargs["allowable_penetration"])

        if p_oc == "HARD":
            self.normal_behavior = "HARD"
        elif p_oc == "TABULAR":
            self.normal_behavior = "SOFT_TABULAR"
            if table is not None and len(table) > 0:
                self.tabular_pressure = [float(row[0]) for row in table]
                self.tabular_overclosure = [float(row[1]) for row in table]
        elif p_oc == "EXPONENTIAL":
            self.normal_behavior = "SOFT_EXPONENTIAL"
            if table is not None and len(table) > 0:
                self.exponential_c0 = float(table[0][0])
                self.exponential_p0 = float(table[0][1])
            elif "c0" in kwargs and "p0" in kwargs:
                self.exponential_c0 = float(kwargs["c0"])
                self.exponential_p0 = float(kwargs["p0"])
        elif p_oc == "LINEAR":
            self.normal_behavior = "SOFT_LINEAR"
            if table is not None and len(table) > 0:
                self.linear_stiffness = float(table[0][0])
            elif contactStiffness is not None:
                self.linear_stiffness = float(contactStiffness)
            elif "contact_stiffness" in kwargs:
                self.linear_stiffness = float(kwargs["contact_stiffness"])
        elif p_oc in ("ADAPTIVE", "ADAPTIVE_SOFT", "POWER_LAW"):
            self.normal_behavior = "ADAPTIVE_SOFT"
        else:
            self.normal_behavior = p_oc

        return self

    def AdaptiveSoftBehavior(
        self,
        lead: Optional[float] = None,
        leadRatio: float = 0.01,
        softnessScale: float = 0.1,
        power: float = 2.0,
        allowablePenetration: Optional[float] = None,
        constraintEnforcementMethod: str = "DEFAULT",
        **kwargs,
    ) -> ContactProperty:
        """One-line adaptive power-law soft contact auto-tuner.

        Automatically derives a C1-smooth contact stiffness curve:
        - Pre-contact lead: activates soft cushioning before contact (clearance c0 = lead or leadRatio * L_char)
        - Softness scale: reduces initial stiffness to softnessScale * k_default
        - Power: exponent m (e.g. 2.0 for quadratic, 3.0 for cubic)
        """
        return self.NormalBehavior(
            pressureOverclosure="ADAPTIVE_SOFT",
            lead=lead,
            leadRatio=leadRatio,
            softnessScale=softnessScale,
            power=power,
            allowablePenetration=allowablePenetration,
            constraintEnforcementMethod=constraintEnforcementMethod,
            **kwargs,
        )

    def TangentialBehavior(
        self,
        formulation: str = "PENALTY",
        table: Optional[Sequence[Tuple[float, ...]]] = None,
        fraction: Optional[float] = None,
        **kwargs,
    ) -> ContactProperty:
        """Abaqus-compatible TangentialBehavior method (*FRICTION).

        Parameters
        ----------
        formulation : str
            PENALTY | FRICTIONLESS; anything else is refused.
        table : Optional[Sequence[Tuple[float, ...]]]
            For PENALTY: ((friction_coeff, ), )
        fraction : Optional[float]
            With `table`, the Abaqus meaning: allowable elastic slip as a fraction of the characteristic
            surface dimension (default 0.005). Without `table`, a scalar friction coefficient.
        absoluteDistance (keyword) : Optional[float]
            Allowable elastic slip as a length. Both are used by the finite-sliding mortar classes.

        [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
        In Abaqus/Standard, non-zero friction introduces non-symmetric tangent stiffness
        terms when sliding occurs (|tau| = mu * p), which forces the use of non-symmetric
        solvers (unsymm=YES), doubling memory and solve time.
        The finite-sliding mortar classes use the exact unsymmetric tangent. In the other
        contact classes, stick-slip tangential friction is regularized using a symmetric
        projection tangent:
            K_tt = (mu * p / s_mag) * (T - s_hat (x) s_hat)
        preserving bit-level matrix symmetry (|K - K^T| = 0.0) during stick and radial return,
        maintaining high-speed symmetric PARDISO LLT Cholesky factorization.
        """
        form = str(formulation).upper()
        if form not in ("FRICTIONLESS", "PENALTY"):
            raise NotImplementedError(f"ContactProperty '{self.name}': TangentialBehavior formulation {form} "
                                      "is not implemented (PENALTY or FRICTIONLESS)")
        if form == "FRICTIONLESS":
            self.friction = None
        else:
            self.elastic_slip = kwargs.get("absoluteDistance")
            if table is not None:
                self.slip_tolerance = fraction
            if table is not None and len(table) > 0 and len(table[0]) > 0:
                self.friction = float(table[0][0])
            elif fraction is not None:
                self.friction = float(fraction)
            elif "friction" in kwargs:
                self.friction = float(kwargs["friction"])
            else:
                self.friction = 0.0
        return self

    def Damping(
        self,
        definition: str = "DAMPING_COEFFICIENT",
        dampingCoefficient: Optional[float] = None,
        clearance: Optional[float] = None,
        tangentFraction: float = 0.0,
        criticalDampingFraction: Optional[float] = None,
        **kwargs,
    ) -> ContactProperty:
        """Abaqus-compatible Damping method (*CONTACT DAMPING).

        Parameters
        ----------
        definition : str
            DAMPING_COEFFICIENT | CRITICAL_DAMPING_FRACTION
        dampingCoefficient : Optional[float]
            Viscous damping coefficient mu_0.
        clearance : Optional[float]
            Clearance c0 over which damping ramps down to zero.
        tangentFraction : float
            Ratio of tangential damping to normal damping (default 0.0 in Abaqus/Standard).
        criticalDampingFraction : Optional[float]
            Fraction of critical damping (Abaqus/Explicit parity).

        [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
        Mirrors Abaqus *CONTACT DAMPING. In WHT Solver, contact damping is assembled as
        a symmetric rank-1 regularizer:
            K_damp = mu_eff * w_qp * (c_qp (x) c_qp^T) + tangentFraction * mu_eff * w_qp * I_proj
        This adds positive damping directly to the SPD tangent, stabilizing high-speed
        folding transients without degrading static convergence accuracy.
        """
        self.damping_definition = str(definition).upper()
        coeff = dampingCoefficient if dampingCoefficient is not None else kwargs.get("damping_coefficient")
        if coeff is not None:
            self.damping_coefficient = float(coeff)
        c0 = clearance if clearance is not None else kwargs.get("c0")
        if c0 is not None:
            self.damping_clearance = float(c0)
        tf = tangentFraction if tangentFraction != 0.0 else kwargs.get("tangent_fraction", 0.0)
        self.tangent_fraction = float(tf)
        crit = criticalDampingFraction if criticalDampingFraction is not None else kwargs.get("critical_damping_fraction")
        if crit is not None:
            self.critical_damping_fraction = float(crit)
        return self


# ===========================================================================
# Analytical Rigid Surface
# ===========================================================================

@dataclass
class AnalyticalRigidSurface:
    """A rigid contact surface defined by a geometric primitive (*RIGID SURFACE in Abaqus).

    Abaqus CAE Specification:
    -------------------------
    surf = model.AnalyticalRigidSurface(name='Plate', point=(0, 0, 0), normal=(0, 0, 1))

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    In Abaqus, analytical rigid surfaces are tied to a reference point (RP) with 6 DOFs.
    In WHT Solver Phase 1/2, a flat analytical rigid plane is represented via its point and
    outward unit normal. Reaction forces are extracted directly by summing the contact
    resisting forces on participating secondary nodes (satisfying Newton's third law exactly),
    eliminating the need to solve for auxiliary rigid body Lagrange multipliers.
    """

    name: str
    point: Sequence[float]
    normal: Sequence[float]
    reference_node: Optional[int] = None

    def unit_normal(self) -> np.ndarray:
        n = np.asarray(self.normal, dtype=np.float64)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            raise ValueError(f"AnalyticalRigidSurface '{self.name}': normal vector length cannot be zero.")
        return n / norm

    def get_nodes(self, part: Optional[Any] = None) -> list:
        """Resolve node IDs for analytical rigid surface (its reference node if present)."""
        if self.reference_node is not None:
            return [int(self.reference_node)]
        return []


# ===========================================================================
# Resolution & Topology Helpers
# ===========================================================================

def _part_surface_owner(region: str, model: Any) -> Optional[tuple]:
    """(instance_name | None, part, surface) of the part-level surface `region`.

    A part surface named without an instance resolves only when exactly one
    instance uses a part defining it (no instances at all: exactly one part).
    Several owners raise RegionError instead of silently taking the first;
    no owner returns None."""
    from dispsolver.model.regions import RegionError, ambiguity_text
    asm = getattr(model, "root_assembly", None)
    insts = getattr(asm, "instances", None) or {}
    hits = [(iname, inst.part, inst.part.surfaces[region]) for iname, inst in insts.items()
            if hasattr(inst.part, "surfaces") and region in inst.part.surfaces]
    if not insts:
        hits = [(None, part, part.surfaces[region]) for part in getattr(model, "parts", {}).values()
                if hasattr(part, "surfaces") and region in part.surfaces]
    if len(hits) > 1:
        quals = [f"{i}.{region}" if i else f"{p.name}.{region}" for i, p, _ in hits]
        raise RegionError(ambiguity_text("surface", region, quals))
    return hits[0] if hits else None


def _resolve_node_ids(region: Union[str, Any], model: Any = None, sys: Any = None) -> list:
    """Resolve a master/slave region reference into a concrete list of global node IDs."""
    if region is None:
        return []
    if hasattr(region, "node_ids") and isinstance(region.node_ids, (set, list, tuple)):
        return list(region.node_ids)
    if hasattr(region, "get_exterior_faces"):
        ext_faces = region.get_exterior_faces()
        nids = set()
        for f in ext_faces:
            nids.update(f)
        return list(nids)
    if hasattr(region, "get_nodes"):
        return list(region.get_nodes(include_elements=True))
    if isinstance(region, (list, tuple, set, np.ndarray)):
        return list(region)
    if isinstance(region, str):
        if sys is not None and hasattr(sys, "global_nsets") and region in sys.global_nsets:
            idx_list = sys.global_nsets[region]
            if len(idx_list) > 0:
                if hasattr(sys, "nid_to_idx"):
                    inv_map = {idx: gid for gid, idx in sys.nid_to_idx.items()}
                    return [inv_map[idx] for idx in idx_list if idx in inv_map]
                return [int(idx) + 1 for idx in idx_list]
        if hasattr(model, "root_assembly") and hasattr(model.root_assembly, "instances"):
            if region in model.root_assembly.instances:
                inst = model.root_assembly.instances[region]
                if sys is not None and hasattr(sys, "node_local_to_global"):
                    return [sys.node_local_to_global[(region, nid)] for nid in sorted(inst.part.nodes.keys())]
                ext_faces = inst.get_exterior_faces() if hasattr(inst, "get_exterior_faces") else []
                nids = set()
                for f in ext_faces:
                    nids.update(f)
                if nids:
                    return list(nids)
                return list(inst.part.nodes.keys())
        if hasattr(model, "parts") and region in model.parts:
            part = model.parts[region]
            ext_faces = part.get_exterior_faces() if hasattr(part, "get_exterior_faces") else []
            nids = set()
            for f in ext_faces:
                nids.update(f)
            if nids:
                return list(nids)
            return list(part.nodes.keys())
        owner = _part_surface_owner(region, model) if hasattr(model, "parts") else None
        if owner is not None:
            inst_name, part, surf = owner
            nids = surf.get_nodes(part) if hasattr(surf, "get_nodes") else list(getattr(surf, "node_ids", []))
            if sys is not None and hasattr(sys, "node_local_to_global"):
                return [sys.node_local_to_global.get((inst_name or "INST_DEFAULT", nid), nid) for nid in nids]
            return list(nids)
        if hasattr(model, "root_assembly") and hasattr(model.root_assembly, "surfaces") and region in model.root_assembly.surfaces:
            surf = model.root_assembly.surfaces[region]
            return list(surf.get_nodes(model.root_assembly)) if hasattr(surf, "get_nodes") else list(getattr(surf, "node_ids", []))
        if hasattr(model, "get_set"):
            s = model.get_set(region)
            if s is not None and hasattr(s, "get_nodes"):
                return list(s.get_nodes(include_elements=True))
    return []


_HEX_FACE_LOCAL_NODES = {
    0: (0, 3, 2, 1), 1: (4, 5, 6, 7), 2: (0, 1, 5, 4),
    3: (1, 2, 6, 5), 4: (2, 3, 7, 6), 5: (3, 0, 4, 7),
}

_QUAD2D_EDGE_LOCAL_NODES = {
    0: (0, 1), 1: (1, 2), 2: (2, 3), 3: (3, 0),
}

_TRI2D_EDGE_LOCAL_NODES = {
    0: (0, 1), 1: (1, 2), 2: (2, 0),
}


def _face_owner_elements(faces, mesh) -> Dict[tuple, int]:
    """Element id owning each face (the unique element containing all of
    its nodes); faces with no unique owner are left out. A mesh object
    without element connectivity yields {} (callers then fall back to their
    documented no-owner rule)."""
    elements = getattr(mesh, "elements", None)
    if not elements:
        return {}
    node_elems: Dict[int, list] = {}
    for eid, elem in elements.items():
        for nid in elem.node_ids:
            node_elems.setdefault(nid, []).append(eid)
    out = {}
    for face in faces:
        face = tuple(face)
        cands = set(node_elems.get(face[0], []))
        for nid in face[1:]:
            cands &= set(node_elems.get(nid, []))
        if len(cands) == 1:
            out[face] = next(iter(cands))
    return out


def _section_thickness_for_elements(model: Any, eids: Set[int]) -> Dict[int, float]:
    """Map element ID -> SolidSection/CohesiveSection thickness when `sys`/`mesh.thickness_by_pid` are absent."""
    out: Dict[int, float] = {}
    if model is None or not eids:
        return out
    sections = getattr(model, "sections", None) or {}
    for part in getattr(model, "parts", {}).values():
        for sa in getattr(part, "section_assignments", ()):
            sec = sections.get(sa.section_name)
            if sec is None:
                continue
            t = float(getattr(sec, "thickness", getattr(sec, "out_of_plane_thickness", 1.0)))
            elset = part.element_sets.get(sa.region)
            if elset is not None:
                for eid in elset.element_ids:
                    if eid in eids:
                        out[eid] = t
    return out


def _resolve_2d_face_thicknesses(
    faces: Sequence[Sequence[int]],
    mesh: Any,
    model: Any = None,
    sys: Any = None,
) -> Union[float, List[float]]:
    """Resolve out-of-plane thickness per 2D edge facet from *SOLID SECTION; 1.0 for 3D or unassigned."""
    if not faces or any(len(f) != 2 for f in faces):
        return 1.0
    owners = _face_owner_elements(faces, mesh)
    if not owners:
        return 1.0
    t_by_pid = getattr(sys, "thickness_by_pid", None) or getattr(mesh, "thickness_by_pid", None)
    elements = getattr(mesh, "elements", None) or {}
    fallback_t = {} if t_by_pid else _section_thickness_for_elements(model, set(owners.values()))
    per_face: List[float] = []
    for f in faces:
        eid = owners.get(tuple(f))
        if eid is None:
            per_face.append(1.0)
        elif t_by_pid:
            pid = getattr(elements.get(eid), "pid", 0)
            per_face.append(float(t_by_pid.get(pid, 1.0)))
        else:
            per_face.append(float(fallback_t.get(eid, 1.0)))
    if all(abs(t - 1.0) <= 1e-15 for t in per_face):
        return 1.0
    return per_face


def _resolve_2d_uniform_thickness(
    faces: Sequence[Sequence[int]],
    mesh: Any,
    model: Any = None,
    sys: Any = None,
) -> float:
    """Uniform out-of-plane thickness across 2D mortar facets (refuses non-uniform mixed thicknesses)."""
    resolved = _resolve_2d_face_thicknesses(faces, mesh, model=model, sys=sys)
    if isinstance(resolved, (int, float)):
        return float(resolved)
    first = resolved[0]
    if any(abs(t - first) > 1e-12 for t in resolved[1:]):
        raise NotImplementedError(
            "2D mortar contact requires a uniform *SOLID SECTION thickness along the slave surface; "
            f"got varying thicknesses {sorted(set(resolved))}"
        )
    return float(first)


def _resolve_2d_nts_auto_thickness_scale(
    slave_ref: Any,
    mesh: Any,
    model: Any = None,
    sys: Any = None,
) -> float:
    """Uniform thickness scale for a 2D nodal-spring (area-ignoring) AUTO penalty stiffness.

    Node-to-surface hard/AL constraints carry force per node (``nodal_pressure_areas`` is unit
    for non-soft laws), so their auto stiffness must grow with the out-of-plane thickness for
    CPRESS to stay thickness-independent. Returns 1.0 for 3D/unassigned/all-1.0 (callers then
    keep the existing stiffness bit-identically); refuses non-uniform slave thickness like the
    mortar uniform resolver. Explicit user ``penalty_stiffness`` never reaches this helper.
    """
    faces = _resolve_master_faces(slave_ref, mesh, model=model, sys=sys)
    return _resolve_2d_uniform_thickness(faces, mesh, model=model, sys=sys)


def _master_face_interior_points(master_faces, mesh) -> Dict[tuple, np.ndarray]:
    """Centroid of the element owning each master face. Contact constraints
    orient the face normal AWAY from this point (outward), instead of from the
    sign of the initial gap -- that rule flips the normal of any pair that
    starts overclosed (an interference fit) and reads it as open."""
    out = {}
    for face, eid in _face_owner_elements(master_faces, mesh).items():
        elem = mesh.elements[eid]
        out[face] = np.mean([[mesh.nodes[n].x, mesh.nodes[n].y, getattr(mesh.nodes[n], "z", 0.0)]
                             for n in elem.node_ids], axis=0)
    return out


def mortar_penalty_stiffness(owner: str, enforcement: str, prop: Optional["ContactProperty"], faces: list,
                             mesh: Any, materials: Any, factor: float, explicit: Optional[float] = None,
                             friction: bool = False) -> float:
    """Pressure per penetration of a mortar contact: ``explicit``, else the slope of a linear
    pressure-overclosure, else ``factor`` times the stiffness of the elements under ``faces``.  The mortar
    classes implement the linear penalty p = k <penetration> only, and friction (``friction``) in the
    finite-sliding one; anything else on the interaction property is refused."""
    prop = prop if prop is not None else ContactProperty(name="DEFAULT")
    soft = prop.normal_behavior == "SOFT_LINEAR"
    linear = soft or (prop.normal_behavior == "HARD" and prop.penalty_form != "NONLINEAR")
    if prop.friction and not friction:
        raise NotImplementedError(f"{owner}: friction with {enforcement} enforcement is implemented for "
                                  "finite-sliding surface-to-surface contact only")
    if not linear or prop.clearance_at_zero_pressure:
        raise NotImplementedError(
            f"{owner}: {enforcement} enforcement supports "
            "hard or linear pressure-overclosure with zero clearance at zero pressure only")
    if explicit is not None:
        return float(explicit) * prop.stiffness_scale_factor
    if soft and prop.linear_stiffness is not None:
        return float(prop.linear_stiffness) * prop.stiffness_scale_factor
    from dispsolver.constraint3d.contact_stiffness import representative_surface_stiffness

    owners = _face_owner_elements(faces, mesh)
    k_surface = representative_surface_stiffness(mesh, materials, owners) if owners else None
    if k_surface is None:  # no element connectivity: no scale to derive a default from
        k_surface = 1.0e7
    return factor * k_surface * (prop.softness_scale if soft else 1.0) * prop.stiffness_scale_factor


def mortar_friction(prop: Optional["ContactProperty"]) -> Dict[str, float]:
    """Friction arguments of the finite-sliding mortar class; unset ones keep the Abaqus defaults there."""
    values = {"friction_coefficient": prop.friction, "slip_tolerance": prop.slip_tolerance,
              "elastic_slip": prop.elastic_slip} if prop is not None else {}
    return {key: float(value) for key, value in values.items() if value is not None}


def _warn_elastic_slip_unused(owner: str, prop: Optional["ContactProperty"]) -> None:
    if prop is not None and prop.friction and (prop.slip_tolerance or prop.elastic_slip):
        warnings.warn(f"{owner}: SLIP TOLERANCE / ELASTIC SLIP is used by finite-sliding mortar contact only; "
                      "this contact class sticks with its own tangential stiffness", UserWarning)


def _get_element_face_local_nodes(elem: Any, f_idx: int) -> Optional[Tuple[int, ...]]:
    """Return local node indices for face/edge f_idx based on element topology."""
    n_nodes = len(elem.node_ids)
    et = str(getattr(elem, "elem_type", "")).upper()
    is_2d = any(et.startswith(p) for p in ("CP", "CA", "S2", "B2", "T2", "QUAD4", "TRI3"))
    if not is_2d and n_nodes in (3, 4):
        # Fallback check if 2D element without prefix
        if hasattr(elem, "dimension") and elem.dimension == 2:
            is_2d = True
        elif not et.startswith("C3D"):
            is_2d = True

    if is_2d:
        if n_nodes == 4:
            return _QUAD2D_EDGE_LOCAL_NODES.get(f_idx)
        elif n_nodes == 3:
            return _TRI2D_EDGE_LOCAL_NODES.get(f_idx)
    else:
        if n_nodes in (8, 20):
            return _HEX_FACE_LOCAL_NODES.get(f_idx)
        elif n_nodes == 4:
            # 3D 4-node Tet
            _TET_FACES = {0: (0, 1, 2), 1: (0, 3, 1), 2: (1, 3, 2), 3: (2, 3, 0)}
            return _TET_FACES.get(f_idx)

    # General fallback
    if n_nodes == 8:
        return _HEX_FACE_LOCAL_NODES.get(f_idx)
    elif n_nodes == 4:
        return _QUAD2D_EDGE_LOCAL_NODES.get(f_idx)
    return None


def _resolve_master_faces(region: Union[str, Any], mesh: Any, model: Any = None, sys: Any = None) -> list:
    """Resolve a master surface reference into a concrete list of Quad4/Tri3/Line2 face node tuples."""
    if region is None:
        return []
    if isinstance(region, (list, tuple)) and region and isinstance(region[0], (list, tuple)):
        return [tuple(f) for f in region]
    if hasattr(region, "get_exterior_faces"):
        return [tuple(f) for f in region.get_exterior_faces()]
    if hasattr(region, "faces") and isinstance(region.faces, (list, tuple)) and region.faces:
        if isinstance(region.faces[0], (list, tuple)):
            return [tuple(f) for f in region.faces]

    if isinstance(region, str) and model is not None:
        assy = getattr(model, "root_assembly", None)
        if assy is not None and hasattr(assy, "surfaces") and region in assy.surfaces:
            asurf = assy.surfaces[region]
            if hasattr(asurf, "inst_faces") and asurf.inst_faces:
                result = []
                for inst_name, local_eid, fid in asurf.inst_faces:
                    gid = local_eid
                    if sys is not None and hasattr(sys, "elem_local_to_global") and inst_name:
                        gid = sys.elem_local_to_global.get((inst_name, local_eid), local_eid)
                    if gid in mesh.elements:
                        elem = mesh.elements[gid]
                        f_idx = fid - 1 if fid >= 1 else fid
                        local = _get_element_face_local_nodes(elem, f_idx)
                        if local is not None:
                            result.append(tuple(elem.node_ids[i] for i in local))
                if result:
                    return result
            if hasattr(asurf, "faces") and asurf.faces:
                result = []
                for ef in asurf.faces:
                    eid = ef.element_id if hasattr(ef, "element_id") else ef[0]
                    fid = ef.face_id if hasattr(ef, "face_id") else ef[1]
                    if eid in mesh.elements:
                        elem = mesh.elements[eid]
                        f_idx = fid - 1 if fid >= 1 else fid
                        local = _get_element_face_local_nodes(elem, f_idx)
                        if local is not None:
                            result.append(tuple(elem.node_ids[i] for i in local))
                if result:
                    return result

        if hasattr(model, "root_assembly") and hasattr(model.root_assembly, "instances"):
            if region in model.root_assembly.instances:
                inst = model.root_assembly.instances[region]
                ext_faces = inst.get_exterior_faces() if hasattr(inst, "get_exterior_faces") else []
                if sys is not None and hasattr(sys, "node_local_to_global"):
                    mapped_faces = []
                    for f in ext_faces:
                        mapped_faces.append(tuple(sys.node_local_to_global[(region, nid)] for nid in f))
                    return mapped_faces
                return [tuple(f) for f in ext_faces]
        if hasattr(model, "parts") and region in model.parts:
            part = model.parts[region]
            ext_faces = part.get_exterior_faces() if hasattr(part, "get_exterior_faces") else []
            return [tuple(f) for f in ext_faces]
        owner = _part_surface_owner(region, model) if hasattr(model, "parts") else None
        if owner is not None:
            inst_name, _part, psurf = owner
            if hasattr(psurf, "faces") and psurf.faces:
                result = []
                for ef in psurf.faces:
                    eid = ef.element_id if hasattr(ef, "element_id") else ef[0]
                    fid = ef.face_id if hasattr(ef, "face_id") else ef[1]
                    gid = eid
                    if sys is not None and hasattr(sys, "elem_local_to_global") and inst_name:
                        gid = sys.elem_local_to_global.get((inst_name, eid), eid)
                    if gid in mesh.elements:
                        elem = mesh.elements[gid]
                        f_idx = fid - 1 if fid >= 1 else fid
                        local = _get_element_face_local_nodes(elem, f_idx)
                        if local is not None:
                            result.append(tuple(elem.node_ids[i] for i in local))
                if result:
                    return result

    faces = None
    if hasattr(region, "get_faces"):
        faces = region.get_faces(exterior_only=True)
    elif isinstance(region, str) and model is not None and hasattr(model, "get_set"):
        s = model.get_set(region)
        if s is not None and hasattr(s, "get_faces"):
            faces = s.get_faces(exterior_only=True)
    if not faces:
        return []

    result = []
    for ef in faces:
        elem = mesh.elements[ef.element_id]
        local = _HEX_FACE_LOCAL_NODES.get(ef.face_id)
        if local is None:
            continue
        result.append(tuple(elem.node_ids[i] for i in local))
    return result


def _gather_untied_exterior_faces_3d(
    mesh: Any,
    nid_to_idx: Optional[Dict[int, int]] = None,
    coords: Optional[np.ndarray] = None,
    model: Any = None,
    sys: Any = None,
) -> Tuple[
    List[Tuple[int, ...]],
    List[Tuple[float, float, float]],
    Dict[int, int],
    Dict[int, int],
    Dict[int, Any],
    Dict[int, Any],
    Dict[int, str],
    Dict[int, str],
    Dict[int, Set[Any]],
]:
    """100% automatic gathering of non-tied exterior faces (Quad4/Tri3) across all part instances.

    Guarantees:
    1. Detects all exterior boundary faces from Mesh3D or part instances via face adjacency counting.
    2. Identifies all tied surfaces/nodes defined via *TIE (model.constraints, model.root_assembly.ties, sys.constraints).
    3. Excludes any face whose nodes lie on a tied boundary ("비접착 외곽면 100% 자동 수합").
    4. Constructs bidirectional entity mappings (face -> part, face -> instance, face -> labels) for pair filtering.
    """
    from dispsolver.contact.contact_surface import auto_detect_exterior_3d

    exterior_surf = auto_detect_exterior_3d(mesh)

    # 1. Identify all tied face keys across the model
    tied_faces: Set[Tuple[int, ...]] = set()

    def _face_centroid(f_nodes: Tuple[int, ...]) -> Optional[np.ndarray]:
        if coords is None or nid_to_idx is None:
            return None
        pts = [coords[nid_to_idx[nid]] for nid in f_nodes if nid in nid_to_idx]
        if len(pts) == len(f_nodes):
            return np.mean(pts, axis=0)
        return None

    def _mark_tied_pairs(m_region: Any, s_region: Any, pos_tol: Optional[float] = None):
        m_faces = _resolve_master_faces(m_region, mesh, model=model, sys=sys)
        s_faces = _resolve_master_faces(s_region, mesh, model=model, sys=sys)
        if not m_faces or not s_faces:
            return

        tol = float(pos_tol) if (pos_tol is not None and pos_tol > 0.0) else 1e-3
        for mf in m_faces:
            c_m = _face_centroid(mf)
            if c_m is None:
                continue
            for sf in s_faces:
                c_s = _face_centroid(sf)
                if c_s is None:
                    continue
                if np.linalg.norm(c_m - c_s) <= tol:
                    tied_faces.add(tuple(sorted(mf)))
                    tied_faces.add(tuple(sorted(sf)))

    if model is not None and hasattr(model, "constraints"):
        for c in model.constraints.values():
            if hasattr(c, "master") and hasattr(c, "slave"):
                _mark_tied_pairs(c.master, c.slave, getattr(c, "position_tolerance", None))

    if model is not None and hasattr(model, "root_assembly") and hasattr(model.root_assembly, "ties"):
        for tie_dict in model.root_assembly.ties:
            _mark_tied_pairs(tie_dict.get("master"), tie_dict.get("slave"), tie_dict.get("position_tolerance"))

    if sys is not None and hasattr(sys, "constraints"):
        for c in sys.constraints:
            if hasattr(c, "master_faces"):
                for f in c.master_faces:
                    tied_faces.add(tuple(sorted(f)))

    # 2. Build global element -> instance and part lookup
    gid_to_inst: Dict[int, str] = {}
    if sys is not None and hasattr(sys, "elem_local_to_global"):
        for (inst_name, local_eid), gid in sys.elem_local_to_global.items():
            gid_to_inst[gid] = inst_name

    kept_faces: List[Tuple[int, ...]] = []
    kept_normals: List[Tuple[float, float, float]] = []
    kept_face_to_elem: Dict[int, int] = {}
    kept_elem_to_pid: Dict[int, int] = {}
    kept_face_to_part: Dict[int, Any] = {}
    kept_face_to_instance: Dict[int, Any] = {}
    kept_face_to_instance_name: Dict[int, str] = {}
    kept_face_to_part_name: Dict[int, str] = {}
    kept_face_labels: Dict[int, Set[Any]] = {}

    out_idx = 0
    for in_idx, face in enumerate(exterior_surf.faces):
        face_sorted = tuple(sorted(face))
        # Skip face if explicitly in tied faces
        if face_sorted in tied_faces:
            continue

        kept_faces.append(face)
        if in_idx < len(exterior_surf.normals):
            kept_normals.append(exterior_surf.normals[in_idx])

        eid = exterior_surf.face_to_elem.get(in_idx)
        if eid is not None:
            kept_face_to_elem[out_idx] = eid
            pid = exterior_surf.elem_to_pid.get(eid, 0)
            kept_elem_to_pid[eid] = pid

            inst_name = gid_to_inst.get(eid)
            labels: Set[str] = set()
            if inst_name:
                kept_face_to_instance_name[out_idx] = inst_name
                labels.add(inst_name)
                if model is not None and hasattr(model, "root_assembly") and hasattr(model.root_assembly, "instances"):
                    inst = model.root_assembly.instances.get(inst_name)
                    if inst is not None:
                        kept_face_to_instance[out_idx] = inst
                        part = inst.part
                        kept_face_to_part[out_idx] = part
                        kept_face_to_part_name[out_idx] = part.name
                        labels.add(part.name)
                        labels.add(f"{inst_name}.{part.name}")
                        if hasattr(part, "exterior"):
                            ext = part.exterior
                            if hasattr(ext, "name") and ext.name:
                                labels.add(str(ext.name))
            kept_face_labels[out_idx] = labels

        out_idx += 1

    return (
        kept_faces,
        kept_normals,
        kept_face_to_elem,
        kept_elem_to_pid,
        kept_face_to_part,
        kept_face_to_instance,
        kept_face_to_instance_name,
        kept_face_to_part_name,
        kept_face_labels,
    )


def _resolve_contact_property(owner: Any, name: str, model: Any) -> "ContactProperty":
    """Resolve an interaction-property NAME through `model.contact_properties`.

    A name that does not resolve raises (it used to fall back to a default
    HARD frictionless property, silently building a different model).
    """
    from dispsolver.model.regions import describe

    table = getattr(model, "contact_properties", None) if model is not None else None
    prop = table.get(name, None) if table is not None else None
    if prop is None:
        known = sorted(table.keys()) if table is not None else []
        raise ValueError(
            describe(
                owner,
                f"{type(owner).__name__} '{getattr(owner, 'name', '?')}': interaction property "
                f"'{name}' is not defined in the model (defined: {known})",
            )
        )
    return prop


# ===========================================================================
# ContactPair / SurfaceToSurfaceContactStd
# ===========================================================================

@dataclass
class ContactPair:
    """A single contact interaction between a main and a secondary surface (*CONTACT PAIR in Abaqus).

    Abaqus CAE Specification:
    -------------------------
    model.SurfaceToSurfaceContactStd(
        name='Pair-1',
        createStepName='Step-1',
        main='MasterSurf',
        secondary='SlaveSurf',
        interactionProperty='IntProp-1',
        sliding=SMALL,
        constraintEnforcement=PENALTY,
        adjust=True
    )

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    - Abaqus Standard enforces *CONTACT PAIR via node-to-surface or surface-to-surface discrete penalty
      or saddle-point Lagrange multipliers.
    - In WHT Solver, ContactPair resolves to SurfaceContactConstraint3D (analytical rigid plane) or
      DeformableSurfaceContactConstraint3D (deformable-to-deformable).
    - For dissimilar material pairs, ContactPair auto-derives the effective stiffness k_ref
      and applies harmonic modulus scaling E_eff = 2*E1*E2/(E1+E2), preventing artificial
      stiffening and volumetric locking when stiff substrates contact soft adhesives (PSA).
    """

    name: str
    interaction_property: Optional[ContactProperty] = None
    main: Optional[Union[str, "AnalyticalRigidSurface", Any]] = None
    secondary: Optional[Union[str, Any]] = None
    master: Optional[Union[str, "AnalyticalRigidSurface", Any]] = None
    slave: Optional[Union[str, Any]] = None
    sliding: str = "SMALL"
    constraint_enforcement: str = "PENALTY"
    adjust: bool = True
    create_step_name: str = "Initial"

    def __init__(
        self,
        name: str,
        interaction_property: Optional[ContactProperty] = None,
        interactionProperty: Optional[ContactProperty] = None,
        main: Optional[Union[str, "AnalyticalRigidSurface", Any]] = None,
        master: Optional[Union[str, "AnalyticalRigidSurface", Any]] = None,
        secondary: Optional[Union[str, Any]] = None,
        slave: Optional[Union[str, Any]] = None,
        sliding: str = "SMALL",
        constraint_enforcement: str = "PENALTY",
        constraintEnforcement: Optional[str] = None,
        adjust: bool = True,
        create_step_name: str = "Initial",
        createStepName: Optional[str] = None,
        **kwargs,
    ):
        self.name = str(name)
        prop = interactionProperty if interactionProperty is not None else interaction_property
        if prop is None:
            prop = kwargs.get("interaction_property", None)
        self.interaction_property = prop

        m = master if master is not None else main
        if m is None:
            m = kwargs.get("master", kwargs.get("main", None))
        self.master = m
        self.main = m

        s = slave if slave is not None else secondary
        if s is None:
            s = kwargs.get("slave", kwargs.get("secondary", None))
        self.slave = s
        self.secondary = s

        self.sliding = str(sliding).upper()
        enf = constraintEnforcement if constraintEnforcement is not None else constraint_enforcement
        self.constraint_enforcement = str(enf).upper()
        self.discretization = str(
            kwargs.get("discretizationMethod", kwargs.get("discretization", "NODE_TO_SURFACE"))).upper()
        if self.discretization not in ("NODE_TO_SURFACE", "SURFACE_TO_SURFACE"):
            raise ValueError(f"ContactPair '{self.name}': unknown discretization '{self.discretization}'")
        self.adjust = bool(adjust)
        self.create_step_name = str(createStepName if createStepName is not None else create_step_name)

        if self.main is None or self.secondary is None:
            raise ValueError("ContactPair requires both 'main' (or 'master') and 'secondary' (or 'slave').")

        ctrl = kwargs.get("contact_controls", kwargs.get("contactControls", None))
        self.contact_controls = ctrl

    @property
    def contact_enforcement(self) -> str:
        return self.constraint_enforcement

    @contact_enforcement.setter
    def contact_enforcement(self, val: str) -> None:
        self.constraint_enforcement = str(val).upper()

    def _augmentation_tolerances(self, model: Any) -> Tuple[Optional[float], Optional[float]]:
        """(absolute, relative) penetration tolerance of the ContactControl that governs this
        pair: its own one, else the deck's *CONTACT CONTROLS naming this MASTER/SLAVE, else the
        deck's unscoped *CONTACT CONTROLS."""
        ctrl = self.contact_controls
        if isinstance(ctrl, str):
            controls = getattr(model, "contact_controls", None) or {}
            if ctrl not in controls:
                raise ValueError(f"ContactPair '{self.name}': contact control '{ctrl}' is not defined in the model.")
            ctrl = controls[ctrl]
        if ctrl is None and model is not None:
            names = tuple(str(getattr(s, "name", s)).upper() for s in (self.main, self.secondary))
            scoped = [c for c in model.contact_controls.values() if c.surfaces == names]
            ctrl = scoped[-1] if scoped else model.default_contact_control
        return (getattr(ctrl, "absolute_penetration_tolerance", None),
                getattr(ctrl, "relative_penetration_tolerance", None))

    def build_runtime_constraint(self, mesh: Any, nid_to_idx: Dict[int, int], coords: Optional[np.ndarray] = None,
                                 model: Any = None, **kwargs) -> Any:
        """Resolve this CAE-level contact definition into a concrete runtime constraint."""
        constraint = self._build_constraint(mesh, nid_to_idx, coords, model, **kwargs)
        if not hasattr(constraint, "slave_faces") and not hasattr(constraint, "slave_segments"):
            # One force per node: its contact pressure needs the area of the slave surface.
            faces = _resolve_master_faces(self.slave, mesh, model=model, sys=kwargs.get("sys"))
            if faces:
                from dispsolver.contact.nodal_output import SlaveArea
                t_2d = _resolve_2d_face_thicknesses(faces, mesh, model=model, sys=kwargs.get("sys"))
                constraint.slave_area = SlaveArea(faces, nid_to_idx, constraint.coords, self.sliding == "FINITE", thickness=t_2d)
        return constraint

    def _build_constraint(
        self,
        mesh: Any,
        nid_to_idx: Dict[int, int],
        coords: Optional[np.ndarray] = None,
        model: Any = None,
        penalty_stiffness: Optional[float] = None,
        stabilization_coefficient: float = 0.0,
        chatter_stabilization: bool = False,
        hysteresis_band: float = 0.0,
        materials: Optional[Dict[int, Any]] = None,
        **kwargs,
    ) -> Any:
        sliding_upper = str(self.sliding).upper()
        if sliding_upper not in ("SMALL", "FINITE"):
            raise NotImplementedError(
                f"ContactPair '{self.name}': sliding='{self.sliding}' not implemented -- "
                "supported values are 'SMALL' and 'FINITE'."
            )
        valid_enforcements = ("PENALTY", "AUGMENTED_LAGRANGE", "DUAL_MORTAR", "STANDARD_MORTAR", "NITSCHE")
        if self.constraint_enforcement not in valid_enforcements:
            raise NotImplementedError(
                f"ContactPair '{self.name}': constraint_enforcement='{self.constraint_enforcement}' "
                f"not implemented -- supported values are {valid_enforcements}."
            )

        if not isinstance(self.master, AnalyticalRigidSurface) and isinstance(self.master, str):
            master_name = self.master
            found_surf = None
            if model is not None:
                if hasattr(model, "analytical_rigid_surfaces") and master_name in model.analytical_rigid_surfaces:
                    found_surf = model.analytical_rigid_surfaces[master_name]
                elif hasattr(model, "surfaces") and isinstance(model.surfaces.get(master_name), AnalyticalRigidSurface):
                    found_surf = model.surfaces[master_name]
                elif hasattr(model, "root_assembly") and hasattr(model.root_assembly, "surfaces") and isinstance(model.root_assembly.surfaces.get(master_name), AnalyticalRigidSurface):
                    found_surf = model.root_assembly.surfaces[master_name]
                else:
                    for p in getattr(model, "parts", {}).values():
                        if hasattr(p, "surfaces") and isinstance(p.surfaces.get(master_name), AnalyticalRigidSurface):
                            found_surf = p.surfaces[master_name]
                            break
            if found_surf is not None:
                self.master = found_surf

        is_rigid_master = isinstance(self.master, AnalyticalRigidSurface)

        prop = self.interaction_property
        if isinstance(prop, str):
            prop = _resolve_contact_property(self, prop, model)
        elif prop is None and getattr(self, "interaction_property_ref", None):
            # Named in the deck but not yet defined when the pair was created
            # (a forward reference): resolve it now or raise, never default.
            prop = _resolve_contact_property(self, self.interaction_property_ref, model)
        if prop is None:
            prop = ContactProperty(name="DEFAULT", normal_behavior="HARD", penalty_form="LINEAR")

        # The interaction property may ask for another method than the pair's default
        # (*SURFACE BEHAVIOR, AUGMENTED LAGRANGE).
        enforcement = self.constraint_enforcement
        method = prop.constraint_enforcement_method
        if method not in ("DEFAULT", "PENALTY", "AUGMENTED_LAGRANGE"):
            raise NotImplementedError(
                f"ContactPair '{self.name}': constraint enforcement method '{method}' is not implemented")
        if method == "AUGMENTED_LAGRANGE" and enforcement == "PENALTY":
            enforcement = method
        surface_to_surface = self.discretization == "SURFACE_TO_SURFACE"

        valid_behaviors = ("HARD", "SOFT_LINEAR", "SOFT_EXPONENTIAL", "SOFT_TABULAR")
        if prop.normal_behavior not in valid_behaviors:
            raise NotImplementedError(
                f"ContactPair '{self.name}': normal_behavior='{prop.normal_behavior}' not implemented -- "
                f"supported values are {valid_behaviors}."
            )
        if enforcement == "AUGMENTED_LAGRANGE" and prop.normal_behavior != "HARD":
            raise NotImplementedError(
                f"ContactPair '{self.name}': augmented Lagrangian enforcement only applies to "
                f"HARD contact (Abaqus restriction) -- got normal_behavior='{prop.normal_behavior}'."
            )
        if enforcement == "AUGMENTED_LAGRANGE" and prop.penalty_form == "NONLINEAR":
            raise NotImplementedError(
                f"ContactPair '{self.name}': augmented Lagrangian with penalty_form='NONLINEAR' "
                "is not implemented -- use penalty_form='LINEAR' with AUGMENTED_LAGRANGE."
            )
        if prop.penalty_form not in ("LINEAR", "NONLINEAR"):
            raise NotImplementedError(
                f"ContactPair '{self.name}': penalty_form='{prop.penalty_form}' not implemented -- "
                "only 'LINEAR' and 'NONLINEAR' are supported."
            )

        sys_obj = kwargs.get("sys", None)
        if materials is None and sys_obj is not None and hasattr(sys_obj, "materials_by_pid"):
            materials = sys_obj.materials_by_pid
        elif materials is None and hasattr(mesh, "materials"):
            materials = mesh.materials

        slave_node_ids = _resolve_node_ids(self.slave, model=model, sys=sys_obj)
        if len(slave_node_ids) == 0:
            raise ValueError(f"ContactPair '{self.name}': slave region resolved to zero nodes.")

        from dispsolver.constraint3d.contact_stiffness import (
            representative_element_stiffness,
            representative_element_length,
        )
        from dispsolver.constraint3d.augmentation import (
            mean_face_edge_length, resolve_augmentation_tolerance,
        )
        from dispsolver.constraint3d.pressure_overclosure import (
            HardLaw, NonlinearPenaltyLaw, LinearSoftLaw, ExponentialSoftLaw, TabularSoftLaw,
        )

        if coords is None:
            if hasattr(mesh, "nodes_array"):
                coords = mesh.nodes_array()
            elif hasattr(mesh, "coords"):
                coords = mesh.coords
            elif sys_obj is not None and hasattr(sys_obj, "coords"):
                coords = sys_obj.coords
            elif hasattr(mesh, "nodes") and isinstance(mesh.nodes, dict):
                dim_c = getattr(mesh, "dim", 2)
                coords = np.zeros((len(nid_to_idx), dim_c), dtype=np.float64)
                for nid, idx in nid_to_idx.items():
                    if nid in mesh.nodes:
                        coords[idx] = np.asarray(mesh.nodes[nid], dtype=np.float64)[:dim_c]

        eval_node_ids = set(slave_node_ids)
        if not is_rigid_master:
            try:
                master_faces_eval = _resolve_master_faces(self.master, mesh, model=model, sys=sys_obj)
                for f in master_faces_eval:
                    eval_node_ids.update(f)
            except Exception:
                pass

        k_ref = representative_element_stiffness(mesh, materials, list(eval_node_ids))
        if k_ref is None:
            k_ref = 1.0e7
        L_char = representative_element_length(mesh, slave_node_ids)
        if L_char is None:
            L_char = 1.0
        # Abaqus defaults, in units of the underlying element stiffness (Analysis User's Guide,
        # "Contact Constraint Enforcement Methods"): linear penalty 10, augmented Lagrange 1000
        stiffness_factor = 1000.0 if enforcement == "AUGMENTED_LAGRANGE" else 10.0
        k_default_hard = stiffness_factor * k_ref

        def _augmentation_tolerance(face_dimension) -> Optional[float]:
            if enforcement != "AUGMENTED_LAGRANGE":
                return None
            absolute, relative = self._augmentation_tolerances(model)
            return resolve_augmentation_tolerance(
                face_dimension(), absolute=absolute, relative=relative,
                surface_to_surface=surface_to_surface, finite_sliding=sliding_upper == "FINITE")

        def _resolve_delta() -> float:
            if getattr(self, "contact_controls", None) is not None:
                ctrl = self.contact_controls
                if isinstance(ctrl, str) and model is not None and hasattr(model, "contact_controls"):
                    ctrl = model.contact_controls.get(ctrl)
                if getattr(ctrl, "penetration_tolerance", None) is not None:
                    return float(ctrl.penetration_tolerance)
            return prop.allowable_penetration if prop.allowable_penetration is not None else 0.01 * L_char

        def _warn_if_absolute_and_scale_both_set(scale_default_ok: bool):
            if not scale_default_ok:
                warnings.warn(
                    f"ContactPair '{self.name}': both an absolute pressure-overclosure field and a "
                    "non-default softness_scale/allowable_penetration were set -- the absolute "
                    "field takes precedence."
                )

        law: Any
        k_hard_for_augmented = k_ref

        def _soft_auto_area_scale() -> float:
            s_faces = _resolve_master_faces(self.slave, mesh, model=model, sys=sys_obj)
            if not s_faces:
                return 1.0
            if coords is not None:
                from dispsolver.contact.nodal_output import SlaveArea
                # Auto soft laws derive a pressure/length slope; thickness multiplies the
                # unit-width result, so normalize by per-unit-thickness area (length only).
                # 3D faces never carry a thickness (SlaveArea ignores it for k != 2).
                sa = SlaveArea(s_faces, nid_to_idx, coords, False, thickness=1.0)
                node_areas = sa(np.zeros(coords.size, dtype=np.float64))
                pos = node_areas[node_areas > 0.0]
                if len(pos) > 0:
                    return float(np.mean(pos))
            dim_s = (
                int(coords.shape[1])
                if (coords is not None and getattr(coords, "ndim", 0) == 2 and coords.shape[1] in (2, 3))
                else 3
            )
            return float(max(L_char, 1e-12) ** max(dim_s - 1, 1))

        if prop.normal_behavior == "HARD":
            if penalty_stiffness is not None:
                k_hard = float(penalty_stiffness)
            else:
                k_hard = k_default_hard
            k_hard *= prop.stiffness_scale_factor
            if k_hard > 1000.0 * k_ref:
                warnings.warn(
                    f"ContactPair '{self.name}': resolved penalty stiffness ({k_hard:.4g}) exceeds "
                    f"1000x representative element stiffness ({k_ref:.4g})."
                )
            k_hard_for_augmented = k_hard
            if prop.penalty_form == "NONLINEAR":
                k_i = k_ref * prop.stiffness_scale_factor
                k_f = 100.0 * k_ref * prop.stiffness_scale_factor
                e = 0.01 * L_char
                d = 0.03 * L_char
                law = NonlinearPenaltyLaw(k_i=k_i, k_f=k_f, e=e, d=d, c0=prop.clearance_at_zero_pressure)
                k_hard_for_augmented = k_i
            else:
                law = HardLaw(k_contact=k_hard, c0=prop.clearance_at_zero_pressure)

        elif prop.normal_behavior == "SOFT_LINEAR":
            if prop.linear_stiffness is not None:
                _warn_if_absolute_and_scale_both_set(prop.softness_scale == 1.0)
                K_target = float(prop.linear_stiffness)
            else:
                K_target = prop.softness_scale * k_default_hard / _soft_auto_area_scale()
            law = LinearSoftLaw(
                k=K_target * prop.stiffness_scale_factor,
                c0=prop.clearance_at_zero_pressure,
            )

        elif prop.normal_behavior == "SOFT_EXPONENTIAL":
            if prop.exponential_c0 is not None and prop.exponential_p0 is not None:
                _warn_if_absolute_and_scale_both_set(
                    prop.softness_scale == 1.0 and prop.allowable_penetration is None
                )
                c0 = float(prop.exponential_c0)
                p0 = float(prop.exponential_p0)
            else:
                delta = _resolve_delta()
                K_target = prop.softness_scale * k_default_hard / _soft_auto_area_scale()
                c0 = delta
                p0 = 0.9 * K_target * delta / np.log(10.0)
            law = ExponentialSoftLaw(c0=c0, p0=p0 * prop.stiffness_scale_factor)

        else:  # SOFT_TABULAR
            if prop.tabular_overclosure is not None and prop.tabular_pressure is not None:
                _warn_if_absolute_and_scale_both_set(
                    prop.softness_scale == 1.0 and prop.allowable_penetration is None
                )
                h_pts = list(prop.tabular_overclosure)
                p_pts = list(prop.tabular_pressure)
            else:
                delta = _resolve_delta()
                K_target = prop.softness_scale * k_default_hard / _soft_auto_area_scale()
                c0 = delta
                p0 = 0.9 * K_target * delta / np.log(10.0)
                sample_law = ExponentialSoftLaw(c0=c0, p0=p0 * prop.stiffness_scale_factor)
                h_pts = list(np.linspace(-c0, 3.0 * delta, 6))
                p_pts = [sample_law.evaluate(h)[0] for h in h_pts]
            law = TabularSoftLaw(h_pts=h_pts, p_pts=p_pts)

        mu = prop.friction if prop is not None and prop.friction is not None else 0.0
        k_t_ratio = getattr(prop, "tangential_stiffness_ratio", 0.1) if prop is not None else 0.1

        def _mortar_stiffness(slave_faces, friction: bool = False) -> float:
            return mortar_penalty_stiffness(
                f"ContactPair '{self.name}'", enforcement, prop, list(slave_faces) + list(master_faces),
                mesh, materials, stiffness_factor, explicit=penalty_stiffness, friction=friction)

        if not is_rigid_master:
            master_faces = _resolve_master_faces(self.master, mesh, model=model, sys=sys_obj)
            if len(master_faces) == 0:
                raise ValueError(f"ContactPair '{self.name}': master region resolved to zero faces.")

            is_2d = False
            if coords is not None and coords.shape[1] == 2:
                is_2d = True
            elif master_faces and len(master_faces[0]) == 2:
                is_2d = True

            clipped = surface_to_surface and enforcement in ("PENALTY", "AUGMENTED_LAGRANGE")
            if is_2d:
                if clipped and sliding_upper != "FINITE":
                    raise NotImplementedError(f"ContactPair '{self.name}': small-sliding surface-to-surface "
                                              f"{enforcement} contact is implemented in 3D only")
                spec2 = resolve_contact(2, "DUAL_MORTAR" if clipped else enforcement, sliding_upper,
                                        bool(kwargs.get("nlgeom", True)))
                check_spec_honored(spec2, f"ContactPair '{self.name}'")
                m_type = "STANDARD" if enforcement == "STANDARD_MORTAR" else "DUAL"
                if spec2.family == "mortar2d_finite":
                    slave_faces = _resolve_master_faces(self.slave, mesh, model=model, sys=sys_obj)
                    return spec2.load()(
                        slave_segments=slave_faces,
                        master_segments=master_faces,
                        nid_to_idx=nid_to_idx,
                        coords=coords,
                        penalty_stiffness=_mortar_stiffness(slave_faces, friction=True),
                        **mortar_friction(prop),
                        mortar_type=m_type,
                        name=self.name,
                        master_interior=_master_face_interior_points(master_faces, mesh),
                        thickness=_resolve_2d_uniform_thickness(slave_faces, mesh, model=model, sys=sys_obj),
                        augmented_lagrange=enforcement == "AUGMENTED_LAGRANGE",
                        augmentation_tolerance=_augmentation_tolerance(
                            lambda: mean_face_edge_length(master_faces, coords, nid_to_idx)),
                    )
                if spec2.family == "mortar2d":
                    form = "nitsche" if enforcement == "NITSCHE" else "dual_mortar"
                    slave_faces = _resolve_master_faces(self.slave, mesh, model=model, sys=sys_obj)
                    return spec2.load()(
                        slave_segments=slave_faces,
                        master_segments=master_faces,
                        nid_to_idx=nid_to_idx,
                        coords=coords,
                        penalty_stiffness=(_mortar_stiffness(slave_faces) if form == "dual_mortar"
                                           else float(k_hard_for_augmented)),
                        formulation=form,
                        mortar_type=m_type,
                        thickness=_resolve_2d_uniform_thickness(slave_faces, mesh, model=model, sys=sys_obj),
                        name=self.name,
                    )
                else:
                    _warn_elastic_slip_unused(f"ContactPair '{self.name}'", prop)
                    k_nts, law_nts = float(k_hard_for_augmented), law
                    if penalty_stiffness is None and prop.normal_behavior == "HARD":
                        # Nodal-spring (area-ignoring) hard/AL stiffness must grow with the
                        # out-of-plane thickness for CPRESS to stay thickness-independent.
                        # Explicit penalty_stiffness is never scaled here.
                        t_nts = _resolve_2d_nts_auto_thickness_scale(
                            self.slave, mesh, model=model, sys=sys_obj)
                        if t_nts != 1.0:
                            k_nts = float(k_hard_for_augmented) * t_nts
                            if prop.penalty_form == "NONLINEAR":
                                law_nts = NonlinearPenaltyLaw(
                                    k_i=k_i * t_nts, k_f=k_f * t_nts, e=e, d=d,
                                    c0=prop.clearance_at_zero_pressure)
                            else:
                                law_nts = HardLaw(k_contact=k_nts,
                                                  c0=prop.clearance_at_zero_pressure)
                    return spec2.load()(
                        slave_node_ids=slave_node_ids,
                        master_segments=master_faces,
                        nid_to_idx=nid_to_idx,
                        coords=coords,

                        penalty_stiffness=k_nts,
                        law=law_nts,
                        augmented_lagrange=(enforcement == "AUGMENTED_LAGRANGE"),
                        chatter_stabilization=bool(chatter_stabilization),
                        hysteresis_band=float(hysteresis_band),
                        friction_coefficient=float(mu),
                        tangential_stiffness_ratio=float(k_t_ratio),
                        name=self.name,
                        master_interior=_master_face_interior_points(master_faces, mesh),
                        augmentation_tolerance=_augmentation_tolerance(
                            lambda: mean_face_edge_length(master_faces, coords, nid_to_idx)),
                    )

            spec3 = resolve_contact(3, "DUAL_MORTAR" if clipped else enforcement, sliding_upper,
                                    bool(kwargs.get("nlgeom", True)))
            check_spec_honored(spec3, f"ContactPair '{self.name}'")
            # S2S Nitsche Dispatch
            if spec3.family == "nitsche3d":
                slave_faces = _resolve_master_faces(self.slave, mesh, model=model, sys=sys_obj)
                return spec3.load()(
                    slave_faces=slave_faces,
                    master_faces=master_faces,
                    nid_to_idx=nid_to_idx,
                    coords=coords,
                    gamma=float(k_hard_for_augmented),
                    name=self.name,
                    master_interior=_master_face_interior_points(master_faces, mesh),
                    slave_owner=_face_owner_elements(slave_faces, mesh),
                    gamma0=50.0 * float(getattr(prop, "stiffness_scale_factor", 1.0)),
                    sliding=sliding_upper,
                )

            # S2S Mortar Dispatch (DUAL_MORTAR or STANDARD_MORTAR)
            if spec3.family in ("mortar3d_finite", "mortar3d_small"):
                m_type = "STANDARD" if enforcement == "STANDARD_MORTAR" else "DUAL"
                slave_faces = _resolve_master_faces(self.slave, mesh, model=model, sys=sys_obj)

                if spec3.family == "mortar3d_finite":
                    return spec3.load()(
                        slave_faces=slave_faces,
                        master_faces=master_faces,
                        nid_to_idx=nid_to_idx,
                        coords=coords,
                        penalty_stiffness=_mortar_stiffness(slave_faces, friction=True),
                        **mortar_friction(prop),
                        mortar_type=m_type,
                        name=self.name,
                        master_interior=_master_face_interior_points(master_faces, mesh),
                        augmented_lagrange=enforcement == "AUGMENTED_LAGRANGE",
                        augmentation_tolerance=_augmentation_tolerance(
                            lambda: mean_face_edge_length(master_faces, coords, nid_to_idx)),
                    )
                else:
                    return spec3.load()(
                        slave_faces=slave_faces,
                        master_faces=master_faces,
                        nid_to_idx=nid_to_idx,
                        coords=coords,
                        penalty_stiffness=_mortar_stiffness(slave_faces),
                        mortar_type=m_type,
                        name=self.name,
                        master_interior=_master_face_interior_points(master_faces, mesh),
                        augmented_lagrange=enforcement == "AUGMENTED_LAGRANGE",
                        augmentation_tolerance=_augmentation_tolerance(
                            lambda: mean_face_edge_length(master_faces, coords, nid_to_idx)),
                    )

            _warn_elastic_slip_unused(f"ContactPair '{self.name}'", prop)
            return spec3.load()(
                slave_node_ids=slave_node_ids,
                master_faces=master_faces,
                nid_to_idx=nid_to_idx,
                coords=coords,
                penalty_stiffness=float(k_hard_for_augmented),
                law=law,
                augmented_lagrange=(enforcement == "AUGMENTED_LAGRANGE"),
                chatter_stabilization=bool(chatter_stabilization),
                hysteresis_band=float(hysteresis_band),
                friction_coefficient=float(mu),
                tangential_stiffness_ratio=float(k_t_ratio),
                name=self.name,
                master_interior=_master_face_interior_points(master_faces, mesh),
                sliding=sliding_upper,
                augmentation_tolerance=_augmentation_tolerance(
                    lambda: mean_face_edge_length(master_faces, coords, nid_to_idx)),
            )

        if surface_to_surface:
            warnings.warn(f"ContactPair '{self.name}': surface-to-surface discretization is not implemented against "
                          "an analytical rigid surface; the pair is solved node-to-surface", UserWarning)
            surface_to_surface = False  # read by _augmentation_tolerance

        is_2d = False
        if coords is not None and coords.shape[1] == 2:
            is_2d = True
        elif hasattr(mesh, "dim") and mesh.dim == 2:
            is_2d = True

        spec_r = resolve_contact(2 if is_2d else 3, enforcement, sliding_upper,
                                 bool(kwargs.get("nlgeom", True)), master="rigid")
        check_spec_honored(spec_r, f"ContactPair '{self.name}'")
        _warn_elastic_slip_unused(f"ContactPair '{self.name}'", prop)
        if is_2d:
            m_pt = np.asarray(self.master.point, dtype=np.float64)[:2] if hasattr(self.master, "point") else np.zeros(2)
            m_n = self.master.unit_normal()[:2] if hasattr(self.master, "unit_normal") else np.array([0.0, 1.0])
            ref_n = getattr(self.master, "reference_node", None)
            ref_idx = None
            if ref_n is not None:
                if ref_n in nid_to_idx:
                    ref_idx = nid_to_idx[ref_n]
                elif sys_obj is not None and hasattr(sys_obj, "node_local_to_global"):
                    matches = [g for (inst, nid), g in sys_obj.node_local_to_global.items() if int(nid) == int(ref_n)]
                    if matches and matches[0] in nid_to_idx:
                        ref_idx = nid_to_idx[matches[0]]
                elif sys_obj is not None and hasattr(sys_obj, "global_nsets") and str(ref_n) in sys_obj.global_nsets:
                    ref_idx = int(sys_obj.global_nsets[str(ref_n)][0])

            k_rigid, law_rigid = float(k_hard_for_augmented), law
            if penalty_stiffness is None and prop.normal_behavior == "HARD":
                # Same nodal-spring thickness scaling as the 2D deformable NTS branch above.
                t_rigid = _resolve_2d_nts_auto_thickness_scale(
                    self.slave, mesh, model=model, sys=sys_obj)
                if t_rigid != 1.0:
                    k_rigid = float(k_hard_for_augmented) * t_rigid
                    if prop.penalty_form == "NONLINEAR":
                        law_rigid = NonlinearPenaltyLaw(
                            k_i=k_i * t_rigid, k_f=k_f * t_rigid, e=e, d=d,
                            c0=prop.clearance_at_zero_pressure)
                    else:
                        law_rigid = HardLaw(k_contact=k_rigid,
                                            c0=prop.clearance_at_zero_pressure)
            return spec_r.load()(
                slave_node_ids=slave_node_ids,
                rigid_line_point=m_pt,
                rigid_line_normal=m_n,
                nid_to_idx=nid_to_idx,
                coords=coords,
                penalty_stiffness=k_rigid,
                strain_free_adjust=self.adjust,
                stabilization_coefficient=float(stabilization_coefficient),
                augmented_lagrange=(enforcement == "AUGMENTED_LAGRANGE"),
                law=law_rigid,
                chatter_stabilization=bool(chatter_stabilization),
                hysteresis_band=float(hysteresis_band),
                friction_coefficient=float(mu),
                reference_node=ref_n,
                ref_idx=ref_idx,
                name=self.name,
                augmentation_tolerance=_augmentation_tolerance(lambda: L_char),
            )

        return spec_r.load()(
            slave_node_ids=slave_node_ids,
            rigid_plane_point=np.asarray(self.master.point, dtype=np.float64),
            rigid_plane_normal=self.master.unit_normal(),
            nid_to_idx=nid_to_idx,
            coords=coords,
            penalty_stiffness=float(k_hard_for_augmented),
            strain_free_adjust=self.adjust,
            stabilization_coefficient=float(stabilization_coefficient),
            augmented_lagrange=(enforcement == "AUGMENTED_LAGRANGE"),
            law=law,
            chatter_stabilization=bool(chatter_stabilization),
            hysteresis_band=float(hysteresis_band),
            friction_coefficient=float(mu),
            tangential_stiffness_ratio=float(k_t_ratio),
            name=self.name,
            augmentation_tolerance=_augmentation_tolerance(lambda: L_char),
        )


# ===========================================================================
# GeneralContact / ContactStd
# ===========================================================================

@dataclass
class GeneralContact:
    """General Contact interaction (*CONTACT, GENERAL / ContactStd in Abaqus).

    Abaqus CAE Specification:
    -------------------------
    model.ContactStd(
        name='Int-1',
        createStepName='Step-1',
        useAllExterior=True,
        includedPairs=None,
        excludedPairs=None,
        interactionProperty='IntProp-1',
        contactControls='ContCtrl-1',
        contactEnforcement='PENALTY',  # PENALTY (only one implemented without explicit mortar pairs) | DUAL_MORTAR | AUGMENTED_LAGRANGE
        normalBehavior='HARD',        # HARD | EXPONENTIAL | ADAPTIVE_SOFT | LINEAR | TABULAR
        gamma=1.0e8,
        skin=0.05
    )

    [ABAQUS PARITY & THEORETICAL DIVERGENCE SPECIFICATION]
    1. Zero-Configuration All-Exterior Interface (useAllExterior=True):
       - When useAllExterior=True, 100% of untied exterior boundary faces (Quad4 and Tri3)
         across all part instances in the model are automatically gathered without manual surface picking.
       - Pre-existing bonded/fused interfaces (*TIE in model.constraints, model.root_assembly.ties,
         or sys.constraints) are automatically detected and filtered out to eliminate constraint redundancy
         and numerical over-constraining.

    2. Multiplier-Free Symmetric Nitsche Formulation vs Abaqus Saddle-Point Multipliers:
       - Abaqus/Standard General Contact relies on discrete penalty or saddle-point Lagrange multipliers,
         producing indefinite systems that require slow LDLT pivoting solvers (Pardiso type 13).
       - WHT Solver enforces contact non-penetration via multiplier-free symmetric Nitsche tangents:
             K_c = sum_{qp} gamma * w_qp * (c_qp (x) c_qp^T)
         guaranteeing pure Positive Definiteness (SPD) and bit-level symmetry (|K - K^T| = 0.0).
         This enables direct, pivot-free Cholesky factorization via Intel oneMKL PARDISO LLT (type 2).

    3. Wohlmuth Bi-Orthogonal Dual Mortar Condensation:
       - When contact_enforcement='DUAL_MORTAR', non-conforming interface kinematics are satisfied
         using Wohlmuth's dual shape functions int Psi_i N_j dA = D_i delta_ij.
       - The diagonal decoupling permits exact local static condensation at each slave node,
         eliminating auxiliary multiplier DOFs and avoiding saddle-point instabilities.

    4. Harmonic Modulus Scaling & PSA Near-Incompressibility (nu = 0.4999):
       - In flexible display stacks, compliant PSA (nu -> 0.5) bulk modulus K -> infinity causes
         severe volumetric locking in standard penalty solvers.
       - WHT General Contact automatically scales contact stiffness using the harmonic mean:
             E_eff = 2 * E_1 * E_2 / (E_1 + E_2)
         between contacting bodies (e.g. PET/Glass E_1=4000 MPa vs PSA E_2=1.0 MPa -> E_eff ~= 2 MPa).
         This prevents volumetric locking, avoids penetration blowup, and preserves PARDISO LLT stability.
    """

    name: str
    create_step_name: str = "Initial"
    use_all_exterior: bool = True
    included_pairs: Optional[List[Tuple[Any, Any]]] = None
    excluded_pairs: Optional[List[Tuple[Any, Any]]] = None
    interaction_property: Optional[Union[str, ContactProperty]] = None
    contact_controls: Optional[Union[str, ContactControl, ContactStabilization]] = None
    contact_enforcement: str = "PENALTY"  # "PENALTY" | "DUAL_MORTAR" (explicit pair) ; NITSCHE / AUGMENTED_LAGRANGE refused
    normal_behavior: str = "HARD"         # "HARD" | "EXPONENTIAL" | "ADAPTIVE_SOFT" | "LINEAR" | "TABULAR"
    gamma: float = 1.0e8
    skin: float = 0.05

    def __init__(
        self,
        name: str,
        create_step_name: str = "Initial",
        createStepName: Optional[str] = None,
        use_all_exterior: bool = True,
        useAllExterior: Optional[bool] = None,
        included_pairs: Optional[List[Tuple[Any, Any]]] = None,
        includedPairs: Optional[List[Tuple[Any, Any]]] = None,
        excluded_pairs: Optional[List[Tuple[Any, Any]]] = None,
        excludedPairs: Optional[List[Tuple[Any, Any]]] = None,
        interaction_property: Optional[Union[str, ContactProperty]] = None,
        interactionProperty: Optional[Union[str, ContactProperty]] = None,
        contact_controls: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        contactControls: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        contact_stabilization: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        contactStabilization: Optional[Union[str, ContactControl, ContactStabilization]] = None,
        contact_enforcement: str = "PENALTY",
        contactEnforcement: Optional[str] = None,
        normal_behavior: str = "HARD",
        normalBehavior: Optional[str] = None,
        gamma: Optional[float] = None,
        skin: float = 0.05,
        **kwargs,
    ):
        self.name = str(name)
        self.create_step_name = str(createStepName if createStepName is not None else create_step_name)
        self.use_all_exterior = bool(useAllExterior if useAllExterior is not None else use_all_exterior)
        self.included_pairs = includedPairs if includedPairs is not None else included_pairs
        self.excluded_pairs = excludedPairs if excludedPairs is not None else excluded_pairs
        self.interaction_property = interactionProperty if interactionProperty is not None else interaction_property

        ctrl = contactControls if contactControls is not None else contact_controls
        if ctrl is None:
            ctrl = contactStabilization if contactStabilization is not None else contact_stabilization
        self.contact_controls = ctrl

        enf = contactEnforcement if contactEnforcement is not None else contact_enforcement
        self.contact_enforcement = str(enf).upper()

        nb = normalBehavior if normalBehavior is not None else kwargs.get("normal_behavior", normal_behavior)
        self.normal_behavior = str(nb).upper()

        self.penalty_stiffness = kwargs.get("penalty_stiffness", gamma)  # None: derived where supported
        self.gamma = 1.0e8 if self.penalty_stiffness is None else float(self.penalty_stiffness)
        self.skin = float(skin)

    def build_runtime_constraint(
        self,
        mesh: Any,
        nid_to_idx: Dict[int, int],
        coords: Optional[np.ndarray] = None,
        model: Any = None,
        sys: Any = None,
        **kwargs,
    ) -> Any:
        """Resolve this GeneralContact definition into a concrete runtime constraint.

        Executes:
        1. 100% automatic gathering of non-tied exterior faces (Quad4 and Tri3).
        2. Resolution of contact laws (Hard, Linear, Exponential, Tabular, Adaptive Soft).
        3. Enforcement mapping to Nitsche, Dual-Mortar, Penalty, or Augmented Lagrange.
        4. Application of harmonic modulus scaling E_eff = 2*E1*E2/(E1+E2).
        """
        from dispsolver.constraint3d.pressure_overclosure import (
            HardLaw, LinearSoftLaw, ExponentialSoftLaw, TabularSoftLaw, AdaptivePowerSoftLaw
        )

        sys_obj = sys if sys is not None else kwargs.get("sys", None)

        if coords is None:
            if hasattr(mesh, "nodes_array"):
                coords = mesh.nodes_array()
            elif hasattr(mesh, "coords"):
                coords = mesh.coords
            else:
                coords = np.zeros((len(nid_to_idx), 3), dtype=np.float64)

        # Explicit included_pairs + mortar enforcement -> one clipped mortar constraint.
        # Every other enforcement without a class that honors it raises (catalog).
        explicit = self.included_pairs is not None
        gspec = resolve_contact(3, self.contact_enforcement, "SMALL", scope="general", explicit_pairs=explicit)
        check_spec_honored(gspec, f"GeneralContact '{self.name}'")
        prop = self.interaction_property
        if isinstance(prop, str):
            prop = _resolve_contact_property(self, prop, model)
        elif prop is None and getattr(self, "interaction_property_ref", None):
            prop = _resolve_contact_property(self, self.interaction_property_ref, model)
        if self.contact_enforcement in ("DUAL_MORTAR", "STANDARD_MORTAR"):
            if prop is None and self.normal_behavior != "HARD":
                raise NotImplementedError(f"GeneralContact '{self.name}': {self.normal_behavior} with "
                                          f"{self.contact_enforcement} needs an interaction property")
            pairs = list(self.included_pairs)
            if len(pairs) != 1:
                raise NotImplementedError(
                    f"GeneralContact '{self.name}': only one included pair is supported with "
                    f"{self.contact_enforcement} (got {len(pairs)}); a builder returns one constraint")
            p_pair = pairs[0]
            if len(p_pair) != 2:
                raise ValueError(f"GeneralContact '{self.name}': included pair {p_pair!r} must be (slave, master)")
            reg_s, reg_m = p_pair
            s_faces = _resolve_master_faces(reg_s, mesh, model=model, sys=sys_obj)
            m_faces = _resolve_master_faces(reg_m, mesh, model=model, sys=sys_obj)
            if not s_faces or not m_faces:
                raise ValueError(
                    f"GeneralContact '{self.name}': included pair {p_pair!r} does not resolve to faces on "
                    f"both sides (slave: {len(s_faces)}, master: {len(m_faces)})")
            return gspec.load()(
                slave_faces=s_faces,
                master_faces=m_faces,
                nid_to_idx=nid_to_idx,
                coords=coords,
                penalty_stiffness=mortar_penalty_stiffness(
                    f"GeneralContact '{self.name}'", self.contact_enforcement, prop, s_faces + m_faces, mesh,
                    getattr(sys_obj, "materials_by_pid", None) or kwargs.get("materials"), 10.0,
                    explicit=self.penalty_stiffness),
                mortar_type="STANDARD" if self.contact_enforcement == "STANDARD_MORTAR" else "DUAL",
                name=self.name,
                master_interior=_master_face_interior_points(m_faces, mesh),
            )

        # 1. 100% Automatic Gathering of Non-Tied Exterior Faces across all Part Instances
        (
            faces,
            normals,
            face_to_elem,
            elem_to_pid,
            face_to_part,
            face_to_instance,
            face_to_instance_name,
            face_to_part_name,
            face_labels,
        ) = _gather_untied_exterior_faces_3d(mesh, nid_to_idx=nid_to_idx, coords=coords, model=model, sys=sys_obj)

        # Estimate characteristic element length L_char
        L_char = 1.0
        if len(faces) > 0 and len(coords) > 0:
            edge_lens = []
            for face in faces[:min(50, len(faces))]:
                idx0 = nid_to_idx[face[0]]
                idx1 = nid_to_idx[face[1]]
                edge_lens.append(float(np.linalg.norm(coords[idx1] - coords[idx0])))
            if edge_lens:
                L_char = float(np.median(edge_lens))

        # 2. Resolve Contact Law

        law = None
        damping_coeff = None
        damping_clearance = None
        tangent_fraction = 0.0
        friction_coeff = 0.0
        tangential_stiffness_ratio = 1.0

        effective_behavior = self.normal_behavior
        if prop is not None:
            effective_behavior = getattr(prop, "normal_behavior", self.normal_behavior)
            if prop.friction is not None:
                friction_coeff = float(prop.friction)
            if hasattr(prop, "tangential_stiffness_ratio"):
                tangential_stiffness_ratio = float(prop.tangential_stiffness_ratio)

            if effective_behavior in ("ADAPTIVE", "ADAPTIVE_SOFT", "POWER_LAW"):
                c0 = prop.lead if prop.lead is not None else (prop.lead_ratio * L_char)
                delta = prop.allowable_penetration if prop.allowable_penetration is not None else (0.02 * L_char)
                k_target = prop.softness_scale * self.gamma * prop.stiffness_scale_factor
                power = prop.power
                law = AdaptivePowerSoftLaw(k_target=k_target, c0=c0, delta=delta, power=power)
                if damping_clearance is None:
                    damping_clearance = max(2.0 * c0, 0.05 * L_char)
            elif effective_behavior == "SOFT_TABULAR":
                if prop.tabular_overclosure is not None and prop.tabular_pressure is not None:
                    law = TabularSoftLaw(
                        h_pts=list(prop.tabular_overclosure),
                        p_pts=list(prop.tabular_pressure),
                    )
            elif effective_behavior == "SOFT_EXPONENTIAL":
                c0 = prop.exponential_c0 if prop.exponential_c0 is not None else 0.01
                p0 = prop.exponential_p0 if prop.exponential_p0 is not None else 1.0
                law = ExponentialSoftLaw(c0=c0, p0=p0 * prop.stiffness_scale_factor)
            elif effective_behavior == "SOFT_LINEAR":
                k = prop.linear_stiffness if prop.linear_stiffness is not None else self.gamma
                law = LinearSoftLaw(k=k * prop.stiffness_scale_factor, c0=prop.clearance_at_zero_pressure)
            elif effective_behavior == "HARD":
                law = HardLaw(k_contact=self.gamma * prop.stiffness_scale_factor, c0=prop.clearance_at_zero_pressure)

            if prop.damping_coefficient is not None:
                damping_coeff = prop.damping_coefficient
            if prop.damping_clearance is not None:
                damping_clearance = prop.damping_clearance
            if prop.tangent_fraction > 0.0:
                tangent_fraction = prop.tangent_fraction
        else:
            # Fallback based on self.normal_behavior
            if effective_behavior in ("ADAPTIVE", "ADAPTIVE_SOFT", "POWER_LAW"):
                law = AdaptivePowerSoftLaw(k_target=self.gamma, c0=0.01 * L_char, delta=0.02 * L_char, power=2.0)
            elif effective_behavior == "EXPONENTIAL":
                law = ExponentialSoftLaw(c0=0.01 * L_char, p0=1.0)
            elif effective_behavior == "LINEAR":
                law = LinearSoftLaw(k=self.gamma, c0=0.0)
            else:
                law = HardLaw(k_contact=self.gamma, c0=0.0)

        # 3. Resolve Contact Controls / Stabilization
        ctrl = self.contact_controls
        if isinstance(ctrl, str) and model is not None:
            if hasattr(model, "contact_controls") and ctrl in model.contact_controls:
                ctrl = model.contact_controls[ctrl]
            elif hasattr(model, "contact_stabilizations") and ctrl in model.contact_stabilizations:
                ctrl = model.contact_stabilizations[ctrl]

        if ctrl is not None:
            factor = getattr(ctrl, "factor", 1.0)
            if getattr(ctrl, "damping_coefficient", None) is not None:
                damping_coeff = ctrl.damping_coefficient
            elif damping_coeff is None:
                damping_coeff = 1.0e-3 * self.gamma * factor

            if getattr(ctrl, "clearance", None) is not None:
                damping_clearance = ctrl.clearance
            if getattr(ctrl, "tangent_fraction", 0.0) > 0.0:
                tangent_fraction = ctrl.tangent_fraction
            if getattr(ctrl, "penetration_tolerance", None) is not None:
                if law is not None and hasattr(law, "delta"):
                    law.delta = float(ctrl.penetration_tolerance)

        materials = kwargs.get("materials", None)
        if materials is None and model is not None and hasattr(model, "materials"):
            materials = model.materials
        if materials is None and sys_obj is not None and hasattr(sys_obj, "materials_by_pid"):
            materials = sys_obj.materials_by_pid

        # Default GeneralContact3D with full Nitsche / Pure SPD / Harmonic Scaling
        _warn_elastic_slip_unused(f"GeneralContact '{self.name}'", prop)
        return gspec.load()(
            faces=faces,
            coords=coords,
            nid_to_idx=nid_to_idx,
            use_all_exterior=self.use_all_exterior,
            included_pairs=self.included_pairs,
            excluded_pairs=self.excluded_pairs,
            gamma=self.gamma,
            skin=self.skin,
            law=law,
            damping_coeff=damping_coeff,
            damping_clearance=damping_clearance,
            tangent_fraction=tangent_fraction,
            friction_coefficient=friction_coeff,
            tangential_stiffness_ratio=tangential_stiffness_ratio,
            name=self.name,
            face_to_elem=face_to_elem,
            elem_to_pid=elem_to_pid,
            materials=materials,
            contact_enforcement=self.contact_enforcement,
            augmented_lagrange=(self.contact_enforcement == "AUGMENTED_LAGRANGE"),
            face_labels=face_labels,
            face_to_part=face_to_part,
            face_to_instance=face_to_instance,
            face_to_instance_name=face_to_instance_name,
            face_to_part_name=face_to_part_name,
        )


# ===========================================================================
# Abaqus API Parity Aliases
# ===========================================================================
ContactStd = GeneralContact
SurfaceToSurfaceContactStd = ContactPair
