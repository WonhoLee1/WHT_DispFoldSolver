"""Abaqus-compatible Solution Controls and Active Tolerance Adaptation Engine.

Implements:
1. FieldControl: Abaqus *CONTROLS, PARAMETERS=FIELD (R_n, C_n, q_0, c_0, R_p, C_a)
2. TimeIncrementationControl: Abaqus *CONTROLS, PARAMETERS=TIME INCREMENTATION (the solver applies I_P and I_A^c)
3. LineSearchControl: Abaqus *CONTROLS, PARAMETERS=LINE SEARCH (N_ls, s_ls, f_ls, eta_ls)
4. ActiveToleranceEngine: Dynamic active tolerance adaptation to prevent cutbacks and speed up convergence
5. SolutionControl: Unified container with 4 presets: STANDARD, RELAXED, CONCEPTUAL, ADAPTIVE
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, Union


@dataclass
class FieldControl:
    """Abaqus Field Convergence Controls (*CONTROLS, PARAMETERS=FIELD).

    Parameters
    ----------
    R_n : float
        Convergence criterion for the ratio of the largest residual to the corresponding
        average flux norm. Default = 0.005 (0.5%).
    C_n : float
        Convergence criterion for the ratio of the largest solution correction to the largest
        corresponding incremental solution. Default = 0.01 (1.0%).
    q_0 : Optional[float]
        Initial value of the time-average flux. Default = None.
    c_0 : Optional[float]
        User-defined initial value of the average solution correction. Default = None.
    R_p : float
        Alternative residual criterion tolerance when solution correction is small (C_a).
        Default = 0.02 (2.0%).
    C_a : float
        Alternative correction criterion tolerance. When max_correction <= C_a * max_increment,
        the increment is accepted if max_residual <= R_p * q_avg. Default = 0.001 (0.1%).
    """
    R_n: float = 0.005
    C_n: float = 0.01
    q_0: Optional[float] = None
    c_0: Optional[float] = None
    R_p: float = 0.02
    C_a: float = 0.001

    def to_tuple(self) -> Tuple[Any, ...]:
        return (self.R_n, self.C_n, self.q_0, self.c_0, self.R_p, self.C_a)

    @classmethod
    def from_tuple(cls, values: Tuple[Any, ...]) -> FieldControl:
        args = list(values) + [None] * (6 - len(values))
        return cls(
            R_n=float(args[0]) if args[0] is not None else 0.005,
            C_n=float(args[1]) if args[1] is not None else 0.01,
            q_0=float(args[2]) if args[2] is not None else None,
            c_0=float(args[3]) if args[3] is not None else None,
            R_p=float(args[4]) if args[4] is not None else 0.02,
            C_a=float(args[5]) if args[5] is not None else 0.001,
        )


@dataclass
class TimeIncrementationControl:
    """Abaqus Time Incrementation Controls (*CONTROLS, PARAMETERS=TIME INCREMENTATION).

    Parameters
    ----------
    I_0 : int
        Equilibrium iteration limit after which time increment is cut back. Default = 16.
    I_R : int
        Number of consecutive iterations before checking convergence rate. Default = 16.
    I_P : int
        Iteration number after which alternative convergence check is attempted. Default = 9.
    I_C : int
        Maximum number of cutbacks allowed in an increment. Default = 25.
    I_L : int
        Number of consecutive successful increments required before increasing dt. Default = 2.
    I_G : int
        Number of iterations below which dt can be increased. Default = 4.
    D_G : float
        Factor by which time increment size is multiplied when expanding dt. Default = 1.25.
        This is Abaqus D_D (not Abaqus D_G, which is `D_G_accuracy` below).
    D_C : float
        Factor by which time increment size is multiplied during a cutback. Default = 0.25.
        This is Abaqus D_f (not Abaqus D_C, which is `D_C_rate` below).
    I_Ac : int
        Abaqus I_A^c, augmentations per increment of augmented-Lagrange contact. Default = 50.

    The remaining items of the Abaqus data lines are stored under their Abaqus names with the
    Abaqus defaults (I_Sc, I_Jc: I_S^c, I_J^c). The deck solve applies I_P and I_Ac only.
    """
    I_0: int = 16
    I_R: int = 16
    I_P: int = 9
    I_C: int = 25
    I_L: int = 2
    I_G: int = 4
    D_G: float = 1.25
    D_C: float = 0.25
    I_Ac: int = 50
    # first data line
    I_S: int = 12
    I_A: int = 5
    I_J: int = 6
    I_T: int = 3
    I_Sc: int = 50
    I_Jc: int = 50
    # second data line (D_f is D_C above, D_D is D_G above)
    D_C_rate: float = 0.5
    D_B: float = 0.75
    D_A: float = 0.85
    D_S: float = 0.25
    D_H: float = 0.25
    W_G: float = 0.75
    # third data line
    D_G_accuracy: float = 0.8
    D_M: float = 1.5
    D_M_dynamic: float = 1.25
    D_M_diffusion: float = 2.0
    D_L: float = 0.95
    D_E: float = 0.1
    D_R: float = 1.0
    D_F: float = 0.95
    # fourth data line; the Abaqus default depends on exact-time output (1.25) or not (1.0)
    D_T: Optional[float] = None

    def to_tuple(self) -> Tuple[Any, ...]:
        return (self.I_0, self.I_R, self.I_P, self.I_C, self.I_L, self.I_G, self.D_G, self.D_C)

    @classmethod
    def from_tuple(cls, values: Tuple[Any, ...]) -> TimeIncrementationControl:
        args = list(values) + [None] * (8 - len(values))
        return cls(
            I_0=int(args[0]) if args[0] is not None else 16,
            I_R=int(args[1]) if args[1] is not None else 16,
            I_P=int(args[2]) if args[2] is not None else 9,
            I_C=int(args[3]) if args[3] is not None else 25,
            I_L=int(args[4]) if args[4] is not None else 2,
            I_G=int(args[5]) if args[5] is not None else 4,
            D_G=float(args[6]) if args[6] is not None else 1.25,
            D_C=float(args[7]) if args[7] is not None else 0.25,
        )


@dataclass
class LineSearchControl:
    """Abaqus Line Search Controls (*CONTROLS, PARAMETERS=LINE SEARCH).

    Parameters
    ----------
    N_ls : int
        Maximum number of line search iterations. Default = 0: no line search, the Abaqus default for the Newton
        method (5 for quasi-Newton, which is not implemented).
    s_ls : float
        Line search scale factor / tolerance. Default = 0.001.
    f_ls : float
        Line search upper energy bound. Default = 1.01.
    eta_ls : float
        Line search residual tolerance. Default = 0.25.
    """
    N_ls: int = 0
    s_ls: float = 0.001
    f_ls: float = 1.01
    eta_ls: float = 0.25

    def to_tuple(self) -> Tuple[Any, ...]:
        return (self.N_ls, self.s_ls, self.f_ls, self.eta_ls)

    @classmethod
    def from_tuple(cls, values: Tuple[Any, ...]) -> LineSearchControl:
        args = list(values) + [None] * (4 - len(values))
        return cls(
            N_ls=int(args[0]) if args[0] is not None else 0,
            s_ls=float(args[1]) if args[1] is not None else 0.001,
            f_ls=float(args[2]) if args[2] is not None else 1.01,
            eta_ls=float(args[3]) if args[3] is not None else 0.25,
        )


class ActiveToleranceEngine:
    """Engine that dynamically adapts convergence tolerances to accelerate solve speed.

    When adaptive convergence is enabled:
    1. During normal smooth progression, standard strict tolerances (R_n=0.005, C_n=0.01)
       are maintained to preserve physical fidelity and prevent state variable drift.
    2. Abaqus Alternative Convergence (C_a=0.001, R_p=0.02) is fully leveraged to truncate
       redundant 3~5 tail iterations per increment when displacement correction is already minuscule.
    3. If local severe stalling or cutback occurs, tolerances are intelligently and temporarily
       relaxed up to max_relax_factor, enabling the solver to pass through the bottleneck without
       wasting multiple 16-iteration cutback cycles.
    4. Upon successful convergence of the increment, tolerances immediately reset to base standards.
    """

    def __init__(self, R_n_base: float = 0.005, C_n_base: float = 0.01, max_relax_factor: float = 5.0):
        self.R_n_base = float(R_n_base)
        self.C_n_base = float(C_n_base)
        self.max_relax_factor = float(max_relax_factor)
        self.is_active = False

    def compute_tolerances(
        self,
        cutback_count: int = 0,
        iter_count: int = 0,
        is_stalling: bool = False
    ) -> Tuple[float, float, float, float]:
        """Compute effective tolerances (R_n, C_n, R_p, C_a) for current iteration attempt.

        Returns
        -------
        Tuple[float, float, float, float]
            (R_n_eff, C_n_eff, R_p_eff, C_a_eff)
        """
        if not self.is_active:
            return (self.R_n_base, self.C_n_base, self.R_n_base * 4.0, self.C_n_base * 0.1)

        relax = 1.0
        if cutback_count > 0:
            relax += 1.0 * cutback_count
        elif is_stalling and iter_count >= 6:
            relax += 0.5 * (iter_count - 5)

        relax = min(relax, self.max_relax_factor)

        R_n_eff = self.R_n_base * relax
        C_n_eff = self.C_n_base * relax
        R_p_eff = max(R_n_eff * 2.0, 0.02)
        C_a_eff = max(C_n_eff * 0.1, 0.001)

        return (R_n_eff, C_n_eff, R_p_eff, C_a_eff)


# Abaqus *CONTROLS, CONVERGENCE CHECK= (Keywords Guide). The four values differ in WHICH
# conditions are tested and how they are joined, not in the tolerance sizes:
#   STRICT (default)  residual/time-averaged flux  AND  correction/increment
#   MODERATE          residual/largest flux        AND  correction/increment
#   RELAXED           correction/increment only
#   CONCEPT DESIGN    residual/time-averaged flux  OR   correction/increment
CONVERGENCE_CHECKS = ("STRICT", "MODERATE", "RELAXED", "CONCEPT DESIGN")


def _warn_if_correction_only(mode: str, where: str) -> None:
    """RELAXED accepts an increment on the correction alone -- the displacement-only
    acceptance AGENTS.md section 4.20 removed as false convergence. Allowed because Abaqus offers it, but
    it is opt-in and must be visible in the log."""
    if mode == "RELAXED":
        import warnings
        warnings.warn(
            f"{where}=RELAXED accepts increments on the displacement correction alone (no residual "
            "test); equilibrium is NOT checked. Use for concept/debug runs only.",
            UserWarning, stacklevel=3)


def normalize_convergence_check(value: Any) -> str:
    """Canonical CONVERGENCE CHECK value. STANDARD is this project's older spelling of the
    default and is kept as an alias of STRICT so existing decks keep reading."""
    v = " ".join(str(value).replace("_", " ").split()).upper()
    if v in ("", "STANDARD"):
        return "STRICT"
    if v == "CONCEPTDESIGN":
        v = "CONCEPT DESIGN"
    if v not in CONVERGENCE_CHECKS:
        raise ValueError(
            f"Unknown CONVERGENCE CHECK '{value}'. Supported: {', '.join(CONVERGENCE_CHECKS)}."
        )
    return v


class SolutionControl:
    """Top-level Abaqus Solution Control container with 4-tier Presets and API Parity.

    Presets:
    --------
    1. 'STANDARD': Default Abaqus/Standard (R_n=0.005, C_n=0.01, I_0=16, I_C=25)
    2. 'RELAXED': Discontinuous / Contact Chattering (R_n=0.02, C_n=0.05, I_0=16, I_C=25)
    3. 'CONCEPTUAL': Ultra-fast Coarse Screening (R_n=0.05, C_n=0.10, I_0=25, I_C=30)
    4. 'ADAPTIVE': High-speed Dynamic Adaptation (Standard strict base + Alternative Checks + Dynamic Relaxation)
    """

    def __init__(
        self,
        name: str = "DefaultSolutionControl",
        preset: str = "STANDARD",
        adaptiveConvergence: bool = False,
        maxRelaxFactor: float = 5.0,
        **kwargs
    ):
        self.name = str(name)
        self.preset = str(preset).upper()
        self.adaptive_convergence = bool(adaptiveConvergence)
        self.max_relax_factor = float(maxRelaxFactor)
        self.convergence_check = "STRICT"

        self.field = FieldControl()
        self.time_incrementation = TimeIncrementationControl()
        self.line_search = LineSearchControl()

        self.tolerance_engine = ActiveToleranceEngine(
            R_n_base=self.field.R_n,
            C_n_base=self.field.C_n,
            max_relax_factor=self.max_relax_factor
        )

        self.apply_preset(self.preset)
        if kwargs:
            self.setValues(**kwargs)

    def apply_preset(self, preset_name: str) -> None:
        """Apply one of the 4 standard solution control presets."""
        p = str(preset_name).upper()
        self.preset = p

        if p == "STANDARD":
            self.field = FieldControl(R_n=0.005, C_n=0.01, R_p=0.02, C_a=0.001)
            self.time_incrementation = TimeIncrementationControl(I_0=16, I_C=25, I_L=2, D_G=1.25, D_C=0.25)
            self.adaptive_convergence = False
        elif p == "RELAXED" or p == "ROUGH":
            self.field = FieldControl(R_n=0.02, C_n=0.05, R_p=0.05, C_a=0.005)
            self.time_incrementation = TimeIncrementationControl(I_0=16, I_C=25, I_L=2, D_G=1.25, D_C=0.25)
            self.adaptive_convergence = False
        elif p == "CONCEPTUAL":
            self.field = FieldControl(R_n=0.05, C_n=0.10, R_p=0.10, C_a=0.01)
            self.time_incrementation = TimeIncrementationControl(I_0=25, I_C=30, I_L=1, D_G=1.50, D_C=0.50)
            self.adaptive_convergence = False
        elif p == "ADAPTIVE":
            self.field = FieldControl(R_n=0.005, C_n=0.01, R_p=0.02, C_a=0.001)
            self.time_incrementation = TimeIncrementationControl(I_0=16, I_C=25, I_L=2, D_G=1.25, D_C=0.25)
            self.adaptive_convergence = True
        else:
            raise ValueError(f"Unknown solution control preset '{preset_name}'. Supported: 'STANDARD', 'RELAXED', 'CONCEPTUAL', 'ADAPTIVE'.")

        self.tolerance_engine.R_n_base = self.field.R_n
        self.tolerance_engine.C_n_base = self.field.C_n
        self.tolerance_engine.max_relax_factor = self.max_relax_factor
        self.tolerance_engine.is_active = self.adaptive_convergence

    def setValues(self, **kwargs) -> None:
        """Abaqus Python API compatible parameter configuration.

        Accepts:
        - preset: 'STANDARD' | 'RELAXED' | 'CONCEPTUAL' | 'ADAPTIVE'
        - adaptiveConvergence: bool
        - maxRelaxFactor: float
        - displacementField: Tuple or FieldControl
        - timeIncrementation: Tuple or TimeIncrementationControl
        - lineSearch: Tuple or LineSearchControl
        - R_n, C_n, R_p, C_a: Individual field tolerances
        - I_0, I_C, I_L, D_G, D_C: Individual time incrementation parameters
        """
        if "preset" in kwargs:
            self.apply_preset(kwargs.pop("preset"))

        for key in ("convergenceCheck", "convergence_check"):
            if key in kwargs:
                self.set_convergence_check(kwargs.pop(key))
        if "adaptiveConvergence" in kwargs:
            self.adaptive_convergence = bool(kwargs.pop("adaptiveConvergence"))
            self.tolerance_engine.is_active = self.adaptive_convergence

        if "maxRelaxFactor" in kwargs:
            self.max_relax_factor = float(kwargs.pop("maxRelaxFactor"))
            self.tolerance_engine.max_relax_factor = self.max_relax_factor

        # Abaqus tuple styles
        if "displacementField" in kwargs:
            val = kwargs.pop("displacementField")
            if isinstance(val, (tuple, list)):
                self.field = FieldControl.from_tuple(tuple(val))
            elif isinstance(val, FieldControl):
                self.field = val

        if "timeIncrementation" in kwargs:
            val = kwargs.pop("timeIncrementation")
            if isinstance(val, (tuple, list)):
                self.time_incrementation = TimeIncrementationControl.from_tuple(tuple(val))
            elif isinstance(val, TimeIncrementationControl):
                self.time_incrementation = val

        if "lineSearch" in kwargs:
            val = kwargs.pop("lineSearch")
            if isinstance(val, (tuple, list)):
                self.line_search = LineSearchControl.from_tuple(tuple(val))
            elif isinstance(val, LineSearchControl):
                self.line_search = val

        # Individual field parameters
        for attr in ("R_n", "C_n", "q_0", "c_0", "R_p", "C_a"):
            if attr in kwargs:
                v = kwargs.pop(attr)
                setattr(self.field, attr, float(v) if v is not None else None)

        # Individual time incrementation parameters
        for attr in ("I_0", "I_R", "I_P", "I_C", "I_L", "I_G"):
            if attr in kwargs:
                setattr(self.time_incrementation, attr, int(kwargs.pop(attr)))
        for attr in ("D_G", "D_C"):
            if attr in kwargs:
                setattr(self.time_incrementation, attr, float(kwargs.pop(attr)))

        # Update engine base values
        self.tolerance_engine.R_n_base = self.field.R_n
        self.tolerance_engine.C_n_base = self.field.C_n

    def set_convergence_check(self, value: Any) -> None:
        self.convergence_check = normalize_convergence_check(value)
        _warn_if_correction_only(self.convergence_check, "*CONTROLS CONVERGENCE CHECK")

    def field_accepts(self, residual_strict_ok: bool, residual_moderate_ok: bool,
                      correction_ok: bool) -> bool:
        """Combine the residual and correction tests per CONVERGENCE CHECK.

        `residual_strict_ok` is residual vs the time-averaged flux, `residual_moderate_ok`
        residual vs the largest flux (never stricter than the former)."""
        c = self.convergence_check
        if c == "MODERATE":
            return residual_moderate_ok and correction_ok
        if c == "RELAXED":
            return correction_ok
        if c == "CONCEPT DESIGN":
            return residual_strict_ok or correction_ok
        return residual_strict_ok and correction_ok

    def get_effective_tolerances(
        self,
        cutback_count: int = 0,
        iter_count: int = 0,
        is_stalling: bool = False
    ) -> Tuple[float, float, float, float]:
        """Get (R_n, C_n, R_p, C_a) for current iteration attempt."""
        return self.tolerance_engine.compute_tolerances(
            cutback_count=cutback_count,
            iter_count=iter_count,
            is_stalling=is_stalling
        )

    def to_inp_snippet(self) -> str:
        """Generate Abaqus input deck keywords corresponding to these controls."""
        lines = []
        # Time incrementation
        t = self.time_incrementation
        lines.append("*CONTROLS, PARAMETERS=TIME INCREMENTATION")
        lines.append(f"  {t.I_0}, {t.I_R}, {t.I_P}, {t.I_C}, {t.I_L}, {t.I_G}, , , , , , , {t.I_Ac}")
        lines.append(f"  {t.D_C}, , , , , , {t.D_G}")

        # Field controls
        f = self.field
        lines.append(f"*CONTROLS, PARAMETERS=FIELD, CONVERGENCE CHECK={self.convergence_check}")
        q_0_str = f"{f.q_0}" if f.q_0 is not None else ""
        c_0_str = f"{f.c_0}" if f.c_0 is not None else ""
        lines.append(f"  {f.R_n}, {f.C_n}, {q_0_str}, {c_0_str}, {f.R_p}, {f.C_a}")

        # Line search
        ls = self.line_search
        lines.append("*CONTROLS, PARAMETERS=LINE SEARCH")
        lines.append(f"  {ls.N_ls}, {ls.s_ls}, {ls.f_ls}, {ls.eta_ls}")

        return "\n".join(lines)
