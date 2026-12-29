"""Solution control and contact stabilization keywords.

Implements Abaqus keywords:
- *CONTROLS: Solution controls (time incrementation, field convergence, line search) -> Model.SolutionControl
- *CONTACT CONTROLS: Contact controls and stabilization -> Model.ContactControl
- *CONTACT STABILIZATION: Contact stabilization properties -> Model.ContactStabilization
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

from dispsolver.io.abaqus_lexer import AbaqusKeywordBlock
from dispsolver.io.keyword_base import _parse_data_rows
from dispsolver.io.keyword_registry import (
    GLOBAL_KEYWORD_REGISTRY,
    KeywordContext,
    ParamSpec,
    RowSpec,
)

from dispsolver.model.control import LineSearchControl

if TYPE_CHECKING:
    from dispsolver.io.abaqus_reader import AbaqusInputReader


# *CONTROLS, PARAMETERS=TIME INCREMENTATION, data lines of the Keywords Guide: (Abaqus symbol,
# TimeIncrementationControl attribute, Abaqus default) by line and position. D_f and D_D are held
# in the attributes this solver has always called D_C (cutback) and D_G (growth).
_TIME_INCREMENTATION_LINES = (
    (("I_0", "I_0", 4), ("I_R", "I_R", 8), ("I_P", "I_P", 9), ("I_C", "I_C", 16), ("I_L", "I_L", 10),
     ("I_G", "I_G", 4), ("I_S", "I_S", 12), ("I_A", "I_A", 5), ("I_J", "I_J", 6), ("I_T", "I_T", 3),
     ("I_S^c", "I_Sc", 50), ("I_J^c", "I_Jc", 50), ("I_A^c", "I_Ac", 50)),
    (("D_f", "D_C", 0.25), ("D_C", "D_C_rate", 0.5), ("D_B", "D_B", 0.75), ("D_A", "D_A", 0.85),
     ("D_S", "D_S", 0.25), ("D_H", "D_H", 0.25), ("D_D", "D_G", 1.5), ("W_G", "W_G", 0.75)),
    (("D_G", "D_G_accuracy", 0.8), ("D_M", "D_M", 1.5), ("D_M (dynamic)", "D_M_dynamic", 1.25),
     ("D_M (diffusion)", "D_M_diffusion", 2.0), ("D_L", "D_L", 0.95), ("D_E", "D_E", 0.1),
     ("D_R", "D_R", 1.0), ("D_F", "D_F", 0.95)),
    (("D_T", "D_T", (1.0, 1.25)),),
)
_TIME_INCREMENTATION_APPLIED = frozenset({
    "I_0", "I_R", "I_P", "I_C", "I_L", "I_G", "I_A", "I_Ac",
    "D_C", "D_C_rate", "D_B", "D_S", "D_H", "D_G", "D_M", "D_M_dynamic"})   # D_C is D_f, D_G is D_D

# What the deck solve does about the items it only stores
_FIXED_INCREMENT_RULE = ("no time-integration accuracy control, and at most 50 (2D) / 200 (3D) severe "
                         "discontinuity iterations per increment")


# FIELD, first data line: Keywords Guide *CONTROLS
_FIELD_LINE = ("R_n", "C_n", "q_0", "q_u", "R_p", "eps_zero", "C_eps", "R_l")


def _read_field(reader: AbaqusInputReader, block: AbaqusKeywordBlock, ctrl: Any) -> None:
    f = ctrl.field
    for text, name in zip(block.data_lines[0].split(","), _FIELD_LINE):
        if not text.strip():
            continue
        value = float(text)
        setattr(f, name, value)
        if name in ("q_0", "q_u") or (name in ("eps_zero", "C_eps", "R_l") and value != getattr(type(f), name)):
            reader.unapplied_field_controls.append((f"{name}={value:g}", block))
    ctrl.tolerance_engine.R_n_base = f.R_n
    ctrl.tolerance_engine.C_n_base = f.C_n
    ctrl.tolerance_engine.R_p_base = f.R_p


def report_unapplied_controls(reader: AbaqusInputReader) -> None:
    """One warning per deck, after parsing, for every control value that was stored but not used."""
    entries = getattr(reader, "unapplied_field_controls", None)
    if entries:
        items = ", ".join(dict.fromkeys(entry for entry, _ in entries))
        reader.report("warning", "unsupported-feature",
                      f"*CONTROLS, PARAMETERS=FIELD: {items}. This program does not use these values; it scales "
                      "residuals by the largest current force and applies R_n, C_n and R_P only.", entries[0][1])
    entries = getattr(reader, "unapplied_controls", None)
    if not entries:
        return
    items = ", ".join(dict.fromkeys(entry for entry, _ in entries))
    reader.report("warning", "unsupported-feature",
                  f"*CONTROLS, PARAMETERS=TIME INCREMENTATION: {items}. This program does not use these "
                  f"values; it computes with a fixed rule instead: {_FIXED_INCREMENT_RULE}.", entries[0][1])


def _read_time_incrementation(reader: AbaqusInputReader, block: AbaqusKeywordBlock, ctrl: Any) -> None:
    """Store every data item at its documented position and report the ones the solve ignores."""
    discontinuous = str(block.params.get("analysis", "DEFAULT")).strip().upper() == "DISCONTINUOUS"
    # positions are per line: a trailing comma does not continue a line here
    for line, items in zip(block.data_lines, _TIME_INCREMENTATION_LINES):
        for text, (symbol, attr, default) in zip(line.split(","), items):
            if not text.strip():
                continue
            value = float(text)
            if isinstance(getattr(ctrl.time_incrementation, attr), int):
                value = int(value)
            if discontinuous and attr in ("I_0", "I_R"):    # ANALYSIS=DISCONTINUOUS overrides them
                continue
            if attr == "I_0" and value < 3:
                raise ValueError(f"*CONTROLS, PARAMETERS=TIME INCREMENTATION: I_0 must be at least 3, got {value}")
            setattr(ctrl.time_incrementation, attr, value)
            defaults = default if isinstance(default, tuple) else (default,)
            if attr not in _TIME_INCREMENTATION_APPLIED and value not in defaults:
                wanted = " or ".join(f"{d:g}" for d in defaults)
                reader.unapplied_controls.append((f"{symbol}={value:g} (Abaqus default {wanted})", block))


@GLOBAL_KEYWORD_REGISTRY.register(
    "CONTROLS",
    valid_contexts={KeywordContext.GLOBAL, KeywordContext.STEP},
    support="FULL",
    params={
        "PARAMETERS": ParamSpec(
            "PARAMETERS",
            default="TIME INCREMENTATION",
            choices=["TIME INCREMENTATION", "FIELD", "LINE SEARCH", "CONSTRAINTS", "STEP"],
            aliases=["PARAMETER"],
            control=True,
        ),
        "ANALYSIS": ParamSpec(
            "ANALYSIS",
            default="DEFAULT",
            choices=["DEFAULT", "DISCONTINUOUS"],
            control=True,
        ),
        "RESET": ParamSpec("RESET", type=bool, default=False, control=True),
        # Keywords Guide: FIELD defaults to GLOBAL (all fields), not DISPLACEMENT. The handler does not
        # read it (CONVERGENCE CHECK and the data lines apply to the displacement solve).
        "FIELD": ParamSpec("FIELD", default="GLOBAL", control=True),
        "TYPE": ParamSpec("TYPE", supported=False, control=True),
        "CONVERGENCE CHECK": ParamSpec(
            "CONVERGENCE CHECK",
            default="STRICT",
            choices=["STRICT", "MODERATE", "RELAXED", "CONCEPT DESIGN", "STANDARD", "OFF"],
            aliases=["CONVERGENCE_CHECK"],
            control=True,
        ),
    },
    rows=RowSpec(min_columns=0, max_columns=13),
    description="Specify solution control parameters and convergence criteria",
)
def _handle_controls(reader: AbaqusInputReader, block: AbaqusKeywordBlock) -> None:
    # 1. Resolve target SolutionControl
    step = getattr(reader, "current_step", None)
    if step is not None:
        ctrl = getattr(step, "control", None)
        if ctrl is None:
            ctrl_name = f"{step.name}_CONTROL"
            ctrl = reader.model.SolutionControl(name=ctrl_name)
            step.control = ctrl
        if not getattr(ctrl, "_deck_specified", False):
            # controls stay in effect in the later steps: start from those of the previous step that has any
            before = [s.control for s in reader.model.steps.values()
                      if s is not step and getattr(getattr(s, "control", None), "_deck_specified", False)]
            # the first step starts from the *CONTROLS given ahead of it
            base = before[-1] if before else reader.model.solution_controls.get("DEFAULT")
            if base is not None:
                for key in ("field", "time_incrementation", "line_search", "tolerance_engine", "convergence_check",
                            "preset", "adaptive_convergence", "max_relax_factor"):
                    setattr(ctrl, key, copy.deepcopy(getattr(base, key)))
            ctrl._deck_specified = True
        reader.model.solution_controls[ctrl.name] = ctrl
    else:
        ctrl = reader.model.solution_controls.get("DEFAULT")
        if ctrl is None:
            ctrl = reader.model.SolutionControl(name="DEFAULT")
            reader.model.solution_controls["DEFAULT"] = ctrl
        ctrl._deck_specified = True


    # 2. Check RESET
    if block.params.get("reset", False) or "reset" in block.params:
        ctrl.apply_preset("STANDARD")
        ctrl.set_convergence_check("STRICT")
        ctrl.line_search = LineSearchControl()

    # 3. Check ANALYSIS=DISCONTINUOUS
    analysis = str(block.params.get("analysis", "DEFAULT")).strip().upper()
    if analysis == "DISCONTINUOUS":     # Abaqus changes these two counts only, no tolerance
        ctrl.time_incrementation.I_0, ctrl.time_incrementation.I_R = 8, 10

    # 4. Check CONVERGENCE CHECK
    conv_check = block.params.get("convergence check", block.params.get("convergence_check"))
    if conv_check:
        # Keywords Guide semantics (which tests apply, how they are joined) -- not a tolerance
        # preset. The tolerances stay whatever the FIELD data line / ANALYSIS= set.
        if str(conv_check).strip().upper() != "OFF":
            ctrl.set_convergence_check(conv_check)

    # 5. Parse data lines according to PARAMETERS type
    param_type = str(block.params.get("parameters", "TIME INCREMENTATION")).strip().upper()
    if param_type == "TIME INCREMENTATION":
        _read_time_incrementation(reader, block, ctrl)
        return
    if param_type == "FIELD" and block.data_lines:
        _read_field(reader, block, ctrl)
        return
    rows = _parse_data_rows(block.data_lines, dtype=float, default=None)

    if param_type == "LINE SEARCH" and rows:
        row0 = rows[0]
        ls = ctrl.line_search
        if len(row0) > 0 and row0[0] is not None:
            ls.N_ls = int(row0[0])
        if len(row0) > 1 and row0[1] is not None:
            ls.s_ls = float(row0[1])
        if len(row0) > 2 and row0[2] is not None:
            ls.f_ls = float(row0[2])
        if len(row0) > 3 and row0[3] is not None:
            ls.eta_ls = float(row0[3])
        # the deck actually gave the record (vs the dataclass defaults), read
        # by DynamicSolver2D.solve to wire N^ls into the Newton loop
        ls._deck_specified = True


@GLOBAL_KEYWORD_REGISTRY.register(
    "CONTACT CONTROLS",
    valid_contexts={KeywordContext.GLOBAL, KeywordContext.ASSEMBLY, KeywordContext.STEP},
    aliases=["CONTACTCONTROLS"],
    support="FULL",
    params={
        "NAME": ParamSpec("NAME", default=None),
        "MASTER": ParamSpec("MASTER", default=None, aliases=["MAIN"]),
        "SLAVE": ParamSpec("SLAVE", default=None, aliases=["SECONDARY"]),
        "STABILIZE": ParamSpec("STABILIZE", default=None),
        "APPROACH": ParamSpec("APPROACH", type=bool, default=False),
        "RESET": ParamSpec("RESET", type=bool, default=False),
        "ABSOLUTE PENETRATION TOLERANCE": ParamSpec(
            "ABSOLUTE PENETRATION TOLERANCE",
            type=float,
            default=None,
            aliases=["ABSOLUTE_PENETRATION_TOLERANCE"],
        ),
        "RELATIVE PENETRATION TOLERANCE": ParamSpec(
            "RELATIVE PENETRATION TOLERANCE",
            type=float,
            default=None,
            aliases=["RELATIVE_PENETRATION_TOLERANCE"],
        ),
        "TANGENT FRACTION": ParamSpec(
            "TANGENT FRACTION",
            type=float,
            default=0.0,
            aliases=["TANGENT_FRACTION"],
        ),
        "STIFFNESS SCALE FACTOR": ParamSpec(
            "STIFFNESS SCALE FACTOR",
            type=float,
            default=1.0,
            aliases=["STIFFNESS_SCALE_FACTOR"],
        ),
        "CPSET": ParamSpec("CPSET", default=None),
        # Abaqus 2026: contact-related convergence criteria (STRICT default). The 2026 keyword
        # reference was not available when this was written -- placement on *CONTACT CONTROLS
        # follows the 2026 release summary and is unconfirmed.
        "CONVERGENCE CHECK": ParamSpec(
            "CONVERGENCE CHECK",
            default="STRICT",
            choices=["STRICT", "MODERATE", "RELAXED", "CONCEPT DESIGN"],
            aliases=["CONVERGENCE_CHECK"],
        ),
    },
    rows=RowSpec(min_columns=0, max_columns=4),
    description="Define contact controls and stabilization parameters",
)
def _handle_contact_controls(reader: AbaqusInputReader, block: AbaqusKeywordBlock) -> None:
    ctrl_name = block.params.get("name")
    if not ctrl_name:
        ctrl_name = f"ContCtrl-{len(reader.model.contact_controls) + 1}"

    damping_coeff = None
    tangent_fraction = float(block.params.get("tangent fraction", block.params.get("tangent_fraction", 0.0)))
    clearance = None
    ramp_down = 0.0

    rows = _parse_data_rows(block.data_lines, dtype=float, default=None)
    if rows:
        row0 = rows[0]
        if len(row0) > 0 and row0[0] is not None:
            damping_coeff = float(row0[0])
        if len(row0) > 1 and row0[1] is not None:
            tangent_fraction = float(row0[1])
        if len(row0) > 2 and row0[2] is not None:
            clearance = float(row0[2])
        if len(row0) > 3 and row0[3] is not None:
            ramp_down = float(row0[3])

    stab_val = block.params.get("stabilize")
    factor = float(block.params.get("stiffness scale factor", block.params.get("stiffness_scale_factor", 1.0)))
    if stab_val is not None:
        try:
            factor = float(stab_val)
            stabilize = "AUTOMATIC"
        except (ValueError, TypeError):
            stabilize = str(stab_val).upper()
    else:
        stabilize = "AUTOMATIC" if damping_coeff is not None else None

    abs_pen = block.params.get("absolute penetration tolerance", block.params.get("absolute_penetration_tolerance"))
    rel_pen = block.params.get("relative penetration tolerance", block.params.get("relative_penetration_tolerance"))
    main, secondary = block.params.get("master"), block.params.get("slave")
    if (main is None) != (secondary is None):
        raise ValueError("*CONTACT CONTROLS: MASTER and SLAVE identify a contact pair together; give both or neither.")

    ctrl = reader.model.ContactControl(
        name=ctrl_name,
        stabilize=stabilize,
        factor=factor,
        dampingCoefficient=damping_coeff,
        tangentFraction=tangent_fraction,
        rampDownFactor=ramp_down,
        clearance=clearance,
        absolutePenetrationTolerance=abs_pen,
        relativePenetrationTolerance=rel_pen,
        approach=bool(block.params.get("approach", False)),
        convergenceCheck=block.params.get("convergence check", block.params.get("convergence_check")),
    )
    if abs_pen is not None or rel_pen is not None:
        if main is not None:
            ctrl.surfaces = (str(main).upper(), str(secondary).upper())
        elif block.params.get("cpset") is not None:
            reader.report("gap", "unsupported-feature",
                          "*CONTACT CONTROLS, CPSET: contact pair sets are not supported, so the "
                          "penetration tolerance on this keyword is not applied to any pair.", block)
        else:
            reader.model.default_contact_control = ctrl


@GLOBAL_KEYWORD_REGISTRY.register(
    "CONTACT STABILIZATION",
    valid_contexts={KeywordContext.GLOBAL, KeywordContext.ASSEMBLY, KeywordContext.STEP},
    aliases=["CONTACTSTABILIZATION"],
    support="FULL",
    params={
        "RESET": ParamSpec("RESET", type=bool, default=False),
        # a number, or USER ADAPTIVE (then one data line of scale values)
        "SCALE FACTOR": ParamSpec("SCALE FACTOR", default=None, aliases=["SCALE_FACTOR"]),
        "TANGENT FRACTION": ParamSpec("TANGENT FRACTION", type=float, default=0.0, aliases=["TANGENT_FRACTION"]),
        "AMPLITUDE": ParamSpec("AMPLITUDE", default=None),
        "RANGE": ParamSpec("RANGE", type=float, default=None),
        "REDUCTION PER INCREMENT": ParamSpec(
            "REDUCTION PER INCREMENT",
            type=float,
            default=None,
            aliases=["REDUCTION_PER_INCREMENT"],
        ),
    },
    rows=RowSpec(min_columns=0, max_columns=8),
    description="Define contact stabilization controls for general contact",
)
def _handle_contact_stabilization(reader: AbaqusInputReader, block: AbaqusKeywordBlock) -> None:
    """*CONTACT STABILIZATION (Abaqus 2024 Keywords Guide). No NAME: the record gets the CAE default
    name ContStab-n. Data lines are surface pairs of general contact (first name omitted = the whole
    general-contact domain; second omitted or equal = the first with itself), or, with
    SCALE FACTOR=USER ADAPTIVE, one line of up to eight scale values in descending order."""
    name = f"ContStab-{len(reader.model.contact_stabilizations) + 1}"
    p = block.params
    reset = bool(p.get("reset", False))
    if reset and any(p.get(k) is not None for k in
                     ("scale factor", "tangent fraction", "amplitude", "range", "reduction per increment")):
        reader.report("error", "bad-value",
                      "*CONTACT STABILIZATION, RESET cannot be used with any other parameter", block)
        return
    if reset and block.data_lines:
        reader.report("error", "bad-row", "*CONTACT STABILIZATION, RESET has no data lines", block)
        return

    raw_scale = p.get("scale factor")
    user_adaptive = raw_scale is not None and str(raw_scale).strip().upper() == "USER ADAPTIVE"
    try:
        factor = 1.0 if (raw_scale is None or user_adaptive) else float(raw_scale)
    except (TypeError, ValueError):
        reader.report("error", "bad-value",
                      f"*CONTACT STABILIZATION, SCALE FACTOR={raw_scale!r}: a number or USER ADAPTIVE", block)
        return
    tangent_fraction = float(p.get("tangent fraction") or 0.0)
    rng = p.get("range")
    clearance = float(rng) if rng is not None else None
    rpi = p.get("reduction per increment")
    reduction = float(rpi) if rpi is not None else 0.1

    lines = [ln for ln in block.data_lines if str(ln).strip()]
    surface_pairs = []
    scale_values = None
    if user_adaptive:
        rows = _parse_data_rows(lines, dtype=float, default=None)
        vals = [float(v) for row in rows for v in row if v is not None]
        if len(rows) != 1 or not vals or len(vals) > 8 or any(b > a for a, b in zip(vals, vals[1:])):
            reader.report("error", "bad-row",
                          "*CONTACT STABILIZATION, SCALE FACTOR=USER ADAPTIVE: one data line of up to "
                          "eight scale values in descending order", block)
            return
        scale_values = vals
    else:
        for ln in lines:
            cols = [c.strip().upper() for c in str(ln).split(",")]
            first = cols[0] or None
            second = cols[1] if len(cols) > 1 and cols[1] else first
            surface_pairs.append((first, second))

    stab = reader.model.ContactStabilization(
        name=name,
        factor=factor,
        tangentFraction=tangent_fraction,
        clearance=clearance,
    )
    stab.reduction_per_increment = reduction
    stab.user_adaptive_scale = scale_values
    stab.surface_pairs = surface_pairs
    stab.amplitude = p.get("amplitude")
    stab.reset = reset
    # The solver applies stabilization only through a contact control named on a contact pair; this
    # keyword has no name and applies to general contact, so nothing would use it: say so.
    reader.report("gap", "unsupported-feature",
                  "*CONTACT STABILIZATION: stabilization for general contact is not applied by the solver; "
                  "the settings are stored but have no effect on the analysis.", block)
