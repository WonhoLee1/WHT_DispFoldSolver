"""*CONTACT INTERFERENCE: overclosures that are resolved gradually over a step.

Abaqus/Standard replaces the contact condition h(t) <= 0 (h: penetration) by h(t) - v(t) <= 0.
The allowed penetration v is applied at the start of the step and, without an amplitude, ramped
linearly to zero at its end.  SHRINK takes v from the initial overclosure of every slave node;
finite-sliding surface-to-surface contact uses the largest one for all initially closed nodes.

Source: Abaqus 2025 Analysis User's Guide, "Modeling Contact Interference Fits in
Abaqus/Standard", and Keywords Guide, *CONTACT INTERFERENCE.  The guide does not say whether
the amplitude multiplies v or replaces it; a multiplier is assumed, as for other amplitudes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from dispsolver.model.step_plan import step_start_total_time


@dataclass(frozen=True)
class ContactInterference:
    """One data line of *CONTACT INTERFERENCE, TYPE=CONTACT PAIR."""
    slave: str
    master: str
    value: Optional[float] = None  # reference allowable interference; None: SHRINK
    amplitude: Optional[str] = None


def _pair_constraint(record: ContactInterference, model: Any, step: Any, constraints: List[Any]) -> Any:
    def region(r: Any) -> str:
        return str(getattr(r, "name", r)).upper()

    pairs = list(model.interactions.values()) + [entry.entity for entry in step.interactions.values()]
    names = {p.name for p in pairs if hasattr(p, "constraint_enforcement") and hasattr(p, "master")
             and (region(p.slave), region(p.master)) == (record.slave.upper(), record.master.upper())}
    found = [c for c in constraints if getattr(c, "name", None) in names]
    where = f"*CONTACT INTERFERENCE ({record.slave}, {record.master})"
    if len(found) != 1:
        raise ValueError(f"{where}: {len(found)} active contact pairs match these surfaces")
    if not hasattr(found[0], "set_allowed_penetration"):
        raise NotImplementedError(f"{where}: {type(found[0]).__name__} does not support interference")
    return found[0]


def interference_schedule(step: Any, model: Any, constraints: List[Any],
                          n_dof: int) -> Callable[[float, float], None]:
    """apply(step_time, step_period): set v on the contact constraints of the step."""
    entries: List[Tuple[Any, dict, Any]] = []
    for record in getattr(step, "contact_interferences", ()):
        c = _pair_constraint(record, model, step, constraints)
        if record.value is None:
            penetration = {n: max(0.0, h) for n, h in c.penetration(np.zeros(n_dof)).items()}
            if getattr(c, "shrink_uses_largest_penetration", False):
                largest = max(penetration.values())
                penetration = {n: largest if h > 0.0 else 0.0 for n, h in penetration.items()}
            entries.append((c, penetration, None))
        else:
            amplitude = None
            if record.amplitude is not None:
                amplitude = model.amplitudes.get(record.amplitude)
                if amplitude is None:
                    raise ValueError(f"*CONTACT INTERFERENCE: amplitude {record.amplitude!r} is not defined")
            entries.append((c, dict.fromkeys(c.penetration(np.zeros(n_dof)), record.value), amplitude))

    def apply(step_time: float, period: float) -> None:
        for c, v, amplitude in entries:
            total = getattr(amplitude, "time_type", "STEP") == "TOTAL"
            when = step_time + (step_start_total_time(step) if total else 0.0)
            factor = 1.0 - step_time / period if amplitude is None else amplitude.evaluate(when)
            c.set_allowed_penetration({n: factor * vn for n, vn in v.items()})

    if getattr(step, "removes_contact_interferences", False):  # OP=NEW
        for c in constraints:
            if hasattr(c, "set_allowed_penetration"):
                c.set_allowed_penetration({})
    return apply
