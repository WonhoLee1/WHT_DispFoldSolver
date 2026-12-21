"""Constants a material law cannot do without: a missing one is an error, never a made-up value."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

INCOMPRESSIBLE = ("*HYPERELASTIC: incompressible hyperelasticity (D=0) is not implemented "
                  "(no hybrid / incompressible path consumes it)")


_UPPER = {"C10", "C01", "C20", "C30", "D1", "D2", "D3"}


def constants(hyper: Any, flat: Mapping[str, Any]) -> dict:
    """Hyperelastic constants by lower-case name; the nested *hyper* block wins over the flat keys."""
    out: dict = {}
    for source in (flat, hyper or {}):
        out.update({(k.lower() if k in _UPPER else k): v for k, v in source.items() if v is not None})
    return out


def check_relaxation_times(label: str, prony: Sequence[Sequence[float]]) -> None:
    """A Prony row is (g, k, tau) or (g, tau); an omitted tau is read as 0, which is no relaxation law."""
    for row in prony or []:
        if not float(row[2] if len(row) > 2 else row[1]) > 0.0:
            raise NotImplementedError(f"{label}: Prony term {tuple(row)} without a relaxation time tau > 0")


def require(label: str, kind: str, sources: Sequence[Mapping[str, Any]], needed: Sequence[Sequence[str]] = (),
            d: Sequence[str] = (), bulk: Sequence[str] = ()) -> None:
    """Refuse when a constant is in none of *sources*.

    needed: groups of alternative keys, one of each group must be given.
    d: keys of the compressibility D (or a list whose first entry is D1); D = 0, also an omitted D,
    which Abaqus reads as 0, is incompressible. bulk: keys of a bulk modulus that replaces D.
    """
    def find(keys):
        for key in keys:
            for source in sources:
                if source.get(key) is not None:
                    return source[key]
        return None

    missing = [" or ".join(keys) for keys in needed if find(keys) is None]
    compressibility = find(d)
    if isinstance(compressibility, (list, tuple)):
        compressibility = compressibility[0] if compressibility else None
    if compressibility is not None and float(compressibility) == 0.0:
        raise NotImplementedError(f"{label}: {INCOMPRESSIBLE}")
    reason = ""
    if (d or bulk) and compressibility is None and find(bulk) is None:
        missing.append(" or ".join(list(d[:1]) + list(bulk[:1])))
        if d:
            reason = f". An omitted D is 0: {INCOMPRESSIBLE}"
    if missing:
        raise NotImplementedError(f"{label}: {kind} without {', '.join(missing)}; no default is assumed{reason}")


def check_material(m: Any, upper_type: str) -> None:
    """The constants the flattening of a Material is about to read, per branch and with the keys that branch reads."""
    label = f"material {m.name!r}"
    hyp = m.hyperelastic or {}
    ex = m.extra_params
    attrs = {k: getattr(m, k) for k in ("c10", "C10", "d1", "D1", "mu", "lambda_m", "K")
             if isinstance(getattr(m, k, None), (int, float))}
    c10, d1 = ("c10", "C10"), ("d1", "D1")

    def need(kind, sources, needed=(), d=(), bulk=()):
        require(label, kind, sources, needed, d, bulk)

    ogden = (("mu_list",), ("alpha_list",))
    if upper_type in ("MOONEY_RIVLIN", "MOONEY-RIVLIN"):
        need("Mooney-Rivlin", (hyp, ex), (("c10",),), ("d1",))
    elif upper_type == "OGDEN":
        need("Ogden", (hyp, ex), ogden, ("d_list",))
    elif upper_type == "POLYNOMIAL":
        need("polynomial", (hyp, ex), (("c10",),), ("d1",))
    elif upper_type in ("ARRUDA_BOYCE", "ARRUDA-BOYCE"):
        need("Arruda-Boyce", (hyp, ex, attrs), (("mu",), ("lambda_m",)), ("d",), ("K",))
    elif upper_type == "YEOH":
        need("Yeoh", (hyp, attrs), (c10,), d1)
    elif upper_type in ("NEO_HOOKEAN", "HYPERELASTIC"):
        kind = hyp.get("model", "").upper()
        if "MOONEY" in kind:
            need("Mooney-Rivlin", (hyp,), (("c10",),), ("d1",))
        elif "OGDEN" in kind:
            need("Ogden", (hyp,), ogden, ("d_list",))
        elif "REDUCED" in kind and "POLYNOMIAL" in kind:
            need("reduced polynomial", (hyp,), (c10,), d1)
        elif "POLYNOMIAL" in kind:
            need("polynomial", (hyp,), (("c10",),), ("d1",))
        elif "MARLOW" in kind:
            need("Marlow (no test-data fit)", (hyp,), (("c10", "mu"),), ("d1",), ("K",))
        elif "ARRUDA" in kind:
            need("Arruda-Boyce", (hyp,), (("mu",), ("lambda_m",)), ("d",), ("K",))
        elif "YEOH" in kind:
            need("Yeoh", (hyp,), (c10,), d1)
        else:
            given = [{**attrs, **hyp}]
            derived_from_elastic = m.elastic and not (any(k in given[0] for k in c10) and any(k in given[0] for k in d1))
            if not derived_from_elastic:
                need("neo-Hooke", given, (c10,), d1)
    elif upper_type in ("VISCOELASTIC", "HYPER_VISCOELASTIC"):
        prony = m.viscoelastic_prony or ex.get("prony")
        check_relaxation_times(label, prony)
        if not prony:
            need("Prony viscoelasticity (no Prony table)", (ex,), (("g1",), ("tau1",)))
            return
        if not (m.hyperelastic or upper_type == "HYPER_VISCOELASTIC"):
            return
        base = hyp.get("model", ex.get("base", "NEO_HOOKEAN")).upper()
        if "ARRUDA" in base:
            need("Arruda-Boyce base", (ex, hyp), (("mu",), ("lambda_m",)), ("d",), ("K",))
        elif "YEOH" in base:
            need("Yeoh base", (ex, hyp), (("c10",),), ("d1",))
        elif "NEO" in base:
            given = {k: hyp[k] for k in ("c10", "d1") if k in hyp}
            given.update({k: ex[k] for k in ("mu", "K") if k in ex})
            need("neo-Hooke base", (given,), (("c10", "mu"),), ("d1",), ("K",))
    elif upper_type in ("DRUCKER_PRAGER", "DRUCKER-PRAGER", "DP"):
        dp = ex.get("drucker_prager") or {}
        need("Drucker-Prager", (dp, ex), (("beta",), ("d0",)))


def require_material_for(eid: int, elem: Any, pid: Any, materials: Mapping[Any, Any]) -> None:
    """A per-pid material dict was given: every element that takes a material must find its pid in it."""
    from dispsolver.model.assembly import _SECTIONLESS_ELEMENT_PREFIXES
    if str(elem.elem_type).upper().startswith(_SECTIONLESS_ELEMENT_PREFIXES):
        return
    given = f"the materials given define pid(s) {list(materials)}" if materials else "no material was given"
    raise NotImplementedError(
        f"element {eid} (pid {pid}, {elem.elem_type}) has no material: {given}; no default is assumed")
