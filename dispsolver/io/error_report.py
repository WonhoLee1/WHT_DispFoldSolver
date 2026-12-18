"""Text shown when a deck is refused for input errors: where, the line itself, what is
wrong, and what the keyword expects (taken from the keyword's own schema)."""

from __future__ import annotations

import os
import re
import typing
from typing import Dict, List, Optional

from dispsolver.io.diagnostics import BlockingDiagnostics, Diagnostics, Loc


class InputDeckError(BlockingDiagnostics):
    """The deck has input errors; nothing was solved."""


_AT = re.compile(r"([^\s:'\"()\[\]]+\.\w+):(\d+)")
_QUOTED = re.compile(r"'([^']+)'")


def _read_lines(path: str, cache: Dict[str, List[str]]) -> List[str]:
    if path not in cache:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                cache[path] = f.read().splitlines()
        except OSError:
            cache[path] = []
    return cache[path]


def _data_line_naming(lines: List[str], n: int, names: List[str]) -> int:
    """Line n is a keyword line: the data line under it that holds one of `names`, else n."""
    for i in range(n, len(lines)):
        s = lines[i].strip()
        if s.startswith("*") and not s.startswith("**"):
            break
        items = {c.strip().strip('"').upper() for c in s.split(",")}
        if not s.startswith("**") and any(nm.upper() in items for nm in names):
            return i + 1
    return n


def _locate(d, inp_path: str, cache: Dict[str, List[str]]) -> Optional[Loc]:
    """The most precise place the diagnostic names: the last 'file:line' of its text (a data
    line comes after its keyword line there), else its own location. A name quoted in the text
    moves a keyword line on to the data line that holds the name."""
    file = d.loc.file if d.loc is not None and d.loc.file else inp_path
    here = os.path.dirname(inp_path)
    places = [(n, int(ln)) for n, ln in reversed(_AT.findall(d.message))]
    if d.loc is not None:
        places.append((os.path.basename(file), d.loc.line))
    for name, line in places:
        for cand in (file, inp_path, os.path.join(here, name)):
            if os.path.basename(cand) == name and os.path.exists(cand):
                lines = _read_lines(cand, cache)
                if 0 < line <= len(lines) and lines[line - 1].lstrip().startswith("*"):
                    line = _data_line_naming(lines, line, _QUOTED.findall(d.message))
                return Loc(cand, line)
    return d.loc


def _keyword_above(lines: List[str], n: int) -> str:
    for ln in reversed(lines[:n]):
        s = ln.strip()
        if s.startswith("*") and not s.startswith("**"):
            return s[1:].split(",")[0].strip().upper()
    return ""


def _is_optional(tp) -> bool:
    return type(None) in typing.get_args(tp)


def expected_format(keyword: str) -> List[str]:
    """Parameters and data line of `keyword`, as this reader takes them ([] when unknown)."""
    from dispsolver.io.keyword_registry import GLOBAL_KEYWORD_REGISTRY
    spec = GLOBAL_KEYWORD_REGISTRY.get_handler(keyword)
    if spec is None:
        return []
    names = sorted({p.name for p in spec.params.values() if p.supported})
    out = [f"*{keyword}" + (f", [{', '.join(names)}]" if names else "")]
    row = getattr(spec.schema, "Row", None) if spec.schema is not None else None
    if row is not None:
        cols = []
        for name, tp in typing.get_type_hints(row).items():
            if name.startswith("_"):
                continue
            if typing.get_origin(tp) is tuple:
                cols.append(f"{name}1, {name}2, ...")
            else:
                cols.append(f"[{name}]" if hasattr(row, name) or _is_optional(tp) else name)
        out.append(", ".join(cols))
    elif spec.rows is not None and spec.rows.description:
        out.append(spec.rows.description)
    return out


def format_input_errors(diagnostics: Diagnostics, inp_path: str) -> str:
    errors = diagnostics.of("error")
    cache: Dict[str, List[str]] = {}
    bar = "=" * 100
    out = [bar, f" INPUT ERRORS: {len(errors)} in {os.path.basename(inp_path)} -- nothing was solved", bar]
    placed = [(_locate(d, inp_path, cache), d) for d in errors]
    placed.sort(key=lambda t: (t[0] is None, t[0].line if t[0] is not None and
                               os.path.abspath(t[0].file) == os.path.abspath(inp_path) else 0))
    for i, (loc, d) in enumerate(placed, 1):
        out.append(f"[{i}] {loc if loc is not None else os.path.basename(inp_path)}   ({d.code})")
        lines = _read_lines(loc.file, cache) if loc is not None and loc.file else []
        kw = ""
        if loc is not None and 0 < loc.line <= len(lines):
            kw = _keyword_above(lines, loc.line)
            out.append(f"      line     : {lines[loc.line - 1].strip()}")
        out.append(f"      problem  : {d.message}")
        fmt = expected_format(kw) if kw else []
        if fmt:
            out.append(f"      expected : {fmt[0]}")
            out += [f"                 {ln}" for ln in fmt[1:]]
        out.append("")
    gaps = diagnostics.of("gap")
    if gaps:
        out.append(f" Also {len(gaps)} item(s) this solver does not represent (not errors):")
        out += [f"   - {g.message}" for g in gaps[:20]]
    out += [f" Correct the {len(errors)} error(s) above and run again.", bar]
    return "\n".join(out)
