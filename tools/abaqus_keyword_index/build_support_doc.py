"""
tools/abaqus_keyword_index/build_support_doc.py
===============================================
Write docs/abaqus_keyword_support.md: every keyword of the Abaqus Keywords Guide
against what this reader declares for it.

The tables come from the code (the keyword registry, the schema classes and
abaqus_keyword_index.json), so they cannot drift from it; nothing is typed by
hand. Regenerate after adding or changing a keyword:

    python -m tools.abaqus_keyword_index.build_support_doc           # write
    python -m tools.abaqus_keyword_index.build_support_doc --check   # exit 1 when stale
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "dispsolver" / "io" / "abaqus_keyword_index.json"
BENCHMARK_DIR = ROOT / "benchmark_inp"
OUT = ROOT / "docs" / "abaqus_keyword_support.md"

LEVELS = ("FULL", "PARTIAL", "STUB", "IGNORED")
MEANING = {
    "FULL": "읽어서 모델에 반영한다. 아래 표의 미지원 매개변수는 제외",
    "PARTIAL": "일부 형태만 반영한다",
    "STUB": "구현이 끝났다고 선언하지 않은 것. 실제 동작은 키워드마다 다르다(아래 참고)",
    "IGNORED": "결과에 영향이 없다고 보고 무시한다",
}


def _squash(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _index_params(entry: dict) -> dict:
    """Parameter name -> documented values, over every usage of the keyword."""
    out: dict = {}
    for usage in entry.get("usages", []):
        for p in list(usage.get("required", [])) + list(usage.get("optional", [])):
            out.setdefault(p["name"].upper(), set()).update(p.get("values") or [])
    return out


def _deck_counts() -> collections.Counter:
    """Keyword -> number of local benchmark decks using it (empty without the decks)."""
    counts: collections.Counter = collections.Counter()
    for path in BENCHMARK_DIR.rglob("*.inp"):
        seen = set()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("*") and not line.startswith("**"):
                seen.add(_squash(line[1:].split(",")[0]))
        counts.update(seen)
        counts["#decks"] += 1
    return counts


def _rows():
    import dispsolver.io.abaqus_reader  # noqa: F401  registers every keyword
    from dispsolver.io.keyword_registry import GLOBAL_KEYWORD_REGISTRY
    from dispsolver.io.schema import SCHEMA_KEYWORDS

    specs = {}
    for spec in GLOBAL_KEYWORD_REGISTRY.all_specs().values():
        specs[_squash(spec.name)] = spec
    schemas = {_squash(n): c for n, c in SCHEMA_KEYWORDS.items()}
    index = json.loads(INDEX.read_text(encoding="utf-8"))["keywords"]
    names = {_squash(n): n for n in index}
    for key, spec in specs.items():
        names.setdefault(key, spec.name)
    for key in sorted(names, key=lambda k: names[k]):
        entry = index.get(names[key])
        yield names[key], key, entry, specs.get(key), schemas.get(key)


def _gaps(entry, spec, schema) -> tuple:
    """(unsupported or undeclared parameters, value limits, ignored solution controls)."""
    documented = _index_params(entry) if entry else {}
    missing, limited, control = [], [], []
    declared = set()
    if schema is not None:
        for s in schema.Params._fields:
            declared.add(_squash(s.abq))
            if s.unsupported:
                missing.append(s.abq)
            elif s.control:
                control.append(s.abq)
            elif s.supported:
                limited.append(f"{s.abq}={'/'.join(s.supported)}")
    elif spec is not None:
        for name, p in (spec.params or {}).items():
            declared.add(_squash(name))
            if not getattr(p, "supported", True):
                missing.append(name)
            elif getattr(p, "control", False):
                control.append(name)
    missing += [n for n in documented if _squash(n) not in declared]
    return sorted(set(missing)), sorted(limited), sorted(control)


def build() -> str:
    rows = list(_rows())
    decks = _deck_counts()
    n_decks = decks.pop("#decks", 0)
    known = [r for r in rows if r[3] is not None]
    unknown = [r for r in rows if r[3] is None]
    in_index = sum(1 for r in known if r[2] is not None)
    by_level = collections.Counter(r[3].support for r in known)

    out = [
        "# Abaqus 키워드 호환표",
        "",
        "> 자동 생성 문서다. 직접 고치지 않는다. 생성: `python -m tools.abaqus_keyword_index.build_support_doc`",
        "",
        "키워드 등록부(`dispsolver/io/keywords/`)와 Abaqus Keywords Guide 색인(`abaqus_keyword_index.json`)을 대조했다.",
        "지원 등급은 **코드가 선언한 값**이며 해석 결과의 정확도를 보증하지 않는다. 알려진 오류는 `MASTER_PLAN.md` §4.4를 본다.",
        "",
        "## 요약",
        "",
        f"- Keywords Guide 키워드 {sum(1 for r in rows if r[2] is not None)}개 중 {in_index}개를 등록했다. 나머지는 읽을 때 진단을 남긴다.",
    ]
    extra = [r[0] for r in known if r[2] is None]
    if extra:
        out.append(f"- 색인에 없는 등록 키워드: {', '.join('`*' + n + '`' for n in extra)}.")
    if n_decks:
        out.append(f"- \"덱\" 열은 `benchmark_inp/`의 `.inp` {n_decks}개 중 그 키워드를 쓰는 파일 수다.")
    out += ["", "| 등급 | 개수 | 뜻 |", "|---|---:|---|"]
    out += [f"| {lv} | {by_level.get(lv, 0)} | {MEANING[lv]} |" for lv in LEVELS]
    out += [
        "", "`STUB` 중 확인한 것(2026-12-16, 3D 2요소 덱): `*COUPLING`과 `*KINEMATIC`은 구속으로 풀린다. `*MPC`는 모델에 저장되고 "
        "풀 때 `NotImplementedError`로 거부된다. `*OUTPUT`과 `*NODE OUTPUT`은 출력 요청으로 쓰인다. 나머지 `STUB`은 확인하지 않았다.",
        "", "## 등록된 키워드", "",
        "\"미지원 매개변수\"는 미지원으로 선언했거나 등록부에 선언이 없는 Keywords Guide 매개변수다.",
        "\"무시\"는 풀이 제어 매개변수로, 정보 진단만 남긴다.", "",
        "| 키워드 | 등급 | 덱 | 지원하는 값 | 미지원 매개변수 | 무시 |", "|---|---|---:|---|---|---|",
    ]
    for name, key, entry, spec, schema in known:
        missing, limited, control = _gaps(entry, spec, schema)
        out.append(f"| `*{name}` | {spec.support} | {decks.get(key, 0) if n_decks else ''} | {_cell(', '.join(limited))} "
                   f"| {_cell(', '.join(missing))} | {_cell(', '.join(control))} |")
    used = sorted((r for r in unknown if decks.get(r[1])), key=lambda r: (-decks[r[1]], r[0]))
    if used:
        out += ["", "## 미등록 키워드: 로컬 덱에서 쓰는 것", "", "많이 쓰는 순서다. 다음 구현 후보를 고를 때 쓴다.", "",
                "| 키워드 | 덱 | 제품 |", "|---|---:|---|"]
        out += [f"| `*{n}` | {decks[k]} | {_cell(', '.join(p.replace('Abaqus/', '') for p in e.get('products', [])))} |"
                for n, k, e, _s, _c in used]
    rest = [r[0] for r in unknown if not decks.get(r[1])]
    out += ["", "## 미등록 키워드: 그 밖", "", ", ".join(f"`*{n}`" for n in rest) + "."]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when the document is stale")
    args = ap.parse_args(argv)
    text = build()
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("up to date" if same else f"stale: {OUT.relative_to(ROOT)}")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
