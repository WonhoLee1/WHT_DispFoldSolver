"""A/B: run the nlgeom=False static suites for CPE4I/CPE4R with HEAD versions of the two
changed element modules injected into sys.modules, to isolate the T6 change from
intermediate-commit drift."""
import importlib.util
import subprocess
import sys
import numpy as np

HEAD_CRW = subprocess.run(
    ["git", "-C", r"D:/PythonCodeStudy/wht_p2_1", "show", "HEAD:dispsolver/element2d/cr_wrapper_2d.py"],
    capture_output=True, text=True, encoding="utf-8").stdout
HEAD_C4CR = subprocess.run(
    ["git", "-C", r"D:/PythonCodeStudy/wht_p2_1", "show", "HEAD:dispsolver/element2d/cpe4_cr_numba.py"],
    capture_output=True, text=True, encoding="utf-8").stdout

import dispsolver.element2d as e2d  # ensure the package is imported first

for name, src in (("dispsolver.element2d.cr_wrapper_2d", HEAD_CRW),
                  ("dispsolver.element2d.cpe4_cr_numba", HEAD_C4CR)):
    mod = importlib.util.module_from_spec(importlib.util.find_spec(name))
    exec(compile(src, name, "exec"), mod.__dict__)
    sys.modules[name] = mod
    setattr(e2d, name.rsplit(".", 1)[-1], mod)
print("[A/B] injected HEAD versions of cr_wrapper_2d and cpe4_cr_numba")

from benchmark_element.benchmark_2d_mechanics import (
    run_volumetric_locking_test_2d, run_cooks_membrane_test_2d,
    run_bending_shear_locking_test_2d, run_multilayer_two_point_bending_test_2d,
)
for et in ("CPE4I", "CPE4R"):
    v = run_volumetric_locking_test_2d(et)
    c = run_cooks_membrane_test_2d(et)
    b = run_bending_shear_locking_test_2d(et)
    print(f"[HEAD-modules A/B] {et}: volumetric={v} cooks={c} bend={b}")
