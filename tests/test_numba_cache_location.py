"""Every cached Numba kernel lives in the folder named after DISPFOLD_CACHE_VERSION.

A kernel cached in `__pycache__` survives a version bump, and Numba does not notice a changed callee that was
inlined into it (AGENTS.md section 4.19): C3D8 ran the material routine of an earlier version that way.
"""
import os
import subprocess
import sys

import pytest

CODE = """
import importlib, pkgutil, sys
import dispsolver
from numba.core.registry import CPUDispatcher
import os
base = importlib.import_module("dispsolver." + sys.argv[1])
for m in pkgutil.iter_modules(base.__path__):
    importlib.import_module(base.__name__ + "." + m.name)
from dispsolver._jit_cache import numba_cache_dir    # last: importing it sets the folder
root, n, bad = os.path.normcase(numba_cache_dir()), 0, []
for name, mod in list(sys.modules.items()):
    if name.startswith("dispsolver"):
        for attr, fn in vars(mod).items():
            path = getattr(getattr(fn, "_cache", None), "cache_path", None) if isinstance(fn, CPUDispatcher) else None
            if path:
                n += 1
                if not os.path.normcase(path).startswith(root):
                    bad.append(f"{name}.{attr}: {path}")
print("kernels", n)
print("\\n".join(sorted(set(bad))))
assert n and not bad
"""


@pytest.mark.parametrize("package", ["element2d", "element3d", "material3d", "constraint3d", "solver2d", "solver3d"])
def test_cached_kernels_are_in_the_versioned_folder(package):
    """The folder depended on which module was imported first, so each package starts its own process."""
    env = dict(os.environ, DISPFOLD_CACHE_VERSION="location_test", DISPFOLD_WARMUP_HINT="0")
    r = subprocess.run([sys.executable, "-c", CODE, package], capture_output=True, text=True, env=env,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
