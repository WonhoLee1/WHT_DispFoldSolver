"""
_jit_cache.py
=============
Central on-disk JIT cache configuration for both Numba (@njit) and JAX
(@jax.jit) kernels, with an explicit escape hatch for deployment/CI
environments where a stale on-disk cache would be a correctness risk
(e.g. deploying to a machine with an older cache dir still present, or a
CI runner reusing a Docker layer cache across code changes).

Safety design
-------------
Numba's own cache invalidation (source hash + numba/llvmlite version) and
JAX's persistent compilation cache (jaxpr hash) both auto-invalidate on
most code changes. But neither is airtight for this codebase's pattern of
module-level numeric constants baked into a jitted function's closure
without being traced arguments (e.g. q4_reduced_jax.py's `_ALPHA_HG`,
q4_eas_jax.py's `_ALPHA_MAX`) -- changing one of those doesn't always
change the function's bytecode/jaxpr hash in a way the cache notices.

Controls, all read once at import time:

- `DISPFOLD_JIT_CACHE` (default "1"): set to "0" to disable Numba's
  on-disk caching entirely -- every process start recompiles from
  scratch. Use this in CI/deployment pipelines where reproducible,
  cache-free builds matter more than startup speed, or when debugging a
  suspected stale-cache issue.
- `DISPFOLD_JAX_CACHE` (default "0", i.e. OFF -- opt-in only): JAX's
  persistent compilation cache stores CPU-feature-targeted AOT-compiled
  code (XLA:CPU AOT). Observed in practice: loading a cache entry
  compiled for a different CPU feature set than the executing host logs
  "Target machine feature ... not supported on the host machine ...
  could lead to execution errors such as SIGILL" -- this is an XLA-level
  warning, not a code-version problem, and neither the version tag nor
  the platform tag below catches it (both machines can report the same
  `platform.machine()` and Python version while still having different
  CPU instruction-set extensions, e.g. AVX-512 variants). Numba's cache
  has no equivalent failure mode (it caches LLVM-compiled-for-host code,
  recompiled per-host at first use, not cross-host AOT snapshots), which
  is why it defaults on while this defaults off. Set to "1" only after
  confirming every machine that will load the cache has an identical CPU
  feature set to the one that built it (e.g. a homogeneous deployment
  fleet), or accept the SIGILL risk knowingly.
- `DISPFOLD_CACHE_VERSION` (default "v31"). Bump it whenever a function that cache=True wrappers inline is
  changed (AGENTS.md section 4.19). "v10" to "v17": material kernels in numba_materials.py and plasticity_hill.py
  (engineering-shear plastic strain, concrete DP, ductile damage) and the single `elastic_moduli` decode of the
  mixed elements; "v18": those together with the finite-strain hyperelastic kernels; "v20": friction anchors in the general-contact kernel; "v22": C3D10M after the Abaqus formulation and C3D20/tetrahedron materials; "v23": all bundles together; "v24": CPE4 with B-bar at every Poisson ratio; "v25": concrete damaged plasticity after the Abaqus yield surface; "v26": incompatible-mode elements with a local line search and their stress output; "v27": stress output of the quadratic, axisymmetric and F-bar elements; "v28": F-bar stiffness from the state at the start of the increment; "v29": F-bar internal force and stress with the (J/J0)^(1/3) factor; "v31": ductile damage holds the last *PLASTIC yield stress (v30 is the P5-1a temperature branch; a merge of both needs a new number); "v21": variational tangent
  of the 2D co-rotational quads; "v19": initial stress in the element
  frame, C3D8R shear order, and the small-strain CPE4R kernel; "v9" was bumped from "v8" for
  P2-1 Stage A CPE4H hyperelastic TL Q1P0, cr_wrapper_2d bypass, and numba_materials finite-kinematics guard;
  "v8" was bumped from "v7" on 2026-10-22 for the CPE4H hyperelastic
  tangent (dE/d eps chain, reference bulk modulus) in cpe4h_numba.py, called from cache=True wrappers;
  "v7" was bumped from "v6" on 2026-10-21 for the consistent
  (dR/du) tangent in c3d8_hybrid_numba.py, whose callers in cr_wrapper_3d.py are cache=True;
  "v6" was bumped from "v5" on 2026-09-10 for
  the mesh-invariant forward-difference step in
  q4_visco_hybrid_simo_numba.py's `compute_visco_hybrid_simo_single_numba`
  (fixed absolute h=1e-6 -> per-column sqrt(eps)*max(|u_j|, L_elem), plus the
  new module-level `_SQRT_EPS`); "v4"->"v5" on 2026-09-09 was the removal of
  the `_ALPHA_MAX` magnitude clamp and the new element-local convergence
  `status` return in q4_visco_eas_numba.py / q4_eas_numba.py;
  "v3"->"v4" on 2026-09-08 was the `_ALPHA_MAX` 0.05->0.5 raise, "v2"->"v3"
  same day the F6 EAS transpose fix, and "v1"->"v2" before that):
  a manual cache-busting tag. The cache directory path includes this
  string, so bumping it (e.g. to "v3") after changing a module-level
  constant inside a jitted function guarantees a fresh cache directory --
  no reliance on hash-based invalidation catching the change. Bump this
  whenever you change a numeric constant, default parameter, or algorithm
  inside any @njit(cache=True) or @jax.jit function without changing its
  traced argument list. **Confirmed necessary, not just theoretical**:
  the 2026-09-08 `_simo_pk2_numba` volumetric-law fix (see
  q4_visco_hybrid_simo_numba.py) reproduced its own already-fixed
  ZeroDivisionError under the default "v1" cache even though the
  function's parameter list changed (a new `distortion_j_crit` default
  arg was added) -- Numba's own source-hash invalidation did not catch
  it. Only `DISPFOLD_JIT_CACHE=0` (full cache bypass) or this version
  bump actually picked up the fix.

Usage
-----
    from .._jit_cache import njit_cached, configure_jax_cache
    configure_jax_cache()  # call once, before any jax.jit is defined

    @njit_cached(fastmath=True)
    def my_kernel(...): ...
"""

from __future__ import annotations

import os
import platform
import functools

_CACHE_ENABLED = os.environ.get("DISPFOLD_JIT_CACHE", "1") not in ("0", "false", "False")
_JAX_CACHE_ENABLED = os.environ.get("DISPFOLD_JAX_CACHE", "0") not in ("0", "false", "False")
_CACHE_VERSION = os.environ.get("DISPFOLD_CACHE_VERSION", "v31")

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CACHE_ROOT = os.path.join(_REPO_ROOT, ".cache")

_PLATFORM_TAG = f"{platform.system()}-{platform.machine()}-py{platform.python_version()}"


def numba_cache_enabled() -> bool:
    """Whether Numba @njit(cache=True) should actually cache to disk."""
    return _CACHE_ENABLED


def njit_cached(*args, **kwargs):
    """Drop-in replacement for @numba.njit that adds cache=True with automatic fail-safe fallback to cache=False.
    Guarantees seamless deployment across different PCs, Python/NumPy/Numba versions, and operating systems.
    """
    import numba
    _ensure_numba_cache_dir()

    cache_req = kwargs.pop("cache", _CACHE_ENABLED) and _CACHE_ENABLED

    if len(args) == 1 and callable(args[0]) and not kwargs:
        fn = args[0]
        try:
            return numba.njit(cache=cache_req)(fn)
        except Exception:
            return numba.njit(cache=False)(fn)

    def _decorator(fn):
        try:
            return numba.njit(*args, cache=cache_req, **kwargs)(fn)
        except Exception:
            return numba.njit(*args, cache=False, **kwargs)(fn)
    return _decorator


_numba_cache_dir_set = False


def _ensure_numba_cache_dir():
    """Point Numba's on-disk cache at our version+platform-tagged directory.

    NUMBA_CACHE_DIR as an environment variable is NOT reliable here:
    numba.config resolves all NUMBA_* env vars once, at `import numba`
    time, and every element module does `import numba` before importing
    this module -- by the time this function runs, numba.config has
    already finished reading (and possibly caching the absence of) the
    env var. Setting os.environ afterward is silently too late. Instead,
    write directly to the already-imported numba.config.CACHE_DIR
    attribute, which every subsequent @njit(cache=True) compile reads
    live (Numba's cache locator consults numba.config.CACHE_DIR at
    compile time, not at import time).
    """
    global _numba_cache_dir_set
    if _numba_cache_dir_set or not _CACHE_ENABLED:
        return
    cache_dir = numba_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    try:
        import numba
        numba.config.CACHE_DIR = cache_dir
    except ImportError:
        pass
    _numba_cache_dir_set = True
    _hint_if_cold()


# --------------------------------------------------------------------------------------------------
# Warm-cache bookkeeping (see dispsolver/warmup.py). A cold cache is not an error, but the first solve
# then compiles every kernel in-line -- minutes of silence that look like a hang -- so say so once.
_MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jit_manifest.json")
_STAMP_NAME = ".warm_stamp.json"


def numba_cache_dir() -> str:
    return os.path.join(_CACHE_ROOT, "numba", _CACHE_VERSION, _PLATFORM_TAG)


def numba_version() -> str:
    try:
        import numba
        return numba.__version__
    except ImportError:
        return "none"


def manifest_sha() -> str:
    import hashlib
    try:
        with open(_MANIFEST_PATH, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError:
        return "none"


def fingerprint() -> dict:
    """What a Numba cache is only valid for: machine (CPU), interpreter and the compiler stack."""
    cpu = platform.processor()
    try:
        import llvmlite.binding as llvm
        cpu = f"{llvm.get_host_cpu_name()}|{platform.processor()}"
    except Exception:
        pass
    try:
        import numpy
        npv = numpy.__version__
    except ImportError:
        npv = "none"
    return {"platform": _PLATFORM_TAG, "cpu": cpu, "numba": numba_version(), "numpy": npv,
            "cache_version": _CACHE_VERSION, "repo": _REPO_ROOT}


def _stamp_path() -> str:
    return os.path.join(numba_cache_dir(), _STAMP_NAME)


def write_warm_stamp(sha: str) -> None:
    import json
    import time
    os.makedirs(numba_cache_dir(), exist_ok=True)
    with open(_stamp_path(), "w", encoding="utf-8") as fh:
        json.dump({"fingerprint": fingerprint(), "manifest": sha, "time": time.time()}, fh)


def warm_state_reason(sha: str):
    """None when this machine's cache was warmed for this machine and this manifest, else why not."""
    import json
    try:
        with open(_stamp_path(), encoding="utf-8") as fh:
            st = json.load(fh)
    except (OSError, ValueError):
        return "never warmed on this machine (no stamp)"
    old, now = st.get("fingerprint", {}), fingerprint()
    changed = sorted(k for k in now if old.get(k) != now[k])
    if changed:
        return "machine or software changed since the last warmup: " + ", ".join(changed)
    if st.get("manifest") != sha:
        return "kernel manifest changed since the last warmup (new or changed kernels)"
    return None


def clean_cache_dir() -> None:
    import shutil
    d = numba_cache_dir()
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    print(f"[jit-cache] cleaned {d}")


def _is_warmup_run() -> bool:
    import sys
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(spec, "name", "") == "dispsolver.warmup"


_hinted = False


def _hint_if_cold():
    global _hinted
    if _hinted or not _CACHE_ENABLED or os.environ.get("DISPFOLD_WARMUP_HINT", "1") in ("0", "false", "False"):
        return
    _hinted = True
    if _is_warmup_run():
        return
    reason = warm_state_reason(manifest_sha())
    if reason is None:
        return
    import sys
    lines = [
        f"[jit-cache] {reason}.",
        "[jit-cache] The first solve will compile its kernels in-line (minutes, no output). Run once:",
        "[jit-cache]     python -m dispsolver.warmup --if-needed --jobs 4",
        "[jit-cache] If a cached kernel raises odd errors after a move or an upgrade: "
        "python -m dispsolver.warmup --clean.  (silence: DISPFOLD_WARMUP_HINT=0)",
    ]
    for line in lines:
        print(line, file=sys.stderr)


_jax_cache_configured = False


def configure_jax_cache():
    """Enable JAX's persistent compilation cache, version+platform-tagged
    the same way as the Numba cache. Call once, as early as possible
    (before the first @jax.jit function is traced) -- typically at the
    top of dispsolver/solver/dynamic.py or dispsolver/__init__.py.

    No-op if DISPFOLD_JIT_CACHE=0.
    """
    global _jax_cache_configured
    if _jax_cache_configured or not _JAX_CACHE_ENABLED:
        return
    import jax

    cache_dir = os.path.join(_CACHE_ROOT, "jax", _CACHE_VERSION, _PLATFORM_TAG)
    os.makedirs(cache_dir, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", cache_dir)
    # Cache every compiled executable regardless of estimated compile
    # cost/size -- this codebase's kernels are all small-to-medium element
    # routines where even a "cheap" compile is still tens of ms x hundreds
    # of unique (pid, element-type) combinations.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    _jax_cache_configured = True


_ensure_numba_cache_dir()
