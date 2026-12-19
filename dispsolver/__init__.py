"""
dispsolver
==========
JAX-based 2D Plane Strain Implicit Dynamic FEM Solver.

Specialized for display panel folding simulation with:
- Large deformation (Total Lagrangian kinematics)
- Hyperelastic (Neo-Hookean / YEOH / Arruda-Boyce) + Viscoelastic (Prony + WLF)
- Elasto-plastic (J2 table-based)
- Q4 (SRI B-bar) and T3 (F-bar) elements
- RBE2 hinge / Tie constraints (Lagrange Multiplier)
- Newmark-β implicit dynamic integration
"""

__version__ = "0.1.0"

# JAX must use float64 throughout — the FEM solver operates at float64
# precision (element stiffness ~1e7, convergence tolerances ~1e-7).
# Set the env var *before* import jax so the initial config picks it up.
import os
os.environ.setdefault("JAX_ENABLE_X64", "True")

try:
    import jax
    if not jax.config.read("jax_enable_x64"):
        jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

# Import first, for its effect: it points Numba at the folder named after DISPFOLD_CACHE_VERSION. Numba fixes the
# folder of a kernel when it is decorated, so a plain @njit(cache=True) decorated earlier would cache in
# __pycache__ and keep running an old inlined callee after the version is bumped (C3D8 did).
from . import _jit_cache  # noqa: F401,E402
