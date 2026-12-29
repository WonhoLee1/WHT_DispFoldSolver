"""
element_catalog.py
==================
The single source of truth for which solver kernel runs an element type.

DynamicSolver2D/3D._build_kernel_groups call ElementCatalog.resolve(); the
kernel table (KERNELS) says what each kernel is -- small strain or not,
whether it is co-rotated under NLGEOM, whether it takes only one linear
elastic matrix, how many nodes it consumes. Nothing else in the solvers
decides element dispatch any more.

Before 2026-10-05 the dispatch lived in two hand-written if-chains (one per
solver, NLGEOM YES and NO each), plus a substitution table, a co-rotation
set, a connectivity-trimming list and this catalog -- which no solver read.
The copies had drifted: the catalog said C3D10M was not co-rotated while
the solver co-rotated it; 3D shells (S4R, S8R, S3...) were assembled with
solid-shell, hexahedral or tetrahedral kernels, 2D "shells" with plane
kernels; CPE4IH ran hybrid-without-EAS under NLGEOM and EAS-without-hybrid
without it, with no note.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------- kernels
@dataclass(frozen=True)
class KernelInfo:
    name: str
    nodes: int                      # nodes the kernel consumes (connectivity is trimmed to this)
    small_strain: bool              # formulation without large-rotation kinematics of its own
    cr_wrap: bool = False           # co-rotated (cr_generic_2d/3d) under NLGEOM
    elastic_only: bool = False      # assembles one constant linear elastic matrix per material
    nlgeom_unsupported: Optional[str] = None   # why it cannot run under NLGEOM (cannot be co-rotated)
    # *INITIAL CONDITIONS, TYPE=STRESS: "native" = the kernel adds the field to its own Gauss-point stress,
    # "added" = the assembly adds int B^T s0 dV (element3d/initial_stress3d), "" = not applied (refused).
    initial_stress: str = ""
    # Under NLGEOM the kernel gives a finite-strain (hyperelastic) law the Green strain of F.  The others give it
    # their co-rotated small strain: the shear force is several times too large or has the wrong sign.
    finite_strain: bool = False
    # element table of element3d/hyperelastic_tl_numba this kernel runs (None: a kernel of its own)
    hyperelastic_rule: Optional[str] = None
    # kernel that replaces this one for a hyperelastic material under NLGEOM (None: no finite-strain version)
    hyperelastic_kernel: Optional[int] = None
    small_strain_hyperelastic: bool = True     # False: the kernel refuses a hyperelastic law with NLGEOM=NO


KERNELS: Dict[int, Dict[int, KernelInfo]] = {
    3: {
        0: KernelInfo("C3D8I total-Lagrangian EAS", 8, small_strain=False, finite_strain=True),
        1: KernelInfo("C3D8 co-rotational B-bar", 8, small_strain=False, initial_stress="native", hyperelastic_kernel=21),
        2: KernelInfo("C3D8H co-rotational u-p hybrid", 8, small_strain=False, initial_stress="native", hyperelastic_kernel=21),
        3: KernelInfo("C3D8 F-bar total-Lagrangian", 8, small_strain=False, initial_stress="native", finite_strain=True),
        4: KernelInfo("C3D10M modified tetrahedron", 10, small_strain=True, cr_wrap=True, initial_stress="native", hyperelastic_kernel=25,
                      small_strain_hyperelastic=False),
        5: KernelInfo("C3D10 quadratic tetrahedron", 10, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=23,
                      small_strain_hyperelastic=False),
        6: KernelInfo("C3D4 linear tetrahedron", 4, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=22,
                      small_strain_hyperelastic=False),
        7: KernelInfo("C3D6 wedge", 6, small_strain=True, cr_wrap=True, initial_stress="native", hyperelastic_kernel=24),
        8: KernelInfo("C3D8R reduced integration", 8, small_strain=True, initial_stress="added"),
        9: KernelInfo("C3D4 average nodal pressure", 4, small_strain=True,
                      nlgeom_unsupported="the average-nodal-pressure kernel couples elements through shared "
                                         "nodes, so it cannot be co-rotated element by element; use C3D10M or hexahedra",
                      # the added term is element-local: the nodal pressure averaging does not see the initial pressure
                      initial_stress="added"),
        10: KernelInfo("C3D8 linear small strain", 8, small_strain=True, elastic_only=True),
        11: KernelInfo("C3D8I co-rotational EAS", 8, small_strain=False, elastic_only=True, initial_stress="native"),
        12: KernelInfo("solid shell small strain", 8, small_strain=True, elastic_only=True),
        13: KernelInfo("C3D8R co-rotational", 8, small_strain=False, initial_stress="native"),
        14: KernelInfo("solid shell co-rotational", 8, small_strain=False, elastic_only=True),
        15: KernelInfo("C3D20 quadratic hexahedron", 20, small_strain=True, cr_wrap=True, initial_stress="added",
                       small_strain_hyperelastic=False),
        16: KernelInfo("C3D8 B-bar small strain", 8, small_strain=True, initial_stress="native"),
        17: KernelInfo("C3D8H u-p hybrid small strain", 8, small_strain=True, initial_stress="native"),
        18: KernelInfo("C3D8I EAS small strain", 8, small_strain=True, elastic_only=True, initial_stress="added"),
        19: KernelInfo("C3D8IH (incompatible + hybrid)", 8, small_strain=True, initial_stress="native"),
        20: KernelInfo("C3D8IH co-rotational", 8, small_strain=False, initial_stress="native"),
        21: KernelInfo("C3D8 F-bar finite-strain hyperelastic", 8, small_strain=False, finite_strain=True,
                       hyperelastic_rule="HEX8_FBAR"),
        22: KernelInfo("C3D4 finite-strain hyperelastic", 4, small_strain=False, finite_strain=True,
                       hyperelastic_rule="TET4"),
        23: KernelInfo("C3D10 finite-strain hyperelastic", 10, small_strain=False, finite_strain=True,
                       hyperelastic_rule="TET10"),
        24: KernelInfo("C3D6 finite-strain hyperelastic", 6, small_strain=False, finite_strain=True,
                       hyperelastic_rule="WEDGE6"),
        25: KernelInfo("C3D10M finite-strain hyperelastic", 10, small_strain=False, finite_strain=True),
        26: KernelInfo("C3D20 finite-strain hyperelastic", 20, small_strain=False, finite_strain=True,
                       hyperelastic_rule="HEX20", small_strain_hyperelastic=False),
        27: KernelInfo("C3D20R finite-strain hyperelastic", 20, small_strain=False, finite_strain=True,
                       hyperelastic_rule="HEX20_REDUCED", small_strain_hyperelastic=False),
    },
    2: {
        0: KernelInfo("CPE4", 4, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=22),   # cr_wrap: the NLGEOM kernel for nonlinear materials
        1: KernelInfo("CPE4I", 4, small_strain=True, initial_stress="added"),
        2: KernelInfo("CPE4R", 4, small_strain=True, initial_stress="added"),
        3: KernelInfo("CPE4H", 4, small_strain=True, initial_stress="added"),
        5: KernelInfo("CPE4 co-rotational", 4, small_strain=False, elastic_only=True, initial_stress="native", hyperelastic_kernel=22),
        6: KernelInfo("CPE3", 3, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=23),
        7: KernelInfo("CPE6", 6, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=24),
        8: KernelInfo("CPE6M", 6, small_strain=True, initial_stress="added"),
        9: KernelInfo("CPE8", 8, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=25),
        10: KernelInfo("CPE8R", 8, small_strain=True, cr_wrap=True, initial_stress="added", hyperelastic_kernel=26),
        11: KernelInfo("CPE4I co-rotational", 4, small_strain=False, initial_stress="native", hyperelastic_kernel=27),
        12: KernelInfo("CPE4H co-rotational", 4, small_strain=False, initial_stress="native", finite_strain=True),
        13: KernelInfo("CPE4R co-rotational", 4, small_strain=False, initial_stress="native", finite_strain=True),
        14: KernelInfo("CPE6M co-rotational", 6, small_strain=False, initial_stress="native", hyperelastic_kernel=28),
        15: KernelInfo("CAX8", 8, small_strain=True,
                       nlgeom_unsupported="axisymmetric kernels are small strain and a rotation in the r-z plane "
                                          "is not a rigid motion of the ring, so they cannot be co-rotated"),
        16: KernelInfo("CAX8R", 8, small_strain=True,
                       nlgeom_unsupported="axisymmetric kernels are small strain and cannot be co-rotated"),
        17: KernelInfo("CAX4", 4, small_strain=True,
                       nlgeom_unsupported="axisymmetric kernels are small strain and cannot be co-rotated"),
        18: KernelInfo("T2D2 truss", 2, small_strain=True, cr_wrap=True, elastic_only=True),
        19: KernelInfo("COH2D4 cohesive", 4, small_strain=False),
        20: KernelInfo("CPE4IH (incompatible + hybrid)", 4, small_strain=True, initial_stress="added"),
        21: KernelInfo("CPE4IH co-rotational", 4, small_strain=False, initial_stress="native"),
        22: KernelInfo("CPE4 F-bar finite-strain hyperelastic", 4, small_strain=False, finite_strain=True,
                       hyperelastic_rule="QUAD4_FBAR"),
        23: KernelInfo("CPE3 finite-strain hyperelastic", 3, small_strain=False, finite_strain=True,
                       hyperelastic_rule="TRI3"),
        24: KernelInfo("CPE6 finite-strain hyperelastic", 6, small_strain=False, finite_strain=True,
                       hyperelastic_rule="TRI6"),
        25: KernelInfo("CPE8 finite-strain hyperelastic", 8, small_strain=False, finite_strain=True,
                       hyperelastic_rule="QUAD8"),
        26: KernelInfo("CPE8R finite-strain hyperelastic", 8, small_strain=False, finite_strain=True,
                       hyperelastic_rule="QUAD8_REDUCED"),
        27: KernelInfo("CPE4I incremental incompatible modes, finite-strain hyperelastic", 4, small_strain=False,
                       finite_strain=True, hyperelastic_rule="QUAD4_INCOMPATIBLE"),
        28: KernelInfo("CPE6M finite-strain hyperelastic", 6, small_strain=False, finite_strain=True,
                       hyperelastic_rule="TRI6_MODIFIED"),
        29: KernelInfo("CPE4R small strain", 4, small_strain=True, initial_stress="added"),
    },
}


def cr_wrapped_kernels(dim: int) -> frozenset:
    return frozenset(k for k, info in KERNELS[dim].items() if info.cr_wrap)


# P5-1a T3: kernels whose linear-elastic thermal strain is routed through the initial-stress channel
# (the C3D8 kernels 1 and 16 subtract eps_th inside the material call themselves).  A kernel not in
# these sets is refused by Model when a temperature field with *EXPANSION is present.
THERMAL_STRAIN_KERNELS_3D = (1, 2, 4, 5, 6, 7, 8, 11, 13, 15, 16, 17, 18, 19, 20)
THERMAL_STRAIN_KERNELS_2D = (0, 1, 3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 20, 21, 29)

# P5-1a T3 (2026-12-28): NLGEOM=YES thermal strain is refused for the generic 3D co-rotational
# kernels 4/5/6/7 (C3D4, C3D6, C3D10, C3D10M and aliases) until cr_generic_3d.py uses the polar
# rotation of the mean deformation gradient instead of the node-cloud Kabsch frame.  NLGEOM=NO stays
# supported and cr_generic_3d.py is not changed here.
THERMAL_STRAIN_NLGEOM_REFUSED_KERNELS_3D = (4, 5, 6, 7)
THERMAL_STRAIN_NLGEOM_REFUSED_REASON_3D = (
    "the 3D co-rotational frame is not the polar rotation (cr_generic_3d.py)")


def hyperelastic_rules(dim: int) -> Dict[int, str]:
    """Kernel id -> element table of element3d/hyperelastic_tl_numba."""
    return {k: info.hyperelastic_rule for k, info in KERNELS[dim].items() if info.hyperelastic_rule}


def elastic_only_kernels(dim: int) -> Dict[int, str]:
    return {k: info.name for k, info in KERNELS[dim].items() if info.elastic_only}


def material_refusal(element_type: str, dim: int, kernel: int, material_type: int, nlgeom: bool) -> Optional[str]:
    """Why the kernel an element resolved to cannot run the material, or None when it can."""
    from dispsolver.material3d.numba_materials import is_hyperelastic_material
    info = KERNELS[dim][kernel]
    if not nlgeom and not info.small_strain_hyperelastic and is_hyperelastic_material(material_type):
        return (f"element type {element_type}: hyperelastic materials with NLGEOM=NO are not implemented for this "
                f"element ({info.name})" + ("; use NLGEOM=YES" if info.hyperelastic_kernel is not None else ""))
    if nlgeom and not info.finite_strain and is_hyperelastic_material(material_type):
        usable = {2: "CPE4R or CPE4H", 3: "C3D8I"}[dim]
        return (f"element type {element_type}: hyperelastic materials with NLGEOM=YES are not implemented for this "
                f"element ({info.name} passes the law a small strain instead of the Green strain, which gives wrong "
                f"shear stresses); use {usable}")
    return None


# ----------------------------------------------------------------------------- elements
@dataclass(frozen=True)
class ElementDescriptor:
    """Abaqus element type (or an internal formulation name) and its dispatch."""
    type_name: str
    dimension: int                          # 2 or 3
    family: str                             # CONTINUUM, PLANE_STRESS, AXISYMMETRIC, TRUSS, SOLID_SHELL, SHELL, SKIP
    nodes: int
    integration: str                        # FULL, REDUCED, INCOMPATIBLE, MODIFIED
    is_hybrid: bool = False
    is_axisymmetric: bool = False
    kernel_nlgeom_yes: Optional[int] = None
    kernel_nlgeom_no: Optional[int] = None
    kernel_yes_incompressible: Optional[int] = None   # nu > 0.48
    kernel_no_incompressible: Optional[int] = None
    kernel_yes_inelastic: Optional[int] = None        # material other than linear elastic
    kernel_yes_hyperelastic: Optional[int] = None   # finite-strain kernel of this element (default: that of the chosen kernel)
    kernel_no_inelastic: Optional[int] = None
    substitution_note: Optional[str] = None           # formulation the type name promises but does not get
    note_yes: Optional[str] = None
    note_no: Optional[str] = None
    note_no_inelastic: Optional[str] = None
    unsupported: Optional[str] = None                 # not runnable at all in this solver
    unsupported_yes: Optional[str] = None
    unsupported_no: Optional[str] = None
    plane_stress: bool = False
    aliases: Tuple[str, ...] = field(default_factory=tuple)

    # compatibility with the earlier catalog API
    @property
    def cr_wrapped_yes(self) -> bool:
        k = self.kernel_nlgeom_yes
        return k is not None and KERNELS[self.dimension][k].cr_wrap

    @property
    def nlgeom_yes_supported(self) -> bool:
        return self.unsupported is None and self.unsupported_yes is None and self.kernel_nlgeom_yes is not None

    @property
    def nlgeom_no_supported(self) -> bool:
        return self.unsupported is None and self.unsupported_no is None and self.kernel_nlgeom_no is not None


_SKIP = ("DCOUP3D", "DCOUP2D", "MASS", "ROTARYI", "SPRING1", "SPRING2", "GAPUNI")
_NO_HYBRID = "the hybrid pressure field is not included"


def _hex(name, yes, no, integ="FULL", hybrid=False, note=None, aliases=(), **kw):
    return ElementDescriptor(name, 3, "CONTINUUM", kw.pop("nodes", 8), integ, is_hybrid=hybrid,
                             kernel_nlgeom_yes=yes, kernel_nlgeom_no=no, substitution_note=note,
                             aliases=tuple(aliases), **kw)


def _plane(name, yes, no, nodes, integ="FULL", hybrid=False, note=None, aliases=(), **kw):
    stress = name.startswith("CPS")
    return ElementDescriptor(name, 2, "PLANE_STRESS" if stress else "CONTINUUM", nodes, integ, is_hybrid=hybrid,
                             kernel_nlgeom_yes=yes, kernel_nlgeom_no=no, substitution_note=note,
                             plane_stress=stress, aliases=tuple(aliases), **kw)


def _cax(name, no, nodes, integ="FULL", hybrid=False, note=None):
    return ElementDescriptor(name, 2, "AXISYMMETRIC", nodes, integ, is_hybrid=hybrid, is_axisymmetric=True,
                             kernel_nlgeom_yes=None, kernel_nlgeom_no=no, substitution_note=note,
                             unsupported_yes=KERNELS[2][no].nlgeom_unsupported)


_C3D8I_NO_INEL = ("NLGEOM=NO with a non-elastic material runs the total-Lagrangian (finite-strain) EAS "
                  "kernel; no small-strain EAS kernel supports it")
_SHELL_3D = "shell elements are handled by the shell solver (dispsolver/solver_shell), not the 3D solid solver"

_ELEMENT_DESCRIPTORS: Tuple[ElementDescriptor, ...] = (
    # ------------------------------------------------------------------ 3D hexahedra
    _hex("C3D8", 1, 16),
    _hex("C3D8R", 13, 8, "REDUCED", aliases=("C3D8_REDUCED",)),
    _hex("C3D8RH", 13, 8, "REDUCED", True, "runs as C3D8R (reduced integration); " + _NO_HYBRID),
    _hex("C3D8I", 11, 18, "INCOMPATIBLE", kernel_yes_inelastic=0, kernel_no_inelastic=0,
         note_no_inelastic=_C3D8I_NO_INEL, aliases=("C3D8_EAS",)),
    _hex("C3D8IH", 20, 19, "INCOMPATIBLE", True),
    _hex("C3D8H", 2, 17, hybrid=True, aliases=("C3D8_HYBRID", "HYBRID")),
    # internal formulation names: the named kernel whatever NLGEOM says
    _hex("C3D8_CR", 1, 1, aliases=("C3D8_COROTATIONAL", "C3D8_FBAR_CR")),
    _hex("C3D8I_CR", 11, 11, "INCOMPATIBLE", kernel_yes_inelastic=0),   # NO + inelastic: refused (elastic-only kernel)
    _hex("C3D8IH_CR", 20, 20, "INCOMPATIBLE", True),
    _hex("C3D8H_CR", 2, 2, hybrid=True),
    _hex("C3D8R_CR", 13, 13, "REDUCED"),
    _hex("C3D8_FBAR", 3, 3),
    _hex("C3D20", 15, 15, nodes=20, kernel_yes_hyperelastic=26),
    _hex("C3D20R", 15, 15, "REDUCED", nodes=20, kernel_yes_hyperelastic=27),
    _hex("C3D20H", 15, 15, hybrid=True, nodes=20, note="runs as C3D20; " + _NO_HYBRID),
    _hex("C3D20RH", 15, 15, "REDUCED", True, nodes=20,
         note="runs as C3D20R (reduced integration); " + _NO_HYBRID),
    # ------------------------------------------------------------------ 3D tetrahedra, wedges
    _hex("C3D10", 5, 5, nodes=10, kernel_yes_hyperelastic=23),
    _hex("C3D10H", 5, 5, hybrid=True, nodes=10, kernel_yes_incompressible=4, kernel_no_incompressible=4,
         note="runs as C3D10M (nu > 0.48) or C3D10; " + _NO_HYBRID),
    _hex("C3D10M", 4, 4, "MODIFIED", nodes=10, aliases=("C3D10_MODIFIED",)),
    _hex("C3D10MH", 4, 4, "MODIFIED", True, nodes=10, note="runs as C3D10M; " + _NO_HYBRID),
    _hex("C3D4", 6, 6, nodes=4, kernel_yes_incompressible=9, kernel_no_incompressible=9,
         kernel_yes_hyperelastic=22),
    _hex("C3D4H", 9, 9, hybrid=True, nodes=4, aliases=("C3D4_ANP", "ANP"),
         note="runs as C3D4 with average nodal pressure (ANP), not the Abaqus hybrid formulation"),
    _hex("C3D6", 7, 7, nodes=6, aliases=("C3D6_WEDGE", "WEDGE6")),
    # ------------------------------------------------------------------ 3D solid shells (internal names)
    ElementDescriptor("SOLID_SHELL", 3, "SOLID_SHELL", 8, "INCOMPATIBLE", kernel_nlgeom_yes=14, kernel_nlgeom_no=12,
                      aliases=("C3D8_SS",)),
    ElementDescriptor("SOLID_SHELL_CR", 3, "SOLID_SHELL", 8, "INCOMPATIBLE", kernel_nlgeom_yes=14,
                      unsupported_no="SOLID_SHELL_CR names the co-rotational kernel; use SOLID_SHELL without NLGEOM"),
    ElementDescriptor("SOLID_SHELL_LINEAR", 3, "SOLID_SHELL", 8, "INCOMPATIBLE", kernel_nlgeom_yes=12,
                      unsupported_no="SOLID_SHELL_LINEAR is only dispatched under NLGEOM; use SOLID_SHELL"),
    # ------------------------------------------------------------------ shells: not in the solid solvers
    *[ElementDescriptor(n, 3, "SHELL", nn, "FULL", unsupported=_SHELL_3D)
      for n, nn in (("S4", 4), ("S4R", 4), ("S3", 3), ("S3R", 3), ("STRI3", 3), ("S8", 8), ("S8R", 8),
                    ("S9R5", 8), ("STRI65", 6), ("M3D4", 4), ("M3D4R", 4))],
    # ------------------------------------------------------------------ 2D plane strain / stress
    *[_plane(n, 5, 0, 4, kernel_yes_inelastic=0) for n in ("CPE4", "CPS4")],  # kernel 5 is linear elastic only
    *[_plane(n, 11, 1, 4, "INCOMPATIBLE") for n in ("CPE4I", "CPS4I")],
    _plane("Q4_EAS", 11, 1, 4, "INCOMPATIBLE", aliases=("INCOMPATIBLE",)),
    *[_plane(n, 21, 20, 4, "INCOMPATIBLE", True) for n in ("CPE4IH", "CPS4IH")],
    *[_plane(n, 12, 3, 4, hybrid=True) for n in ("CPE4H", "CPS4H")],
    _plane("Q4_HYBRID", 12, 3, 4, hybrid=True),
    *[_plane(n, 13, 29, 4, "REDUCED") for n in ("CPE4R", "CPS4R")],
    _plane("Q4_REDUCED", 13, 2, 4, "REDUCED"),
    *[_plane(n, 13, 2, 4, "REDUCED", True, "runs as CPE4R; " + _NO_HYBRID) for n in ("CPE4RH", "CPS4RH")],
    *[_plane(n, 14, 8, 6, "MODIFIED") for n in ("CPE6M", "CPS6M")],
    *[_plane(n, 14, 8, 6, "MODIFIED", True, "runs as CPE6M; " + _NO_HYBRID) for n in ("CPE6MH", "CPS6MH")],
    _plane("Q4_COROTATIONAL", 5, 5, 4),
    _plane("CPE6M_CR", 14, 14, 6, "MODIFIED"),
    *[_plane(n, 6, 6, 3) for n in ("CPE3", "CPS3")],
    _plane("T3", 6, 6, 3, aliases=("CST",)),
    *[_plane(n, 6, 6, 3, hybrid=True, note="runs as CPE3; " + _NO_HYBRID) for n in ("CPE3H", "CPS3H")],
    *[_plane(n, 7, 7, 6) for n in ("CPE6", "CPS6")],
    _plane("T6", 7, 7, 6),
    *[_plane(n, 7, 7, 6, hybrid=True, note="runs as CPE6; " + _NO_HYBRID) for n in ("CPE6H", "CPS6H")],
    *[_plane(n, 9, 9, 8) for n in ("CPE8", "CPS8")],
    _plane("Q8", 9, 9, 8),
    *[_plane(n, 9, 9, 8, hybrid=True, note="runs as CPE8; " + _NO_HYBRID) for n in ("CPE8H", "CPS8H")],
    *[_plane(n, 10, 10, 8, "REDUCED") for n in ("CPE8R", "CPS8R")],
    _plane("Q8R", 10, 10, 8, "REDUCED"),
    *[_plane(n, 10, 10, 8, "REDUCED", True, "runs as CPE8R; " + _NO_HYBRID) for n in ("CPE8RH", "CPS8RH")],
    ElementDescriptor("T2D2", 2, "TRUSS", 2, "FULL", kernel_nlgeom_yes=18, kernel_nlgeom_no=18, aliases=("TRUSS2D", "LINK")),
    ElementDescriptor("COH2D4", 2, "COHESIVE", 4, "FULL", kernel_nlgeom_yes=19, kernel_nlgeom_no=19, aliases=("COH2D",)),
    # ------------------------------------------------------------------ 2D axisymmetric (small strain only)
    _cax("CAX4", 17, 4),
    _cax("CAX4I", 17, 4, "INCOMPATIBLE", note="runs as CAX4; incompatible modes are not implemented"),
    _cax("CAX4H", 17, 4, hybrid=True, note="runs as CAX4; " + _NO_HYBRID),
    _cax("CAX4IH", 17, 4, "INCOMPATIBLE", True, "runs as CAX4; neither incompatible modes nor the hybrid field is included"),
    _cax("CAX4R", 17, 4, "REDUCED", note="runs as full-integration CAX4; reduced integration is not implemented"),
    _cax("CAX4RH", 17, 4, "REDUCED", True, "runs as full-integration CAX4; neither reduced integration nor the hybrid field is included"),
    _cax("CAX8", 15, 8),
    _cax("CAX8H", 15, 8, hybrid=True, note="runs as CAX8; " + _NO_HYBRID),
    _cax("CAX8R", 16, 8, "REDUCED"),
    _cax("CAX8RH", 16, 8, "REDUCED", True, "runs as CAX8R; " + _NO_HYBRID),
)


class ElementCatalog:
    """Element type -> kernel resolution for the 2D and 3D solvers."""

    _BY_DIM: Dict[int, Dict[str, ElementDescriptor]] = {2: {}, 3: {}}
    for _d in _ELEMENT_DESCRIPTORS:
        for _n in (_d.type_name,) + _d.aliases:
            _BY_DIM[_d.dimension][_n] = _d
    _REGISTRY: Dict[str, ElementDescriptor] = {}
    for _d in _ELEMENT_DESCRIPTORS:
        _REGISTRY.setdefault(_d.type_name, _d)
    del _d, _n

    @classmethod
    def lookup(cls, etype: str, dim: Optional[int] = None) -> Optional[ElementDescriptor]:
        clean = etype.strip().upper()
        dims = (dim,) if dim in (2, 3) else (3, 2)
        for d in dims:
            desc = cls._BY_DIM[d].get(clean)
            if desc is not None:
                return desc
        return None

    @classmethod
    def resolve(cls, etype: str, dim: int, nlgeom: bool, nu: float = 0.3,
                linear_elastic: bool = True, hyperelastic: bool = False) -> Tuple[Optional[int], List[str]]:
        """(kernel id, notes) for an element of type `etype` in the `dim`D
        solver. Kernel None = not a solved element (point mass, coupling...).
        Raises NotImplementedError when the combination cannot run."""
        et = etype.strip().upper()
        if et in _SKIP:
            return None, []
        desc = cls._BY_DIM[dim].get(et)
        if desc is None:
            raise NotImplementedError(f"element type {et} is not implemented in the {dim}D solver")
        if desc.unsupported:
            raise NotImplementedError(f"element type {et}: {desc.unsupported}")
        reason = desc.unsupported_yes if nlgeom else desc.unsupported_no
        if reason:
            raise NotImplementedError(f"element type {et}: NLGEOM={'YES' if nlgeom else 'NO'} is not implemented ({reason})")
        if nlgeom:
            k, k_inc, k_inel, note = desc.kernel_nlgeom_yes, desc.kernel_yes_incompressible, desc.kernel_yes_inelastic, desc.note_yes
        else:
            k, k_inc, k_inel, note = desc.kernel_nlgeom_no, desc.kernel_no_incompressible, desc.kernel_no_inelastic, desc.note_no
        notes = [n for n in (desc.substitution_note, note) if n]
        if k_inc is not None and nu > 0.48:
            k = k_inc
        elif nu > 0.48 and not desc.is_hybrid:
            # Abaqus *DIAGNOSTICS NONHYBRID INCOMPRESSIBLE (6.13): warning above 0.48, error above 0.495
            # for a non-hybrid element. This catalog has no hybrid alternative for the element, so say so.
            # Both levels warn here (an error would stop decks that run today); the text says which.
            import warnings
            level = "above the Abaqus error limit of 0.495" if nu > 0.495 else "above the Abaqus warning limit of 0.48"
            warnings.warn(
                f"element type {et}: Poisson's ratio {nu:g} is {level} for a non-hybrid element; "
                "expect volumetric locking"
                + ("; use C3D10M or C3D10H." if et == "C3D10" else " (no hybrid kernel is available for this element type)."),
                UserWarning, stacklevel=2)
        if k_inel is not None and not linear_elastic:
            k = k_inel
            if not nlgeom and desc.note_no_inelastic:
                notes.append(desc.note_no_inelastic)
        if k is None:
            raise NotImplementedError(f"element type {et}: no kernel for NLGEOM={'YES' if nlgeom else 'NO'}")
        info = KERNELS[dim][k]
        if nlgeom and hyperelastic and not et.startswith("CPS"):    # plane stress stays refused (material_refusal)
            k_hyper = desc.kernel_yes_hyperelastic if desc.kernel_yes_hyperelastic is not None else info.hyperelastic_kernel
            if k_hyper is not None:
                k, info = k_hyper, KERNELS[dim][k_hyper]
        if nlgeom and info.nlgeom_unsupported:
            raise NotImplementedError(f"element type {et}: NLGEOM=YES is not implemented ({info.nlgeom_unsupported})")
        return k, notes

    @classmethod
    def detect_dim(cls, etype: str) -> Optional[int]:
        """Spatial dimension (2 or 3) from an element type name."""
        clean = etype.strip().upper()
        if clean in cls._BY_DIM[3] and clean not in cls._BY_DIM[2]:
            return 3
        if clean in cls._BY_DIM[2] and clean not in cls._BY_DIM[3]:
            return 2
        if clean.startswith(("CPE", "CPS", "CAX", "CGAX", "CGPE", "R2D", "RAX", "T2D")):
            return 2
        if clean.startswith(("C3D", "S4", "S3", "S8", "M3D", "STRI", "DCOUP3D")):
            return 3
        return None

    @classmethod
    def get_substitutions(cls) -> Dict[str, str]:
        return {d.type_name: d.substitution_note for d in cls._REGISTRY.values() if d.substitution_note}

    @classmethod
    def all_descriptors(cls) -> Tuple[ElementDescriptor, ...]:
        return tuple(cls._REGISTRY.values())
