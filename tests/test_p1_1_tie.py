"""P1-1 / T5: *TIE solved by exact elimination u_s = D^-1 M u_m (3D and 2D).

Seams (public boundary only -- Model / .inp reader -> solver -> displacement, reactions):
- ``MultiStepExecutor`` (``solver.solve``: the hooks Newton loop in 3D) and ``solver.solve_step`` (the
  plain Newton loop) on a ``Model`` built through the Python API or read from a deck;
- ``solver.assemble_system`` for the tangent check.
Expected values are closed forms (homogeneous stress states, springs in series, a column under its own
weight, rigid motions from scipy), or a finite difference of the condensed residual.

Two blocks, ``LO`` (z or y from 0 to 1) and ``UP`` on top of it, meshed so that no interface node matches.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dispsolver.model.model import Model
from dispsolver.solver.step_executor import MultiStepExecutor

E, NU = 1000.0, 0.3


# ---------------------------------------------------------------------------------------------------
# model builders
# ---------------------------------------------------------------------------------------------------

def _grid(part, n, lo, hi, etype, shape=lambda p: p):
    """Structured block; returns ``node(i, j[, k])``. ``shape`` maps (P, dim) points to their final place."""
    dim = len(n)
    axes = [np.linspace(a, b, m + 1) for a, b, m in zip(lo, hi, n)]
    pts = shape(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dim))
    for i, p in enumerate(pts):
        part.add_node(i + 1, [float(c) for c in p])
    size = [m + 1 for m in n]

    def node(*ijk):
        return int(np.ravel_multi_index(ijk, size)) + 1

    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for e, c in enumerate(np.ndindex(*n), start=1):
        if dim == 2:
            conn = [node(c[0] + a, c[1] + b) for a, b in corners]
        else:
            conn = [node(c[0] + a, c[1] + b, c[2] + k) for k in (0, 1) for a, b in corners]
        part.add_element(e, etype, conn)
    return node


def _block(m, name, n, lo, hi, mat, etype, shape=lambda p: p):
    """Part + instance ``name`` with node sets X0, Y0, BOT, TOP (no interface filtering) and surfaces SBOT, STOP.

    The last axis is the stacking direction."""
    dim = len(n)
    p = m.Part(name, dim=dim)
    _grid(p, n, lo, hi, etype, shape)
    size = [k + 1 for k in n]
    idx = np.array(list(np.ndindex(*size)))
    ids = np.arange(1, len(idx) + 1)
    elems = np.array(list(np.ndindex(*n)))
    eids = np.arange(1, len(elems) + 1)
    p.SectionAssignment(region=p.Set(name="ALLEL", elements=eids.tolist()), sectionName=f"Sec{mat}")
    p.Set(name="X0", nodes=ids[idx[:, 0] == 0].tolist())
    if dim == 3:
        p.Set(name="Y0", nodes=ids[idx[:, 1] == 0].tolist())
    p.Set(name="BOT", nodes=ids[idx[:, -1] == 0].tolist())
    p.Set(name="TOP", nodes=ids[idx[:, -1] == n[-1]].tolist())
    p.Set(name="ALLN", nodes=ids.tolist())
    bot_face, top_face = (1, 2) if dim == 3 else (1, 3)
    p.create_surface("SBOT", [(int(e), bot_face) for e in eids[elems[:, -1] == 0]])
    p.create_surface("STOP", [(int(e), top_face) for e in eids[elems[:, -1] == n[-1] - 1]])
    m.root_assembly.Instance(name=name, part=p)
    return p


def _skew_interior(p):
    """Move the nodes strictly inside the (x, y) or (x) unit range: facets become general quadrilaterals."""
    q = p.copy()
    if p.shape[1] == 3:
        bump = p[:, 0] * (1 - p[:, 0]) * p[:, 1] * (1 - p[:, 1])
        q[:, 0] += 0.8 * bump
        q[:, 1] -= 0.6 * bump
    else:
        q[:, 0] += 0.3 * p[:, 0] * (1 - p[:, 0])
    return q


def _model(dim, *, e_lo=E, e_up=E, nu=NU, nlgeom=False, n_inc=1, rho=None):
    m = Model(name=f"Tie{dim}D", dim=dim)
    for name, mod in (("Lo", e_lo), ("Up", e_up)):
        mat = m.Material(name=name, mat_type="ELASTIC")
        mat.E, mat.nu = mod, nu
        if rho is not None:
            mat.density = rho[name]
        m.SolidSection(name=f"Sec{name}", material=name, thickness=1.0)
    st = m.StaticStep(name="S", time_period=1.0, nlgeom=nlgeom, dt_init=1.0 / n_inc, dt_max=1.0 / n_inc)
    st.parent_model = m
    return m, st


_N = {2: ((2, 1), (3, 2)), 3: ((2, 2, 1), (3, 3, 2))}
_ETYPE = {2: "CPE4", 3: "C3D8"}


def _stack(dim, *, n_lo=None, n_up=None, h_up=1.0, gap=0.0, shape=_skew_interior, x_up=1.0, etype=None,
           tie=True, **kw):
    """LO [0,1]^dim under UP [0,x_up] x [0,1] x [1+gap, 1+gap+h_up]; the finer UP is the secondary surface."""
    tie_kw = kw.pop("tie_kw", {})
    m, st = _model(dim, **kw)
    n_lo, n_up = n_lo or _N[dim][0], n_up or _N[dim][1]
    et = etype or _ETYPE[dim]
    _block(m, "LO", n_lo, (0.0,) * dim, (1.0,) * dim, "Lo", et, shape)
    _block(m, "UP", n_up, (0.0,) * (dim - 1) + (1.0 + gap,), (x_up,) + (1.0,) * (dim - 2) + (1.0 + gap + h_up,),
           "Up", et, shape)
    if tie:
        m.Tie(name="T", master="LO.STOP", slave="UP.SBOT", **tie_kw)
    return m, st


def _free_part_set(m, inst, name, *minus):
    """Node set ``name`` of the part without the nodes of the sets ``minus`` (registered as name_F)."""
    p = m.parts[inst]
    keep = set(p.sets[name].get_nodes().tolist())
    for s in minus:
        keep -= set(p.sets[s].get_nodes().tolist())
    p.Set(name=f"{name}_F", nodes=sorted(keep))
    return f"{inst}.{name}_F"


def _run(m, st, step_name=None):
    exe = MultiStepExecutor(m, verbose=False)
    if step_name is not None:
        exe.initialize_solver(solver_factory=lambda: m.create_solver(step_name=step_name, dim=m.dim))
    assert exe.execute_step(st) is True
    return exe.solver, exe.sys


def _U(solver, sys):
    return solver.u[sys.dof_map.transl_dofs]


def _rf(solver, sys):
    return solver.f_int[sys.dof_map.transl_dofs]


def _symmetric_base(m, dim, *, slave_edges=False):
    """Roller on the base and on the x=0 (y=0) faces. ``slave_edges``: also on the tied nodes of those faces."""
    m.DisplacementBC(name="Base", createStepName="S", region="LO.BOT", **{f"u{dim}": 0.0})
    for k, name in ((1, "X0"), (2, "Y0"))[: dim - 1]:
        m.DisplacementBC(name=f"L{name}", createStepName="S", region=f"LO.{name}", **{f"u{k}": 0.0})
        region = f"UP.{name}" if slave_edges else _free_part_set(m, "UP", name, "BOT")
        m.DisplacementBC(name=f"U{name}", createStepName="S", region=region, **{f"u{k}": 0.0})


# ---------------------------------------------------------------------------------------------------
# 1. patch test: one homogeneous stress state through a non-matching, skewed, planar interface
# ---------------------------------------------------------------------------------------------------

def _uniaxial(X, dim, strain):
    """Uniaxial stress along the last axis (plane strain in 2D), rollers at the origin planes."""
    lateral = -NU if dim == 3 else -NU / (1.0 - NU)
    return X * np.array([lateral * strain] * (dim - 1) + [strain])


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("slave_edges", [False, True])
def test_constant_stress_patch_is_exact_across_a_non_matching_interface(dim, slave_edges):
    """``slave_edges``: the symmetry condition is also written on the tied edge nodes. Their main nodes carry
    the identical condition, so it is redundant (Abaqus drops it) and must not change the answer."""
    m, st = _stack(dim, shape=(lambda p: p) if slave_edges else _skew_interior)
    _symmetric_base(m, dim, slave_edges=slave_edges)
    p = 7.0
    m.Pressure(name="Pull", createStepName="S", region="UP.STOP", magnitude=-p)      # traction along +z / +y
    solver, sys = _run(m, st)
    strain = p / E if dim == 3 else p * (1.0 - NU ** 2) / E
    expected = _uniaxial(sys.coords, dim, strain)
    assert np.abs(_U(solver, sys) - expected).max() < 1e-8 * np.abs(expected).max()
    base = sys.global_nsets["LO.BOT"]
    assert _rf(solver, sys)[base, dim - 1].sum() == pytest.approx(-p, rel=1e-8)      # unit area


@pytest.mark.parametrize("dim", [2, 3])
def test_shear_and_tension_cross_the_tie_with_the_reaction_of_the_homogeneous_state(dim):
    """Displacements u = A X on the outer faces only: the tied nodes and the interior must follow, and the
    top face must carry sigma . n, in tension, in compression and in shear (the tie is bilateral).

    Rectangular facets: the side tractions of this state act on the tied edge nodes too and must end on
    prescribed main nodes. On distorted facets an edge node also follows interior main nodes (weights of
    about 0.5 %), and the state would not be in equilibrium. Distorted facets are in the patch test above."""
    G, lam = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
    for normal, shear in ((2e-3, 0.0), (-2e-3, 0.0), (0.0, 3e-3), (1e-3, -2e-3)):
        A = np.zeros((dim, dim))
        A[dim - 1, dim - 1], A[0, dim - 1] = normal, shear
        m, st = _stack(dim, shape=lambda p: p)
        solver, sys = m.create_solver(step_name="S", dim=dim)
        X = sys.coords
        slaves = set(sys.global_nsets["UP.BOT"].tolist())
        top = float(X[:, -1].max())
        outer = [i for i, x in enumerate(X) if i not in slaves
                 and (x[-1] in (0.0, top) or x[0] in (0.0, 1.0) or (dim == 3 and x[1] in (0.0, 1.0)))]
        for i in outer:
            for d in range(dim):
                solver.set_dirichlet_bc(int(sys.dof_map.transl_dofs[i, d]), float((A @ X[i])[d]))
        assert len(outer) < len(X) - len(slaves)                                     # something interior is free
        converged, _ = solver.solve_step(dt=1.0)
        assert converged
        U = _U(solver, sys)
        assert np.abs(U - X @ A.T).max() < 1e-8 * np.abs(A).max()
        traction = np.zeros(dim)
        traction[dim - 1], traction[0] = (lam + 2 * G) * normal, G * shear
        # the reactions of UP: its top face, and its side faces, which cancel in pairs (x = 0 against x = 1)
        f_up = _rf(solver, sys)[sys.global_nsets["UP.ALLN"]].sum(axis=0)
        np.testing.assert_allclose(f_up, traction, atol=1e-8 * E * np.abs(A).max())


# ---------------------------------------------------------------------------------------------------
# 2. closed forms: springs in series, a column under its own weight
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("dim", [2, 3])
def test_two_tied_blocks_are_springs_in_series(dim, sign):
    e1, e2, h2, F = 1000.0, 250.0, 0.7, 3.0 * sign
    m, st = _stack(dim, e_lo=e1, e_up=e2, nu=0.0, h_up=h2)
    _symmetric_base(m, dim)
    m.Pressure(name="Pull", createStepName="S", region="UP.STOP", magnitude=-F)
    solver, sys = _run(m, st)
    U = _U(solver, sys)[:, dim - 1]
    np.testing.assert_allclose(U[sys.global_nsets["LO.TOP"]], F / e1, rtol=1e-8)
    np.testing.assert_allclose(U[sys.global_nsets["UP.BOT"]], F / e1, rtol=1e-8)
    np.testing.assert_allclose(U[sys.global_nsets["UP.TOP"]], F * (1.0 / e1 + h2 / e2), rtol=1e-8)


def test_gravity_loads_of_the_tied_nodes_reach_the_main_surface():
    """Gravity puts consistent nodal loads on the eliminated nodes: none may be dropped. Column under its
    own weight (nu = 0): u(z) is the closed form at the nodes, the base carries the whole weight."""
    e1, e2, g, rho = 1000.0, 250.0, 10.0, {"Lo": 0.02, "Up": 0.03}
    m, st = _stack(3, e_lo=e1, e_up=e2, nu=0.0, rho=rho)
    _symmetric_base(m, 3)
    m.Gravity(name="G", createStepName="S", comp3=-g)
    solver, sys = _run(m, st)
    U, w1, w2 = _U(solver, sys)[:, 2], g * rho["Lo"], g * rho["Up"]
    u_int = -(w1 / 2 + w2) / e1
    np.testing.assert_allclose(U[sys.global_nsets["UP.BOT"]], u_int, rtol=1e-8)
    np.testing.assert_allclose(U[sys.global_nsets["UP.TOP"]], u_int - w2 / 2 / e2, rtol=1e-8)
    own = w1 / 2                          # f_int at the base: the reaction less the base nodes' share of LO's weight
    assert _rf(solver, sys)[sys.global_nsets["LO.BOT"], 2].sum() == pytest.approx(w1 + w2 - own, rel=1e-8)


def test_nodal_forces_on_the_tied_nodes_reach_the_main_surface_2d():
    """*CLOAD on the secondary nodes, consistent with a uniform traction t: LO stretches by t / E, UP rides along."""
    t = 6.0
    m, st = _stack(2, nu=0.0, shape=lambda p: p)
    _symmetric_base(m, 2)
    p = m.parts["UP"]
    for n in p.sets["BOT"].get_nodes().tolist():
        share = 1.0 / 6.0 if p.nodes[n][0] in (0.0, 1.0) else 1.0 / 3.0
        m.ConcentratedForce(name=f"F{n}", createStepName="S", region=f"UP.{n}", cf2=t * share)
    solver, sys = _run(m, st)
    np.testing.assert_allclose(_U(solver, sys)[sys.global_nsets["UP.ALLN"], 1], t / E, rtol=1e-8)


def test_axisymmetric_tie_transmits_a_uniform_axial_traction():
    """Ring 1 < r < 2 of CAX4: the interface integrals carry the circumference, or sigma_z is not uniform.
    Graded radii: on evenly spaced ones the weights without the circumference are exact by symmetry."""
    def graded(p):
        return np.stack([p[:, 0] + 0.4 * (p[:, 0] - 1.0) * (2.0 - p[:, 0]), p[:, 1]], axis=1)

    m, st = _model(2, nu=0.0)
    _block(m, "LO", (2, 1), (1.0, 0.0), (2.0, 1.0), "Lo", "CAX4", graded)
    _block(m, "UP", (3, 1), (1.0, 1.0), (2.0, 2.0), "Up", "CAX4", graded)
    m.Tie(name="T", master="LO.STOP", slave="UP.SBOT")
    m.DisplacementBC(name="Base", createStepName="S", region="LO.BOT", u2=0.0)
    m.Pressure(name="Pull", createStepName="S", region="UP.STOP", magnitude=-5.0)
    solver, sys = _run(m, st, step_name="S")                       # CAX4 exists without NLGEOM only
    expected = np.stack([np.zeros(len(sys.coords)), 5.0 / E * sys.coords[:, 1]], axis=1)
    assert np.abs(_U(solver, sys) - expected).max() < 1e-8 * np.abs(expected).max()


# ---------------------------------------------------------------------------------------------------
# 3. finite rigid rotation: the free, tied block follows stress free
# ---------------------------------------------------------------------------------------------------

def _rotate_base(solver, sys, dim, n_inc=9, angle=np.pi / 2):
    """Rotate LO's base by ``angle`` (about a skew axis in 3D) with the plain Newton loop, free elsewhere."""
    X = sys.coords
    axis = np.array([1.0, 2.0, 2.0]) / 3.0 if dim == 3 else np.array([0.0, 0.0, 1.0])
    for k in range(1, n_inc + 1):
        R = Rotation.from_rotvec(angle * k / n_inc * axis).as_matrix()[:dim, :dim]
        for i in sys.global_nsets["LO.BOT"]:
            for d, v in enumerate((R - np.eye(dim)) @ X[i]):
                solver.set_dirichlet_bc(int(sys.dof_map.transl_dofs[i, d]), float(v))
        converged, _ = solver.solve_step(dt=1.0 / n_inc)
        assert converged
    return X @ R.T


def _arc(r0):
    """(theta [60 deg range], [y], r) box -> cylinder sector; the last axis is radial."""
    def shape(p):
        th, r = p[:, 0] * np.pi / 3.0, r0 + p[:, -1]
        cols = [r * np.sin(th), r * np.cos(th)]
        return np.stack([cols[0]] + ([p[:, 1]] if p.shape[1] == 3 else []) + [cols[1]], axis=1)
    return shape


@pytest.mark.parametrize("enforcement", ["SURFACE_TO_SURFACE", "NODE_TO_SURFACE"])
@pytest.mark.parametrize("surface", ["planar", "gapped", "overhang", "curved"])
@pytest.mark.parametrize("dim", [2, 3])
def test_finite_rigid_rotation_of_a_tied_pair_is_stress_free(dim, surface, enforcement):
    """``curved``: the two facetings of one cylinder do not touch; ADJUST (default) puts the secondary nodes
    where the tie interpolates them, which is what makes the fixed weights rotation invariant."""
    kw = dict(nlgeom=True, tie_kw=dict(constraint_enforcement=enforcement))
    if surface == "curved":
        m, st = _stack(dim, shape=_arc(1.0), n_lo=(2,) * (dim - 1) + (1,), n_up=(5,) + (3,) * (dim - 2) + (1,), **kw)
    elif surface == "gapped":
        m, st = _stack(dim, gap=0.02, **kw)
    elif surface == "overhang":                                    # the last secondary facet column is free, the one
        m, st = _stack(dim, x_up=1.5, n_up=(4,) + (3,) * (dim - 2) + (1,), shape=lambda p: p, **kw)  # before partly covered
    else:
        m, st = _stack(dim, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solver, sys = m.create_solver(step_name="S", dim=dim)
    x_rigid = _rotate_base(solver, sys, dim)
    x = sys.coords + _U(solver, sys)
    assert np.abs(x - x_rigid).max() < 1e-8                        # every node, the adjusted ones included
    assert np.abs(solver.f_int).max() < 1e-7 * E                   # no reaction anywhere


def test_adjust_moves_the_secondary_nodes_onto_the_main_surface_without_strain():
    """Gap 0.03 (inside the default tolerance, 10 % of the main facet diagonal): the secondary nodes move to
    z = 1, so UP's height becomes 1.03 in the closed-form stiffness; nothing is stressed by the move."""
    F = 3.0
    m, st = _stack(3, nu=0.0, gap=0.03)
    _symmetric_base(m, 3)
    m.Pressure(name="Pull", createStepName="S", region="UP.STOP", magnitude=-F)
    solver, sys = _run(m, st)
    np.testing.assert_allclose(sys.coords[sys.global_nsets["UP.BOT"], 2], 1.0, atol=1e-14)
    U = _U(solver, sys)[:, 2]
    np.testing.assert_allclose(U[sys.global_nsets["UP.TOP"]], F * 2.03 / E, rtol=1e-8)
    assert m.parts["UP"].nodes[1][2] == pytest.approx(1.03)        # the model itself is not edited


# ---------------------------------------------------------------------------------------------------
# 4. the two Newton loops, the tangent
# ---------------------------------------------------------------------------------------------------

_DRIVE = {2: (0.15, 0.2), 3: (0.1, -0.08, 0.2)}
# elements whose own tangent is exact: CPE4 and C3D8 are 5-10 % off at these strains with a linear elastic
# material, with or without a tie. With a hyperelastic law CPE4 runs its finite-strain F-bar kernel.
_EXACT_TANGENT = {2: "CPE4", 3: "C3D8_FBAR"}


def _exact_material(m):
    """Give a 2D model of _EXACT_TANGENT the neo-Hookean law of its (E, nu)."""
    if m.dim == 2:
        for mat in m.materials.values():
            mu, K = mat.E / (2 * (1 + mat.nu)), mat.E / (3 * (1 - 2 * mat.nu))
            mat.Hyperelastic("NEO_HOOKEAN", n=1, table=[[mu / 2, 2 / K]])


@pytest.mark.parametrize("dim", [2, 3])
def test_plain_and_hooks_newton_loops_agree_and_reactions_balance(dim):
    drive = {f"u{d + 1}": v for d, v in enumerate(_DRIVE[dim])}
    fixed = {f"u{d + 1}": 0.0 for d in range(dim)}
    m, st = _stack(dim, nlgeom=True, n_inc=4, etype=_EXACT_TANGENT[dim])
    _exact_material(m)
    m.DisplacementBC(name="Base", createStepName="S", region="LO.BOT", **fixed)
    m.DisplacementBC(name="Drive", createStepName="S", region="UP.TOP", **drive)
    st.extrapolation = "NO"                                        # solve_step has no initial estimate either
    ref, sys = _run(m, st)                                         # solver.solve

    m2, _ = _stack(dim, nlgeom=True, n_inc=4, etype=_EXACT_TANGENT[dim])
    _exact_material(m2)
    solver, sys2 = m2.create_solver(dim=dim)
    for k in range(1, 5):
        for i in sys2.global_nsets["LO.BOT"]:
            for d in range(dim):
                solver.set_dirichlet_bc(int(sys2.dof_map.transl_dofs[i, d]), 0.0)
        for i in sys2.global_nsets["UP.TOP"]:
            for d in range(dim):
                solver.set_dirichlet_bc(int(sys2.dof_map.transl_dofs[i, d]), _DRIVE[dim][d] * k / 4)
        converged, _ = solver.solve_step(dt=0.25)                  # the plain loop
        assert converged
    assert np.abs(solver.u - ref.u).max() < 1e-7 * np.abs(ref.u).max()
    f, f_ref = _rf(solver, sys2), _rf(ref, sys)
    base, top, slave = (sys.global_nsets[s] for s in ("LO.BOT", "UP.TOP", "UP.BOT"))
    np.testing.assert_allclose(f[base], f_ref[base], atol=1e-5 * np.abs(f_ref).max())
    assert np.abs(f_ref[base].sum(axis=0)).max() > 10.0
    assert np.abs(f_ref.sum(axis=0)).max() < 1e-12 * np.abs(f_ref).sum()   # the condensation loses no force
    for _ in range(3):                                             # same state, beyond the accepted residual (0.5 % of q)
        assert solver.solve_step(dt=1e-9)[0]
    f = _rf(solver, sys2)
    np.testing.assert_allclose(f[base].sum(axis=0), -f[top].sum(axis=0), atol=1e-10 * np.abs(f).max())
    assert np.abs(f_ref[slave]).max() == 0.0                       # the tie force is on the main nodes


@pytest.mark.parametrize("dim", [2, 3])
def test_condensed_tangent_is_the_jacobian_of_the_condensed_residual(dim):
    m, _ = _stack(dim, nlgeom=True, etype=_EXACT_TANGENT[dim])
    _exact_material(m)
    solver, sys = m.create_solver(dim=dim)
    rng = np.random.default_rng(5)
    slave = sys.dof_map.transl_dofs[sys.global_nsets["UP.BOT"]].ravel()
    retained = np.setdiff1d(np.arange(sys.dof_map.num_dofs), slave)
    u0 = np.zeros(sys.dof_map.num_dofs)
    u0[retained] = 0.03 * rng.standard_normal(retained.size)
    K, f0 = solver.assemble_system(u0, dt=1.0)
    K = K.toarray()[np.ix_(retained, retained)]
    h = 1e-6
    K_fd = np.empty_like(K)
    for jj, j in enumerate(retained):
        up, um = u0.copy(), u0.copy()
        up[j] += h
        um[j] -= h
        K_fd[:, jj] = ((solver.assemble_system(up, dt=1.0)[1] - solver.assemble_system(um, dt=1.0)[1]) / (2 * h))[retained]
    assert np.linalg.norm(K - K_fd) < 1e-6 * np.linalg.norm(K_fd)
    assert np.abs(f0[slave]).max() == 0.0


# ---------------------------------------------------------------------------------------------------
# tied to a rigid body (chained elimination: tied node -> rigid node -> reference point)
# ---------------------------------------------------------------------------------------------------

def _on_rigid_base(dim, **kw):
    """UP tied to LO, and LO a rigid body driven by a reference point off its axis."""
    m, st = _stack(dim, **kw)
    lo = m.parts["LO"]
    rp = max(lo.nodes) + 1
    lo.add_node(rp, [0.3, -0.5] if dim == 2 else [0.3, 0.8, -0.5])
    lo.Set(name="RP", nodes=[rp])
    m.RigidBody(name="RB", refPoint="LO.RP", elset="LO.ALLEL")
    return m, st


@pytest.mark.parametrize("dim", [2, 3])
def test_block_tied_to_a_rigid_body_follows_its_finite_rotation_stress_free(dim):
    m, st = _on_rigid_base(dim, nlgeom=True, n_inc=9)
    rotvec = np.array([0.0, 0.0, np.pi / 2]) if dim == 2 else np.array([0.5, -0.9, 1.1])
    shift = np.array([0.2, -0.1, 0.3])[:dim]
    motion = {f"u{i + 1}": s for i, s in enumerate(shift)}
    motion.update({"ur3": rotvec[2]} if dim == 2 else {f"ur{i + 1}": r for i, r in enumerate(rotvec)})
    m.DisplacementBC(name="RP", createStepName="S", region="LO.RP", **motion)
    solver, sys = _run(m, st)
    rp = sys.global_nsets["LO.RP"][0]
    R = Rotation.from_rotvec(rotvec).as_matrix()[:dim, :dim]
    X = np.asarray(sys.coords)
    solid = np.setdiff1d(np.arange(len(X)), [rp])
    exact = shift + (X - X[rp]) @ R.T - (X - X[rp])
    np.testing.assert_allclose(_U(solver, sys)[solid], exact[solid], atol=1e-8)
    assert np.abs(_rf(solver, sys)).max() < 1e-6 * E


@pytest.mark.parametrize("dim", [2, 3])
def test_force_through_the_tie_arrives_at_the_reference_point(dim):
    strain = 0.01
    m, st = _on_rigid_base(dim, nu=0.0)
    labels = ("u1", "u2", "ur3") if dim == 2 else ("u1", "u2", "u3", "ur1", "ur2", "ur3")
    m.DisplacementBC(name="RP", createStepName="S", region="LO.RP", **dict.fromkeys(labels, 0.0))
    m.DisplacementBC(name="Top", createStepName="S", region="UP.TOP", **{f"u{dim}": strain})
    solver, sys = _run(m, st)
    _, f = solver.assemble_system(solver.u, dt=1.0)
    rp = sys.global_nsets["LO.RP"][0]
    axial = np.zeros(dim)
    axial[-1] = -E * strain
    np.testing.assert_allclose(f[sys.dof_map.transl_dofs[rp]], axial, atol=1e-6 * E * strain)
    # the resultant acts at x = 0.5 (and y = 0.5); the reference point is at 0.3 (0.8)
    moment = np.cross([0.2, 0.0 if dim == 2 else -0.3, 0.0], [0.0, axial[-1], 0.0] if dim == 2 else axial)
    moment = moment[2:] if dim == 2 else moment
    rotations = [sys.dof_map.global_dof(rp, k) for k in ((6,) if dim == 2 else (4, 5, 6))]
    np.testing.assert_allclose(f[rotations], moment, atol=1e-6 * E * strain)


def test_load_on_a_node_tied_to_a_rigid_body_arrives_at_the_reference_point():
    m, st = _on_rigid_base(3)
    m.DisplacementBC(name="RP", createStepName="S", region="LO.RP", u1=0.0, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)
    force = np.array([3.0, -2.0, 5.0])
    m.ConcentratedForce(name="F", createStepName="S", region="UP.BOT", cf1=force[0], cf2=force[1], cf3=force[2])
    solver, sys = _run(m, st)
    rp, loaded = sys.global_nsets["LO.RP"][0], sys.global_nsets["UP.BOT"]
    _, f = solver.assemble_system(solver.u, dt=1.0)
    np.testing.assert_allclose(f[sys.dof_map.transl_dofs[rp]], -len(loaded) * force, rtol=1e-9)
    moment = -np.cross(sys.coords[loaded] - sys.coords[rp], force).sum(0)
    np.testing.assert_allclose(f[[sys.dof_map.global_dof(rp, k) for k in (4, 5, 6)]], moment, rtol=1e-9)


def test_secondary_nodes_overhanging_the_main_surface_stay_free():
    """UP is 1.4 wide on a main surface of width 1: its last row of nodes is 0.4 past the edge, yet belongs to
    facets that lie on the main surface by more than half."""
    m, st = _stack(3, n_lo=(2, 2, 1), n_up=(2, 2, 1), shape=lambda p: p, x_up=1.4)
    with pytest.warns(UserWarning, match="stay free"):
        solver, sys = m.create_solver(dim=3)
    terms, = solver._elimination_terms(np.zeros(solver.num_dofs))
    X = np.asarray(sys.coords)
    over = [i for i in sys.global_nsets["UP.BOT"] if X[i, 0] > 1.2]
    assert len(over) == 3
    assert not np.isin(sys.dof_map.transl_dofs[over], terms.slave_dofs).any()


def test_emcs_integrator_refuses_a_tie():
    m, _ = _stack(3)
    solver, _ = m.create_solver(dim=3)
    solver.time_integrator = "emcs"
    with pytest.raises(NotImplementedError, match="emcs"):
        solver.solve_step(dt=1.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_condensed_tangent_through_tie_and_rigid_body_at_a_rotated_state(dim):
    m, _ = _on_rigid_base(dim, nlgeom=True, etype=_EXACT_TANGENT[dim])
    _exact_material(m)
    solver, sys = m.create_solver(dim=dim)
    dm = sys.dof_map
    eliminated = np.union1d(dm.transl_dofs[sys.global_nsets["UP.BOT"]], dm.transl_dofs[sys.global_nsets["LO.ALLN"]])
    retained = np.setdiff1d(np.arange(dm.num_dofs), eliminated)
    u0 = np.zeros(dm.num_dofs)
    u0[retained] = 0.03 * np.random.default_rng(5).standard_normal(retained.size)
    rp = sys.global_nsets["LO.RP"][0]
    for k, angle in ((6, 0.5),) if dim == 2 else ((4, 0.3), (5, -0.4), (6, 0.5)):
        u0[dm.global_dof(rp, k)] = angle
    K, f0 = solver.assemble_system(u0, dt=1.0)
    K = K.toarray()[np.ix_(retained, retained)]
    h = 1e-6
    K_fd = np.empty_like(K)
    for jj, j in enumerate(retained):
        e = np.zeros_like(u0)
        e[j] = h
        K_fd[:, jj] = ((solver.assemble_system(u0 + e, dt=1.0)[1] - solver.assemble_system(u0 - e, dt=1.0)[1]) / (2 * h))[retained]
    assert np.linalg.norm(K - K_fd) < 1e-6 * np.linalg.norm(K_fd)
    assert np.abs(f0[eliminated]).max() == 0.0


# ---------------------------------------------------------------------------------------------------
# 5. which nodes are tied
# ---------------------------------------------------------------------------------------------------

def _with_far_element(**tie_kw):
    """UP gains a second, separate element 5 units away whose bottom face belongs to the secondary surface."""
    m, st = _stack(3, tie=False)
    p = m.parts["UP"]
    n0, e0 = max(p.nodes), max(p.elements)
    for k, (x, y, z) in enumerate([(5, 0, 1), (6, 0, 1), (6, 1, 1), (5, 1, 1), (5, 0, 2), (6, 0, 2), (6, 1, 2), (5, 1, 2)]):
        p.add_node(n0 + 1 + k, [float(x), float(y), float(z)])
    p.add_element(e0 + 1, "C3D8", list(range(n0 + 1, n0 + 9)))
    p.SectionAssignment(region=p.Set(name="FAREL", elements=[e0 + 1]), sectionName="SecUp")
    p.Set(name="FARTOP", nodes=list(range(n0 + 5, n0 + 9)))
    p.Set(name="FARBOT", nodes=list(range(n0 + 1, n0 + 5)))
    faces = [(f.element_id, f.face_id) for f in p.surfaces["SBOT"].faces]
    p.create_surface("SBOT", faces + [(e0 + 1, 1)])
    m.Tie(name="T", master="LO.STOP", slave="UP.SBOT", **tie_kw)
    _symmetric_base(m, 3)
    m.DisplacementBC(name="Far", createStepName="S", region="UP.FARTOP", u1=0.0, u2=0.3, u3=0.4)
    m.DisplacementBC(name="Top", createStepName="S", region="UP.TOP", u3=2e-3)
    return m, st, n0


def test_secondary_nodes_outside_the_position_tolerance_stay_free_and_are_reported():
    m, st, n0 = _with_far_element()
    with pytest.warns(UserWarning, match=rf"(?s)'T'.*4 of 20 secondary nodes.*not tied.*UP\.{n0 + 1}\b"):
        solver, sys = _run(m, st)
    U = _U(solver, sys)
    # not pinned at zero: the far element translates with its own driven face
    np.testing.assert_allclose(U[sys.global_nsets["UP.FARBOT"]], [[0.0, 0.3, 0.4]] * 4, atol=1e-9)
    np.testing.assert_allclose(U[sys.global_nsets["UP.BOT"], 2], 1e-3, rtol=1e-8)       # the others are tied


def test_position_tolerance_decides_and_none_tied_is_an_error():
    m, st = _stack(3, gap=0.2, tie_kw=dict(positionTolerance=0.25))
    _symmetric_base(m, 3)
    m.DisplacementBC(name="Top", createStepName="S", region="UP.TOP", u3=2.2e-3)
    solver, sys = _run(m, st)
    np.testing.assert_allclose(_U(solver, sys)[sys.global_nsets["UP.BOT"], 2], 1e-3, rtol=1e-8)
    m, st = _stack(3, gap=0.2)                                     # the default, 10 % of sqrt(0.5) or so, is smaller
    _symmetric_base(m, 3)
    with pytest.raises(ValueError, match=r"'T'.*no secondary node"):
        _run(m, st)


def test_tied_nset_restricts_the_tie_and_ignores_the_distance():
    m, st = _stack(3, gap=0.2, tie=False)
    p = m.parts["UP"]
    p.Set(name="HALF", nodes=[n for n in p.sets["BOT"].get_nodes().tolist() if p.nodes[n][0] < 0.5])
    m.Tie(name="T", master="LO.STOP", slave="UP.SBOT", tiedNset="UP.HALF")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        solver, sys = m.create_solver(dim=3)
    assert not [w for w in rec if "not tied" in str(w.message)]    # the user chose these nodes: nothing to report
    term = solver.constraints[0].elimination(np.zeros(solver.num_dofs))
    half = sys.global_nsets["UP.HALF"]
    assert sorted(term.slave_dofs.tolist()) == sorted(sys.dof_map.transl_dofs[half].ravel().tolist())
    np.testing.assert_allclose(sys.coords[half, 2], 1.0, atol=1e-14)


def test_node_based_secondary_surface_uses_node_to_surface():
    """A node set as the secondary surface: closest-point interpolation, exact for a linear field."""
    m, st = _stack(3, tie=False)
    m.Tie(name="T", master="LO.STOP", slave="UP.BOT")
    solver, sys = m.create_solver(dim=3)
    term = solver.constraints[0].elimination(np.zeros(solver.num_dofs))
    A = np.array([[0.1, 0.2, 0.3], [-0.2, 0.4, 0.1], [0.5, -0.3, 0.2]])
    u = (sys.coords @ A.T + 0.7)[:, :].ravel()
    np.testing.assert_allclose(term.jac @ u, u[term.slave_dofs], atol=1e-12)


# ---------------------------------------------------------------------------------------------------
# 6. refusals
# ---------------------------------------------------------------------------------------------------

def _solve_raises(exc, match, m, st):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(exc, match=match):
            MultiStepExecutor(m, verbose=False).execute_step(st)


def test_adjust_no_with_a_gap_is_refused_and_without_a_gap_is_exact():
    m, st = _stack(3, gap=0.02, tie_kw=dict(adjust=False))
    _solve_raises(NotImplementedError, r"(?s)'T'.*ADJUST=NO.*0\.02", m, st)
    m, st = _stack(3, tie_kw=dict(adjust=False))
    _symmetric_base(m, 3)
    m.Pressure(name="Pull", createStepName="S", region="UP.STOP", magnitude=-7.0)
    solver, sys = _run(m, st)
    expected = _uniaxial(sys.coords, 3, 7.0 / E)
    assert np.abs(_U(solver, sys) - expected).max() < 1e-8 * np.abs(expected).max()


def test_bc_on_a_tied_node_that_its_main_nodes_do_not_share_is_an_overconstraint():
    m, st = _stack(3)
    _symmetric_base(m, 3)
    m.DisplacementBC(name="Bad", createStepName="S", region="UP.BOT", u3=0.01)
    _solve_raises(ValueError, r"(?is)'T'.*prescribed.*main", m, st)


def test_node_tied_twice_and_chained_ties_are_refused():
    m, st = _stack(3)
    m.Tie(name="T2", master="LO.STOP", slave="UP.SBOT")
    _solve_raises(ValueError, r"(?i)eliminated by both", m, st)
    m, st = _stack(3)
    m.Tie(name="T2", master="UP.SBOT", slave="LO.STOP")
    _solve_raises(NotImplementedError, r"(?i)chained", m, st)


def test_surfaces_the_mortar_kernel_cannot_represent_are_refused():
    m, st = _stack(3, tie=False)
    m.Tie(name="T", master="LO.TOP", slave="UP.SBOT")              # node-based main surface
    _solve_raises(NotImplementedError, r"(?is)'T'.*node-based", m, st)

    m, st = _model(2)
    p = m.Part("Q", dim=2)
    for i, xy in enumerate([(0, 0), (1, 0), (1, 1), (0, 1), (.5, 0), (1, .5), (.5, 1), (0, .5)], start=1):
        p.add_node(i, [float(c) for c in xy])
    p.add_element(1, "CPE8", list(range(1, 9)))
    p.SectionAssignment(region=p.Set(name="A", elements=[1]), sectionName="SecLo")
    p.create_surface("STOP", [(1, 3)])
    m.root_assembly.Instance(name="Q", part=p)
    _block(m, "UP", (3, 1), (0.0, 1.0), (1.0, 2.0), "Up", "CPE4")
    m.Tie(name="T", master="Q.STOP", slave="UP.SBOT")
    _solve_raises(NotImplementedError, r"(?s)'T'.*CPE8", m, st)


def test_python_api_refuses_unknown_options_and_types():
    m = Model(name="X", dim=3)
    with pytest.raises(TypeError, match="bogus"):
        m.Tie(name="T", master="A", slave="B", bogus=1)
    with pytest.raises(ValueError, match="MORTAR"):
        m.Tie(name="T", master="A", slave="B", constraint_enforcement="MORTAR")
    with pytest.raises(ValueError, match=r"(?i)position tolerance.*tied nset"):
        m.Tie(name="T", master="A", slave="B", positionTolerance=0.1, tiedNset="N")
    with pytest.raises(ValueError, match=r"(?i)position tolerance"):
        m.Tie(name="T", master="A", slave="B", positionTolerance=-0.1)


# ---------------------------------------------------------------------------------------------------
# 7. .inp decks end to end
# ---------------------------------------------------------------------------------------------------

def _part_text(name, n, lo, hi, etype):
    """*PART text of a structured block, with its boundary node sets and layer element sets."""
    m = Model(name="tmp", dim=len(n))
    p = m.Part(name, dim=len(n))
    _grid(p, n, lo, hi, etype)
    out = [f"*PART, NAME={name}", "*NODE"]
    out += [f"{i}, " + ", ".join(repr(float(c)) for c in xyz) for i, xyz in p.nodes.items()]
    out += [f"*ELEMENT, TYPE={etype}, ELSET=EALL"]
    out += [f"{e}, " + ", ".join(map(str, conn)) for e, (_, conn) in p.elements.items()]
    idx = np.array(list(np.ndindex(*[k + 1 for k in n])))
    elems = np.array(list(np.ndindex(*n)))
    for s, mask in (("X0", idx[:, 0] == 0), ("Y0", idx[:, 1] == 0), ("BOT", idx[:, -1] == 0),
                    ("X0F", (idx[:, 0] == 0) & (idx[:, -1] > 0)), ("Y0F", (idx[:, 1] == 0) & (idx[:, -1] > 0))):
        out += [f"*NSET, NSET={s}"] + [f"{i + 1}," for i in np.flatnonzero(mask)]
    for s, mask in (("EBOT", elems[:, -1] == 0), ("ETOP", elems[:, -1] == n[-1] - 1)):
        out += [f"*ELSET, ELSET={s}"] + [f"{i + 1}," for i in np.flatnonzero(mask)]
    return "\n".join(out + [f"*SOLID SECTION, ELSET=EALL, MATERIAL={name}", "1.0,", "*END PART"]) + "\n"


def _deck(dim, tie="*TIE, NAME=T1"):
    n_lo, n_up = _N[dim]
    et, bot, top = (("CPE4", "S1", "S3"), ("C3D8", "S1", "S2"))[dim - 2]
    sides = "".join(f"LO.{s}0, {k}, {k}\nUP.{s}0F, {k}, {k}\n" for k, s in ((1, "X"), (2, "Y"))[: dim - 1])
    return (_part_text("LO", n_lo, (0.0,) * dim, (1.0,) * dim, et)
            + _part_text("UP", n_up, (0.0,) * (dim - 1) + (1.0,), (1.0,) * (dim - 1) + (2.0,), et)
            + "*ASSEMBLY, NAME=A\n*INSTANCE, NAME=LO, PART=LO\n*END INSTANCE\n*INSTANCE, NAME=UP, PART=UP\n*END INSTANCE\n"
            + f"*SURFACE, NAME=MAIN\nLO.ETOP, {top}\n*SURFACE, NAME=SEC\nUP.EBOT, {bot}\n*SURFACE, NAME=PULL\nUP.ETOP, {top}\n"
            + f"{tie}\nSEC, MAIN\n*END ASSEMBLY\n"
            + f"*MATERIAL, NAME=LO\n*ELASTIC\n{E}, {NU}\n*MATERIAL, NAME=UP\n*ELASTIC\n{E}, {NU}\n"
            + f"*BOUNDARY\nLO.BOT, {dim}, {dim}\n" + sides
            + "*STEP, NLGEOM=NO\n*STATIC\n1., 1.\n*DSLOAD\nPULL, P, -7.\n*END STEP\n")


@pytest.mark.parametrize("tie", ["*TIE, NAME=T1", "*TIE, NAME=T1, TYPE=SURFACE TO SURFACE, ADJUST=NO",
                                 "*TIE, NAME=T1, POSITION TOLERANCE=0.01, NO ROTATION, NO THICKNESS"])
@pytest.mark.parametrize("dim", [2, 3])
def test_deck_tie_passes_the_patch_test(dim, tie):
    from dispsolver.io.abaqus_reader import _parse_source

    reader, model = _parse_source(_deck(dim, tie), dim=dim, strict=True)
    assert not reader.physics_gaps()
    solver, sys = _run(model, model.steps[[s for s in model.steps if s != "Initial"][-1]])
    strain = 7.0 / E if dim == 3 else 7.0 * (1.0 - NU ** 2) / E
    expected = _uniaxial(sys.coords, dim, strain)
    assert np.abs(_U(solver, sys) - expected).max() < 1e-8 * np.abs(expected).max()


def test_deck_options_reach_the_model_and_defaults_are_abaqus_defaults():
    from dispsolver.io.abaqus_reader import _parse_source

    _, model = _parse_source(_deck(3), dim=3, strict=True)
    tie = model.constraints["T1"]
    assert (tie.position_tolerance, tie.adjust, tie.tied_nset, tie.constraint_enforcement) == (
        None, True, None, "SURFACE_TO_SURFACE")
    _, model = _parse_source(_deck(3, "*TIE, NAME=T1, TYPE=NODE TO SURFACE, TIED NSET=UP.X0, ADJUST=NO"), dim=3, strict=True)
    tie = model.constraints["T1"]
    assert (tie.adjust, tie.tied_nset, tie.constraint_enforcement) == (False, "UP.X0", "NODE_TO_SURFACE")


@pytest.mark.parametrize("param", ["CYCLIC SYMMETRY", "CONSTRAINT RATIO=0.5", "TYPE=MORTAR",
                                   "POSITION TOLERANCE=0.1, TIED NSET=UP.X0"])
def test_deck_options_without_an_implementation_stop_a_strict_run(param):
    from dispsolver.io.abaqus_reader import UnsupportedDeckError, execute_inp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UnsupportedDeckError, match="TIE"):
            execute_inp(_deck(3, f"*TIE, NAME=T1, {param}"), verbose=False)
