"""P1-1 / T6: *RIGID BODY solved by exact kinematic elimination (2D and 3D).

    u_s = u_RP + (R(theta_RP) - I) (X_s - X_RP)

Seams (public boundary only -- Model / .inp reader -> solver -> displacement, reactions):
- ``MultiStepExecutor`` (``solver.solve``, the hooks Newton loop) and ``solver.solve_step`` (the plain
  Newton loop) on a ``Model`` built through the Python API or read from a deck;
- ``solver.assemble_system`` for the tangent check.
Expected values are physics, never the solver's own output: scipy's rotation-vector -> matrix for the
rigid motion, the Euler-Bernoulli cantilever and the uniaxial column for the loaded cases, global
force/moment equilibrium of the support reactions, and a finite difference of the condensed residual.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dispsolver.model.model import Model
from dispsolver.solver.step_executor import MultiStepExecutor

RP3 = (1.5, -0.5, 3.0)                       # off-axis reference point: every lever arm is skew
ROTVEC_90_SKEW = (np.pi / 2.0) * np.array([1.0, 2.0, 2.0]) / 3.0


# ---------------------------------------------------------------------------------------------------
# model builders
# ---------------------------------------------------------------------------------------------------

def _column3d(*, kind="elset", nu=0.3, E=1000.0, rp=RP3, nlgeom=True, n_inc=10, base_fixed=False, etype="C3D8",
              n_block=1):
    """``n_block`` deformable unit cubes (z 0..n_block) under a rigid plate cube and a reference point.

    Node layers of four: layer 0 is the base; the plate is the top element (its two node layers, the lower
    one the interface), the RP node is the last. With ``n_block=1``: base 1-4, plate nodes 5-12, RP 13.
    ``kind``: how the body is declared: elset (body elements), tie (TIE NSET), pin (PIN NSET)."""
    m = Model(name="Col3D", dim=3)
    p = m.Part("P", dim=3)
    n_layer = n_block + 2
    nid = 1
    for k in range(n_layer):
        for x, y in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            p.add_node(nid, [x, y, float(k)])
            nid += 1
    rp_nid = nid
    p.add_node(rp_nid, list(rp))
    for e in range(1, n_block + 2):
        lo = 4 * (e - 1)
        p.add_element(e, etype, [lo + i for i in range(1, 9)])
    mat = m.Material(name="Steel", mat_type="ELASTIC")
    mat.E, mat.nu = E, nu
    m.SolidSection(name="Sec", material="Steel")
    p.SectionAssignment(region=p.Set(name="ALLEL", elements=list(range(1, n_block + 2))), sectionName="Sec")
    p.Set(name="BASE", nodes=[1, 2, 3, 4])
    p.Set(name="PLATE", elements=[n_block + 1])
    p.Set(name="PLATENODES", nodes=list(range(4 * n_block + 1, 4 * n_layer + 1)))
    p.Set(name="TOP", nodes=list(range(4 * n_layer - 3, 4 * n_layer + 1)))
    p.Set(name="RP", nodes=[rp_nid])
    m.root_assembly.Instance(name="I", part=p)
    if kind == "elset":
        m.RigidBody(name="RB", refPoint="I.RP", elset="I.PLATE")
    elif kind == "tie":
        m.RigidBody(name="RB", refPoint="I.RP", tieNset="I.PLATENODES")
    elif kind == "pin":
        m.RigidBody(name="RB", refPoint="I.RP", pinNset="I.PLATENODES")
    else:
        raise ValueError(kind)
    st = m.StaticStep(name="S", time_period=1.0, nlgeom=nlgeom, dt_init=1.0 / n_inc, dt_max=1.0 / n_inc)
    st.parent_model = m
    if base_fixed:
        m.DisplacementBC(name="Base", createStepName="S", region="I.BASE", u1=0.0, u2=0.0, u3=0.0)
    return m, st


def _strip2d(*, rp=(2.5, 3.0), nlgeom=True, n_inc=10, base_fixed=False):
    """2D: deformable CPE4 (y 0..1) under a rigid CPE4 (y 1..2); RP node 7. Plate nodes 3-6."""
    m = Model(name="Strip2D", dim=2)
    p = m.Part("P", dim=2)
    for nid, xy in enumerate([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.0, 2.0), (1.0, 2.0)], start=1):
        p.add_node(nid, list(xy))
    p.add_node(7, list(rp))
    p.add_element(1, "CPE4", [1, 2, 4, 3])
    p.add_element(2, "CPE4", [3, 4, 6, 5])
    mat = m.Material(name="Steel", mat_type="ELASTIC")
    mat.E, mat.nu = 1000.0, 0.3
    m.SolidSection(name="Sec", material="Steel", thickness=1.0)
    p.SectionAssignment(region=p.Set(name="ALLEL", elements=[1, 2]), sectionName="Sec")
    p.Set(name="BASE", nodes=[1, 2])
    p.Set(name="PLATE", elements=[2])
    p.Set(name="RP", nodes=[7])
    m.root_assembly.Instance(name="I", part=p)
    m.RigidBody(name="RB", refPoint="I.RP", elset="I.PLATE")
    st = m.StaticStep(name="S", time_period=1.0, nlgeom=nlgeom, dt_init=1.0 / n_inc, dt_max=1.0 / n_inc)
    st.parent_model = m
    if base_fixed:
        m.DisplacementBC(name="Base", createStepName="S", region="I.BASE", u1=0.0, u2=0.0)
    return m, st


def _node_u(solver, sys, nid, dim):
    idx = sys.nid_to_idx[nid]
    return np.array([solver.u[sys.dof_map.global_dof(idx, d + 1)] for d in range(dim)])


def _rigid_positions_3d(X, X_rp, u_rp, rotvec):
    R = Rotation.from_rotvec(rotvec).as_matrix()
    return X_rp + u_rp + (X - X_rp) @ R.T


# ---------------------------------------------------------------------------------------------------
# 1. prescribed RP translation + finite rotation: slaves on the rigid motion, free body stress free
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["elset", "tie", "pin"])
def test_3d_finite_rotation_about_skew_axis_moves_slaves_exactly_and_free_block_stress_free(kind):
    m, st = _column3d(kind=kind, n_inc=10)
    u_rp = np.array([0.3, -0.2, 0.4])
    m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", u1=u_rp[0], u2=u_rp[1], u3=u_rp[2],
                     ur1=ROTVEC_90_SKEW[0], ur2=ROTVEC_90_SKEW[1], ur3=ROTVEC_90_SKEW[2])
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    solver, sys = exe.solver, exe.sys

    X_rp = np.array(RP3)
    X = np.array([sys.coords[sys.nid_to_idx[n], :3] for n in range(1, 13)])
    expected = _rigid_positions_3d(X, X_rp, u_rp, ROTVEC_90_SKEW)
    actual = np.array([X[i] + _node_u(solver, sys, n, 3) for i, n in enumerate(range(1, 13))])
    err = np.abs(actual - expected)
    assert err[4:].max() < 1e-12, f"slave nodes off the rigid motion by {err[4:].max():.2e}"
    # the deformable block has no other support: it must ride along rigidly, without stress
    assert err[:4].max() < 1e-6, f"free block off the rigid motion by {err[:4].max():.2e}"

    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[13]
    reaction = np.array([solver.f_int[dm.global_dof(rp_idx, lab)] for lab in range(1, 7)])
    assert np.abs(reaction).max() < 1e-5, f"a stress-free rigid motion must not load the RP: {reaction}"


def test_2d_finite_rotation_about_z_moves_slaves_exactly_and_free_block_stress_free():
    m, st = _strip2d(n_inc=10)
    u_rp, th = np.array([0.25, -0.15]), np.pi / 2.0
    m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", u1=u_rp[0], u2=u_rp[1], ur3=th)
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    solver, sys = exe.solver, exe.sys

    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    X_rp = np.array([2.5, 3.0])
    err = []
    for n in range(1, 7):
        X = sys.coords[sys.nid_to_idx[n], :2]
        x_exp = X_rp + u_rp + R @ (X - X_rp)
        err.append(np.abs(X + _node_u(solver, sys, n, 2) - x_exp).max())
    assert max(err[2:]) < 1e-12, f"slave nodes off the rigid motion by {max(err[2:]):.2e}"
    assert max(err[:2]) < 1e-6, f"free block off the rigid motion by {max(err[:2]):.2e}"

    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[7]
    reaction = np.array([solver.f_int[dm.global_dof(rp_idx, lab)] for lab in (1, 2, 6)])
    assert np.abs(reaction).max() < 1e-5, f"a stress-free rigid motion must not load the RP: {reaction}"


# ---------------------------------------------------------------------------------------------------
# 2. force and moment at the RP of a rigid plate bonded to an elastic block with a fixed base
# ---------------------------------------------------------------------------------------------------

def test_3d_axial_force_at_rp_matches_uniaxial_closed_form():
    """nu = 0 column of unit section and unit height: u_z = F L / (E A) everywhere on the plate."""
    E, F = 1000.0, 50.0
    m, st = _column3d(nu=0.0, E=E, rp=(0.5, 0.5, 2.5), nlgeom=False, n_inc=1, base_fixed=True)
    m.ConcentratedForce(name="Push", createStepName="S", region="I.RP", cf3=F)
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map

    u_exact = F * 1.0 / (E * 1.0)
    for n in list(range(5, 13)) + [13]:
        assert _node_u(solver, sys, n, 3)[2] == pytest.approx(u_exact, rel=1e-6), f"node {n}"
    rp_idx = sys.nid_to_idx[13]
    assert solver.f_int[dm.global_dof(rp_idx, 3)] == pytest.approx(F, rel=1e-6)          # RF at the RP
    base = sum(solver.f_int[dm.global_dof(sys.nid_to_idx[n], 3)] for n in range(1, 5))
    assert base == pytest.approx(-F, rel=1e-6)                                            # base balances it
    for lab in (4, 5, 6):                                                                 # centred: no rotation
        assert abs(solver.u[dm.global_dof(rp_idx, lab)]) < 1e-9


def _run_3d_loaded(load, *, prescribed=None):
    """Linear (NLGEOM off) column, fixed base. ``load``: dict cf1..cm3 at the RP, or ``prescribed``: the RP motion."""
    m, st = _column3d(kind="elset", nlgeom=False, n_inc=1, base_fixed=True)
    if prescribed is None:
        m.ConcentratedForce(name="Load", createStepName="S", region="I.RP", **load)
    else:
        m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", **prescribed)
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    return exe.solver, exe.sys


def test_3d_force_and_moment_at_rp_balance_base_reactions_and_equal_the_equivalent_prescribed_motion():
    load = dict(cf1=12.0, cf2=-7.0, cf3=40.0, cm1=9.0, cm2=-14.0, cm3=6.0)
    F = np.array([load["cf1"], load["cf2"], load["cf3"]])
    M = np.array([load["cm1"], load["cm2"], load["cm3"]])
    solver, sys = _run_3d_loaded(load)
    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[13]

    # (a) global equilibrium of the support reactions, moments taken about the RP (small displacement)
    X_rp = np.array(RP3)
    Fb = np.zeros(3)
    Mb = np.zeros(3)
    for n in range(1, 5):
        idx = sys.nid_to_idx[n]
        f = np.array([solver.f_int[dm.global_dof(idx, d)] for d in (1, 2, 3)])
        Fb += f
        Mb += np.cross(sys.coords[idx, :3] - X_rp, f)
    np.testing.assert_allclose(Fb, -F, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(Mb, -M, rtol=1e-6, atol=1e-6)

    # (b) RF/CM at the RP are the applied load
    rf_cm = np.array([solver.f_int[dm.global_dof(rp_idx, lab)] for lab in range(1, 7)])
    np.testing.assert_allclose(rf_cm, np.concatenate([F, M]), rtol=1e-6, atol=1e-6)

    # (c) imposing the RP motion the load produced gives the same field and the same reaction
    motion = {f"u{k + 1}": float(solver.u[dm.global_dof(rp_idx, k + 1)]) for k in range(3)}
    motion.update({f"ur{k + 1}": float(solver.u[dm.global_dof(rp_idx, k + 4)]) for k in range(3)})
    assert max(abs(v) for v in motion.values()) > 1e-4           # a real response, not a vacuous zero
    solver2, sys2 = _run_3d_loaded(None, prescribed=motion)
    scale = float(np.abs(solver.u).max())
    assert float(np.abs(solver2.u - solver.u).max()) < 1e-8 * scale
    rf_cm2 = np.array([solver2.f_int[sys2.dof_map.global_dof(sys2.nid_to_idx[13], lab)] for lab in range(1, 7)])
    np.testing.assert_allclose(rf_cm2, np.concatenate([F, M]), rtol=1e-6, atol=1e-6)


def test_2d_tip_moment_on_rigid_end_section_matches_euler_bernoulli_python_and_deck():
    from dispsolver.io.abaqus_reader import _parse_source

    L, h, nx, ny, E, nu, M0 = 10.0, 1.0, 20, 2, 10000.0, 0.3, 1.0
    E_eff = E / (1.0 - nu ** 2)
    I_sec = h ** 3 / 12.0
    theta_theory = M0 * L / (E_eff * I_sec)
    v_tip_theory = M0 * L ** 2 / (2.0 * E_eff * I_sec)

    lines = ["*NODE"]
    grid = np.zeros((nx + 1, ny + 1), dtype=int)
    nid = 1
    for i in range(nx + 1):
        for j in range(ny + 1):
            lines.append(f"{nid}, {L * i / nx:.8f}, {h * j / ny:.8f}")
            grid[i, j] = nid
            nid += 1
    rp_nid = nid
    lines.append(f"{rp_nid}, {L:.8f}, {0.5 * h:.8f}")
    lines.append("*ELEMENT, TYPE=CPE4I, ELSET=BEAM")
    eid = 1
    for i in range(nx):
        for j in range(ny):
            lines.append(f"{eid}, {grid[i, j]}, {grid[i + 1, j]}, {grid[i + 1, j + 1]}, {grid[i, j + 1]}")
            eid += 1
    lines += ["*NSET, NSET=LEFT", ", ".join(str(grid[0, j]) for j in range(ny + 1)),
              "*NSET, NSET=RIGHT", ", ".join(str(grid[nx, j]) for j in range(ny + 1)),
              f"*NSET, NSET=RP\n{rp_nid}",
              "*RIGID BODY, REF NODE=RP, TIE NSET=RIGHT",
              f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {nu}",
              "*SOLID SECTION, ELSET=BEAM, MATERIAL=MAT\n1.",
              "*BOUNDARY\nLEFT, 1, 2, 0.0",
              f"*STEP, NLGEOM=NO\n*STATIC\n1.0, 1.0\n*CLOAD\nRP, 6, {M0}\n*END STEP"]
    _, model = _parse_source("\n".join(lines) + "\n", dim=2, strict=True)
    step = model.steps[[s for s in model.steps if s != "Initial"][-1]]
    exe = MultiStepExecutor(model, verbose=False)
    assert exe.execute_step(step) is True
    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[rp_nid]
    theta_rp = float(solver.u[dm.global_dof(rp_idx, 6)])
    v_tip = float(solver.u[dm.global_dof(rp_idx, 2)])
    assert abs(theta_rp - theta_theory) / theta_theory < 0.02
    assert abs(v_tip - v_tip_theory) / v_tip_theory < 0.02
    # CM at the RP is the applied moment; the root carries -M0
    assert solver.f_int[dm.global_dof(rp_idx, 6)] == pytest.approx(M0, rel=1e-6)
    sec = solver.compute_section_reactions([grid[0, j] for j in range(ny + 1)], center_pt=(0.0, 0.5 * h))
    assert abs(sec["Mz"] + M0) / M0 < 1e-3


# ---------------------------------------------------------------------------------------------------
# 3. tangent consistency (finite difference of the condensed residual) and quadratic convergence
# ---------------------------------------------------------------------------------------------------

# Exact-tangent element: C3D8 (co-rotational B-bar) drops the rotation-derivative terms of its own tangent on
# purpose (raw element tangent vs finite difference 0.69 at this state), which would hide whether the
# CONDENSATION is exact. C3D8_FBAR is total Lagrangian; its tangent is the Jacobian of its force.
_TOWER = dict(etype="C3D8_FBAR", n_block=2)                 # base 1-4, free layer 5-8, slaves 9-16, RP 17
_TOWER_RP = 17
_TOWER_SLAVE_NODES = range(9, 17)


def _tower_state(rot_deg=40.0):
    """A stressed, strongly rotated state: base fixed, interior layer free, RP driven (translation + skew rotation)."""
    m, st = _column3d(kind="elset", nlgeom=True, n_inc=8, base_fixed=True, rp=(1.5, -0.5, 4.0), **_TOWER)
    rv = np.deg2rad(rot_deg) * np.array([1.0, 2.0, 2.0]) / 3.0
    m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", u1=0.05, u2=-0.03, u3=0.04,
                     ur1=rv[0], ur2=rv[1], ur3=rv[2])
    st.extrapolation = "NO"                # the start state of the Newton test must not depend on the initial estimate
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    return exe.solver, exe.sys


def _tower_dofs(sys):
    dm = sys.dof_map
    slave = np.array([dm.global_dof(sys.nid_to_idx[n], d) for n in _TOWER_SLAVE_NODES for d in (1, 2, 3)])
    rp = np.array([dm.global_dof(sys.nid_to_idx[_TOWER_RP], lab) for lab in range(1, 7)])
    base = np.array([dm.global_dof(sys.nid_to_idx[n], d) for n in range(1, 5) for d in (1, 2, 3)])
    free = np.array([dm.global_dof(sys.nid_to_idx[n], d) for n in range(5, 9) for d in (1, 2, 3)])
    return slave, rp, base, free


def test_condensed_tangent_is_the_jacobian_of_the_condensed_residual_at_a_rotated_state():
    solver, sys = _tower_state()
    slave, rp, base, free = _tower_dofs(sys)
    retained = np.setdiff1d(np.arange(sys.dof_map.num_dofs), slave)

    rng = np.random.default_rng(3)
    u0 = solver.u.copy()
    u0[retained] += 1e-3 * rng.standard_normal(retained.size)       # off equilibrium: nonzero slave forces
    K, f0 = solver.assemble_system(u0, dt=1.0)
    K = K.toarray()

    h = 1e-6
    K_fd = np.zeros((retained.size, retained.size))
    for jj, j in enumerate(retained):
        up, um = u0.copy(), u0.copy()
        up[j] += h
        um[j] -= h
        _, fp = solver.assemble_system(up, dt=1.0)
        _, fm = solver.assemble_system(um, dt=1.0)
        K_fd[:, jj] = ((fp - fm) / (2.0 * h))[retained]
    K_ret = K[np.ix_(retained, retained)]
    assert np.linalg.norm(K_fd) > 1.0
    rel = np.linalg.norm(K_ret - K_fd) / np.linalg.norm(K_fd)
    assert rel < 1e-6, f"condensed tangent differs from the finite difference by {rel:.2e}"
    rp_block = K[np.ix_(rp[3:], rp[3:])]                            # the rotational block carries the geometric term
    rel_rot = np.linalg.norm(rp_block - K_fd[np.ix_(np.searchsorted(retained, rp[3:]), np.searchsorted(retained, rp[3:]))])
    assert rel_rot / np.linalg.norm(rp_block) < 1e-6
    assert np.abs(f0[slave]).max() == 0.0                           # nothing is left on the eliminated rows


def test_newton_on_the_condensed_system_converges_quadratically_under_finite_rotation():
    """Move the RP rotation 40 -> 40.12 degrees by a force step (RP DOFs free and loaded) with plain Newton on
    the public tangent and residual. Quadratic convergence is the test of the tangent, geometric term included."""
    solver, sys = _tower_state(rot_deg=40.0)
    slave, rp, base, free_block = _tower_dofs(sys)
    free = np.concatenate([free_block, rp])
    u_target = solver.u.copy()
    u_target[rp[3:]] *= 1.003
    _, f_hold = solver.assemble_system(u_target, dt=1.0)           # a load of the size that moves the RP 0.12 degrees
    f_ext = np.zeros(sys.dof_map.num_dofs)
    f_ext[rp] = f_hold[rp]

    u = solver.u.copy()                                              # start from the 40 degree state
    norms = []
    for _ in range(8):
        K, f = solver.assemble_system(u, dt=1.0)
        r = (f_ext - f)[free]
        norms.append(float(np.linalg.norm(r)))
        if norms[-1] < 1e-9:
            break
        u[free] += np.linalg.solve(K[free][:, free].toarray(), r)
    assert norms[0] > 1.0 and norms[-1] < 1e-8 and len(norms) <= 5, norms
    # observed order p = ln(r_{k+1}/r_k) / ln(r_k/r_{k-1}), on iterates above the roundoff floor of this problem
    rates = [np.log(norms[k + 1] / norms[k]) / np.log(norms[k] / norms[k - 1])
             for k in range(1, len(norms) - 1) if norms[k + 1] > 1e-8]
    assert rates and min(rates) > 1.8, (norms, rates)


# ---------------------------------------------------------------------------------------------------
# 4. both Newton loops give the same result
# ---------------------------------------------------------------------------------------------------

def test_hooks_loop_and_plain_loop_agree_under_finite_rotation():
    rv = np.deg2rad(60.0) * np.array([1.0, 2.0, 2.0]) / 3.0
    drive = dict(u1=0.05, u2=-0.03, u3=0.04, ur1=rv[0], ur2=rv[1], ur3=rv[2])

    m1, st1 = _column3d(kind="elset", nlgeom=True, n_inc=6, base_fixed=True)
    m1.DisplacementBC(name="Drive", createStepName="S", region="I.RP", **drive)
    exe = MultiStepExecutor(m1, verbose=False)
    assert exe.execute_step(st1) is True                      # solver.solve -> the hooks loop
    ref, sys1 = exe.solver, exe.sys

    m2, _ = _column3d(kind="elset", nlgeom=True, n_inc=6, base_fixed=True)
    solver, sys2 = m2.create_solver3d()                       # no step BCs: driven by hand below
    dm = sys2.dof_map
    rp_idx = sys2.nid_to_idx[13]
    for n in range(1, 5):
        for d in (1, 2, 3):
            solver.set_dirichlet_bc(dm.global_dof(sys2.nid_to_idx[n], d), 0.0)
    labels = {"u1": 1, "u2": 2, "u3": 3, "ur1": 4, "ur2": 5, "ur3": 6}
    n_inc = 6
    for k in range(1, n_inc + 1):
        for key, lab in labels.items():
            solver.set_dirichlet_bc(dm.global_dof(rp_idx, lab), drive[key] * k / n_inc)
        converged, _ = solver.solve_step(dt=1.0 / n_inc)    # the plain loop
        assert converged

    assert float(np.abs(solver.u - ref.u).max()) < 1e-7 * float(np.abs(ref.u).max())
    for lab in range(1, 7):
        assert solver.f_int[dm.global_dof(rp_idx, lab)] == pytest.approx(
            ref.f_int[sys1.dof_map.global_dof(rp_idx, lab)], rel=1e-5, abs=1e-6)


# ---------------------------------------------------------------------------------------------------
# 5. conflicts and unsupported options are refused, never ignored
# ---------------------------------------------------------------------------------------------------

def _solve(m, st):
    return MultiStepExecutor(m, verbose=False).execute_step(st)


def test_prescribed_bc_on_a_slave_node_is_an_overconstraint():
    m, st = _column3d(base_fixed=True)
    m.DisplacementBC(name="Bad", createStepName="S", region="I.TOP", u1=0.01)
    m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", u3=0.1)
    with pytest.raises(ValueError, match=r"(?i)slave|eliminated|overconstrain"):
        _solve(m, st)


def test_node_in_two_rigid_bodies_is_refused():
    m, st = _column3d(base_fixed=True)
    p = m.parts["P"]
    p.add_node(14, [3.0, 3.0, 3.0])
    p.Set(name="RP2", nodes=[14])
    p.Set(name="SHARED", nodes=[12, 11])
    m.RigidBody(name="RB2", refPoint="I.RP2", tieNset="I.SHARED")
    m.DisplacementBC(name="Drive", createStepName="S", region="I.RP", u3=0.1)
    with pytest.raises(ValueError, match=r"(?i)twice|more than one|two rigid|already"):
        _solve(m, st)


def test_load_on_a_slave_node_balances_the_base_with_its_current_moment_arm():
    """Finite deflection: the base reactions balance the force at the CURRENT position of the loaded nodes.
    C3D8_FBAR: the internal forces of C3D8 itself are 2 % out of moment balance at this deflection."""
    m, st = _column3d(base_fixed=True, nlgeom=True, n_inc=5, etype="C3D8_FBAR")
    load = np.array([9.0, -4.0, 2.0])
    m.ConcentratedForce(name="OnSlave", createStepName="S", region="I.TOP", cf1=load[0], cf2=load[1], cf3=load[2])
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    solver, sys = exe.solver, exe.sys
    tr = sys.dof_map.transl_dofs
    top, base = sys.global_nsets["I.TOP"], [sys.nid_to_idx[n] for n in range(1, 5)]
    f_ext = np.zeros(solver.num_dofs)
    f_ext[tr[top]] = load
    for _ in range(4):  # the default acceptance leaves up to 0.5 % out of balance
        assert solver.solve_step(dt=1.0, f_ext=f_ext)[0]
    x = sys.coords + solver.u[tr]
    assert np.abs(solver.u[tr[top]]).max() > 0.01
    f = solver.f_int[tr[base]]
    np.testing.assert_allclose(f.sum(0), -len(top) * load, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.cross(x[base], f).sum(0), -np.cross(x[top], load).sum(0), rtol=1e-4, atol=1e-3)


def test_rigid_body_without_slaves_analytical_surface_is_refused():
    m, st = _column3d(base_fixed=True, nlgeom=False, n_inc=1)
    del m.constraints["RB"]
    m.RigidBody(name="RBA", refPoint="I.RP")
    with pytest.raises(NotImplementedError, match=r"(?i)analytical|no slave|ELSET"):
        _solve(m, st)


@pytest.mark.parametrize("kw", [{"isothermal": True}, {"position": "CENTER OF MASS"}])
def test_python_api_refuses_isothermal_and_center_of_mass(kw):
    m = Model(name="X", dim=3)
    with pytest.raises(NotImplementedError, match=r"(?i)isothermal|center of mass|position"):
        m.RigidBody(name="RB", refPoint="I.RP", elset="I.PLATE", **kw)


def test_python_api_refuses_unknown_option():
    m = Model(name="X", dim=3)
    with pytest.raises(TypeError, match=r"(?i)bogus"):
        m.RigidBody(name="RB", refPoint="I.RP", elset="I.PLATE", bogus=1)


@pytest.mark.parametrize("param,word", [("ISOTHERMAL=YES", "ISOTHERMAL"), ("POSITION=CENTER OF MASS", "POSITION")])
def test_deck_isothermal_and_center_of_mass_are_reported_as_physics_gaps(param, word):
    """The reader's own gap register is the deck boundary: the option must not be read as if supported."""
    from dispsolver.io.abaqus_reader import _parse_source

    deck = _DECK_3D.replace("*RIGID BODY, REF NODE=RP, ELSET=PLATE", f"*RIGID BODY, REF NODE=RP, ELSET=PLATE, {param}")
    reader, _ = _parse_source(deck, dim=3, strict=True)
    gaps = reader.physics_gaps()
    assert any("RIGID BODY" in g and word in g for g in gaps), gaps


# ---------------------------------------------------------------------------------------------------
# 6. .inp decks end to end
# ---------------------------------------------------------------------------------------------------

_DECK_3D = """*NODE
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 1
6, 1, 0, 1
7, 1, 1, 1
8, 0, 1, 1
9, 0, 0, 2
10, 1, 0, 2
11, 1, 1, 2
12, 0, 1, 2
13, 1.5, -0.5, 3.0
*ELEMENT, TYPE=C3D8, ELSET=BLOCK
1, 1,2,3,4,5,6,7,8
*ELEMENT, TYPE=C3D8, ELSET=PLATE
2, 5,6,7,8,9,10,11,12
*NSET, NSET=BASE
1,2,3,4
*NSET, NSET=PLATENODES
5,6,7,8,9,10,11,12
*NSET, NSET=RP
13
*RIGID BODY, REF NODE=RP, ELSET=PLATE
*MATERIAL, NAME=STEEL
*ELASTIC
1000., 0.3
*SOLID SECTION, ELSET=BLOCK, MATERIAL=STEEL
*SOLID SECTION, ELSET=PLATE, MATERIAL=STEEL
*BOUNDARY
BASE, 1, 3, 0.
*STEP, NLGEOM=NO
*STATIC
1., 1.
*CLOAD
RP, 1, 12.
RP, 3, 40.
*END STEP
"""


@pytest.mark.parametrize("body", [
    "*RIGID BODY, REF NODE=RP, ELSET=PLATE",
    "*RIGID BODY, REF NODE=RP, TIE NSET=PLATENODES",
    "*RIGID BODY, REF NODE=RP, PIN NSET=PLATENODES",
])
def test_deck_rigid_body_elset_tie_and_pin_give_the_python_api_answer(body):
    from dispsolver.io.abaqus_reader import _parse_source

    _, model = _parse_source(_DECK_3D.replace("*RIGID BODY, REF NODE=RP, ELSET=PLATE", body), dim=3, strict=True)
    step = model.steps[[s for s in model.steps if s != "Initial"][-1]]
    exe = MultiStepExecutor(model, verbose=False)
    assert exe.execute_step(step) is True
    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map

    ref, sys_ref = _run_3d_loaded(dict(cf1=12.0, cf3=40.0))
    assert float(np.abs(solver.u - ref.u).max()) < 1e-8 * float(np.abs(ref.u).max())
    rp_idx = sys.nid_to_idx[13]
    assert solver.f_int[dm.global_dof(rp_idx, 1)] == pytest.approx(12.0, rel=1e-6)
    assert solver.f_int[dm.global_dof(rp_idx, 3)] == pytest.approx(40.0, rel=1e-6)
    assert solver.f_int[dm.global_dof(rp_idx, 5)] == pytest.approx(0.0, abs=1e-6)            # no moment applied
    # the plate follows the RP: rigid motion of the reference point's rotation, small-displacement form
    u_rp = np.array([solver.u[dm.global_dof(rp_idx, d)] for d in (1, 2, 3)])
    th = np.array([solver.u[dm.global_dof(rp_idx, d)] for d in (4, 5, 6)])
    for n in range(5, 13):
        idx = sys.nid_to_idx[n]
        u_n = np.array([solver.u[dm.global_dof(idx, d)] for d in (1, 2, 3)])
        np.testing.assert_allclose(u_n, u_rp + np.cross(th, sys.coords[idx, :3] - np.array(RP3)), atol=1e-12)


def test_deck_3d_finite_rotation_boundary_on_the_reference_node():
    """*BOUNDARY on the RP rotation DOFs 4-6 of a *RIGID BODY, finite step."""
    from dispsolver.io.abaqus_reader import _parse_source

    rv = np.deg2rad(50.0) * np.array([1.0, 2.0, 2.0]) / 3.0
    deck = _DECK_3D.replace(
        "*CLOAD\nRP, 1, 12.\nRP, 3, 40.\n",
        f"*BOUNDARY\nRP, 1, 1, 0.1\nRP, 2, 2, -0.05\nRP, 3, 3, 0.07\nRP, 4, 4, {rv[0]}\nRP, 5, 5, {rv[1]}\nRP, 6, 6, {rv[2]}\n",
    ).replace("*STEP, NLGEOM=NO", "*STEP, NLGEOM=YES, INC=40").replace("1., 1.\n", "0.1, 1.\n")
    _, model = _parse_source(deck, dim=3, strict=True)
    step = model.steps[[s for s in model.steps if s != "Initial"][-1]]
    exe = MultiStepExecutor(model, verbose=False)
    assert exe.execute_step(step) is True
    solver, sys = exe.solver, exe.sys
    X_rp = np.array(RP3)
    for n in range(5, 13):
        X = sys.coords[sys.nid_to_idx[n], :3]
        x_exp = _rigid_positions_3d(X[None, :], X_rp, np.array([0.1, -0.05, 0.07]), rv)[0]
        assert np.abs(X + _node_u(solver, sys, n, 3) - x_exp).max() < 1e-12
