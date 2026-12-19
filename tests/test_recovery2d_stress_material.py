"""RED: 2D stress recovery must use the element's own material (not E=1000/nu=0.3).

Expectations are reaction/current-area or analytical values, never output-vs-output.
Covers: Model path + dict-material DynamicSolver2D path, tension + shear,
two-material model, Neo-Hookean CPE4H simple shear, J2 yield + unload,
large rigid rotation frame indifference.
"""
import warnings
import numpy as np
import pytest

from dispsolver.model import Model
from dispsolver.output import FieldPosition
from dispsolver.output.recovery2d import recover_2d_fields


def _tension_model(E, nu, u_pull=0.001, W=10.0, H=2.0):
    m = Model("T", dim=2)
    p = m.Part("P", dim=2)
    for i, c in enumerate([[0., 0.], [W, 0.], [W, H], [0., H]], 1):
        p.add_node(i, c)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    m.Material("M").Elastic(E=E, nu=nu)
    m.SolidSection("S", material="M", thickness=1.0)
    p.create_set("L", nodes=[1, 4])
    p.create_set("R", nodes=[2, 3])
    p.create_set("N1", nodes=[1])
    m.root_assembly.Instance("I", p)
    s = m.Step("s", time_period=1.0, dt_init=1.0)
    m.DisplacementBC("a", createStepName="s", region="I.L", u1=0.0)
    m.DisplacementBC("b", createStepName="s", region="I.N1", u2=0.0)
    m.DisplacementBC("c", createStepName="s", region="I.R", u1=u_pull)
    s.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    sol, sys = m.create_solver2d("s")
    odb = sol.solve_with_odb(step=s, sys=sys, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    rf = f["RF"].data
    rf_sum_x = float(rf[1, 0] + rf[2, 0])
    area = H * 1.0
    return sol, odb, rf_sum_x / area, float(f["S"].data[0, 0]), float(f["S"].data[0, 1])


@pytest.mark.parametrize("E", [4000.0, 210000.0])
@pytest.mark.parametrize("nu", [0.3, 0.45])
def test_linear_tension_uses_material(E, nu):
    sol, odb, sig_rf, s11, s22 = _tension_model(E, nu)
    assert abs(s11 - sig_rf) / max(abs(sig_rf), 1e-12) < 0.02, \
        f"E={E} nu={nu}: S11={s11:.6f} vs RF/area={sig_rf:.6f}"


def _shear_model(E, nu, gamma=1e-4, W=10.0, H=2.0):
    m = Model("SH", dim=2)
    p = m.Part("P", dim=2)
    for i, c in enumerate([[0., 0.], [W, 0.], [W, H], [0., H]], 1):
        p.add_node(i, c)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    m.Material("M").Elastic(E=E, nu=nu)
    m.SolidSection("S", material="M", thickness=1.0)
    p.create_set("B", nodes=[1, 2])
    p.create_set("T", nodes=[3, 4])
    m.root_assembly.Instance("I", p)
    s = m.Step("s", time_period=1.0, dt_init=1.0)
    m.DisplacementBC("bot", createStepName="s", region="I.B", u1=0.0, u2=0.0)
    m.DisplacementBC("top", createStepName="s", region="I.T", u1=gamma * H, u2=0.0)
    s.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    sol, sys = m.create_solver2d("s")
    odb = sol.solve_with_odb(step=s, sys=sys, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    rf = f["RF"].data
    rf_top_x = float(rf[2, 0] + rf[3, 0])
    area = W * 1.0
    mu = E / (2.0 * (1.0 + nu))
    return sol, rf_top_x / area, float(f["S"].data[0, 3]), mu * gamma


@pytest.mark.parametrize("E,nu", [(4000.0, 0.3), (210000.0, 0.45)])
def test_linear_shear_uses_material(E, nu):
    sol, sig_rf, s12, exact = _shear_model(E, nu)
    assert abs(s12 - sig_rf) / max(abs(sig_rf), 1e-12) < 0.03, \
        f"E={E} nu={nu}: S12={s12:.6f} vs RF/area={sig_rf:.6f}"
    assert abs(s12 - exact) / max(abs(exact), 1e-12) < 0.05, \
        f"E={E} nu={nu}: S12={s12:.6f} vs mu*gamma={exact:.6f}"


def test_dict_material_path_tension():
    from dispsolver.mesh2d.mesh2d import Mesh2D
    from dispsolver.solver2d.dynamic2d import DynamicSolver2D
    E, nu = 210000.0, 0.3
    mesh = Mesh2D()
    mesh.add_node(1, 0.0, 0.0)
    mesh.add_node(2, 10.0, 0.0)
    mesh.add_node(3, 10.0, 2.0)
    mesh.add_node(4, 0.0, 2.0)
    mesh.add_element(1, [1, 2, 3, 4], "CPE4", pid=1)
    solver = DynamicSolver2D(mesh, materials={1: {"E": E, "nu": nu}}, nlgeom=False)
    solver.fix_dof(1, 0, 0.0)
    solver.fix_dof(4, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    solver.fix_dof(2, 0, 0.001)
    solver.fix_dof(3, 0, 0.001)
    conv, _ = solver.solve_step(dt=1.0)
    assert conv
    res = recover_2d_fields(solver, ["S", "RF"], FieldPosition.CENTROID)
    rf = res["RF"].data
    sig_rf = float(rf[1, 0] + rf[2, 0]) / 2.0
    s11 = float(res["S"].data[0, 0])
    assert abs(s11 - sig_rf) / max(abs(sig_rf), 1e-12) < 0.02, \
        f"dict path: S11={s11:.6f} vs RF/area={sig_rf:.6f}"


def test_two_materials_per_element_stress():
    m = Model("TM", dim=2)
    p = m.Part("P", dim=2)
    # two quads stacked in y: bottom [0,10]x[0,1] (E1), top [0,10]x[1,2] (E2)
    coords = [[0., 0.], [10., 0.], [10., 1.], [0., 1.], [10., 2.], [0., 2.]]
    for i, c in enumerate(coords, 1):
        p.add_node(i, c)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    p.add_element(2, "CPE4", [4, 3, 5, 6])
    p.create_set("A1", elements=[1])
    p.create_set("A2", elements=[2])
    p.SectionAssignment(region="A1", sectionName="S1")
    p.SectionAssignment(region="A2", sectionName="S2")
    E1, E2, nu = 4000.0, 210000.0, 0.3
    m.Material("M1").Elastic(E=E1, nu=nu)
    m.Material("M2").Elastic(E=E2, nu=nu)
    m.SolidSection("S1", material="M1", thickness=1.0)
    m.SolidSection("S2", material="M2", thickness=1.0)
    p.create_set("L", nodes=[1, 4, 6])
    p.create_set("R", nodes=[2, 3, 5])
    p.create_set("N1", nodes=[1])
    m.root_assembly.Instance("I", p)
    s = m.Step("s", time_period=1.0, dt_init=1.0)
    m.DisplacementBC("a", createStepName="s", region="I.L", u1=0.0)
    m.DisplacementBC("b", createStepName="s", region="I.N1", u2=0.0)
    m.DisplacementBC("c", createStepName="s", region="I.R", u1=0.001)
    s.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    sol, sys = m.create_solver2d("s")
    odb = sol.solve_with_odb(step=s, sys=sys, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    sdat = f["S"].data
    s1, s2 = float(sdat[0, 0]), float(sdat[1, 0])
    # parallel arrangement, same strain -> stress ratio = E ratio
    assert abs(s1 / max(abs(s2), 1e-12) - E1 / E2) / (E1 / E2) < 0.05, \
        f"S1={s1:.4f} S2={s2:.4f} ratio should be E1/E2={E1/E2:.4f}"


def test_neohookean_cpe4h_simple_shear():
    m = Model("NH", dim=2)
    p = m.Part("P", dim=2)
    for i, c in enumerate([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], 1):
        p.add_node(i, c)
    p.add_element(1, "CPE4H", [1, 2, 3, 4])
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    C10, D1 = 0.5, 0.002
    mu = 2.0 * C10
    m.Material("M").Hyperelastic(model="NEO_HOOKEAN", table=((C10, D1),))
    m.SolidSection("S", material="M", thickness=1.0)
    p.create_set("B", nodes=[1, 2])
    p.create_set("T", nodes=[3, 4])
    m.root_assembly.Instance("I", p)
    s = m.Step("s", time_period=1.0, dt_init=0.1)
    try:
        s.nlgeom = True
    except Exception:
        pass
    m.DisplacementBC("bot", createStepName="s", region="I.B", u1=0.0, u2=0.0)
    gamma = 0.1
    m.DisplacementBC("top", createStepName="s", region="I.T", u1=gamma * 1.0, u2=0.0)
    s.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    sol, sys = m.create_solver2d("s")
    assert bool(getattr(sol, "nlgeom", True)) is True
    odb = sol.solve_with_odb(step=s, sys=sys, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    s12 = float(f["S"].data[0, 3])
    exact = mu * gamma
    assert abs(s12 - exact) / exact < 0.05, f"CPE4H NH shear: S12={s12:.6f} vs mu*g={exact:.6f}"


def test_j2_yield_and_unload_matches_reaction():
    from dispsolver.mesh2d.mesh2d import Mesh2D
    from dispsolver.solver2d.dynamic2d import DynamicSolver2D
    from dispsolver.material3d.numba_materials import MAT_J2_PLASTICITY
    E, nu, sy0, H = 200000.0, 0.3, 250.0, 1000.0
    mesh = Mesh2D()
    mesh.add_node(1, 0.0, 0.0)
    mesh.add_node(2, 10.0, 0.0)
    mesh.add_node(3, 10.0, 2.0)
    mesh.add_node(4, 0.0, 2.0)
    mesh.add_element(1, [1, 2, 3, 4], "CPE4", pid=0)
    mats = {0: {"mat_type": MAT_J2_PLASTICITY, "E": E, "nu": nu,
                "yield_stress": sy0, "hardening_modulus": H}}
    solver = DynamicSolver2D(mesh, materials=mats, nlgeom=False)
    solver.fix_dof(1, 0, 0.0)
    solver.fix_dof(4, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    # load to 1% in 10 steps then unload to 0.5% in 5 steps
    targets = [0.01 * (i + 1) for i in range(10)] + [0.1 - 0.01 * (i + 1) for i in range(5)]
    peak = None
    for ux in targets:
        solver.fixed_dofs[solver.dof_map.global_dof(1, 1)] = ux  # node 2 ux
        solver.fixed_dofs[solver.dof_map.global_dof(2, 1)] = ux  # node 3 ux
        conv, _ = solver.solve_step(dt=0.1)
        assert conv
        if abs(ux - 0.1) < 1e-12:
            res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
            rf = solver.f_int[solver.dof_map.global_dof(1, 1)] + solver.f_int[solver.dof_map.global_dof(2, 1)]
            # solver sign convention: tensile S11 has the same sign as summed f_int
            s11 = float(res["S"].data[0, 0])
            peak = (s11, float(rf) / 2.0)
            assert abs(s11 - float(rf) / 2.0) / max(abs(float(rf)) / 2.0, 1e-9) < 0.05, \
                f"J2 peak: S11={s11:.3f} vs RF/area={float(rf)/2.0:.3f}"
    res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    rf = solver.f_int[solver.dof_map.global_dof(1, 1)] + solver.f_int[solver.dof_map.global_dof(2, 1)]
    s11 = float(res["S"].data[0, 0])
    assert abs(s11 - float(rf) / 2.0) / max(abs(float(rf)) / 2.0, 1e-9) < 0.05, \
        f"J2 unload: S11={s11:.3f} vs RF/area={float(rf)/2.0:.3f}"
    assert peak is not None and peak[0] > sy0, f"must have yielded: peak S11={peak}"


def _uniaxial_strain_dict(etype, node_xy, conn, E=4000.0, nu=0.3, eps=1e-4):
    from dispsolver.mesh2d.mesh2d import Mesh2D
    from dispsolver.solver2d.dynamic2d import DynamicSolver2D
    mesh = Mesh2D()
    for i, (x, y) in enumerate(node_xy, 1):
        mesh.add_node(i, float(x), float(y))
    mesh.add_element(1, conn, etype, pid=1)
    solver = DynamicSolver2D(mesh, materials={1: {"E": E, "nu": nu}}, nlgeom=False)
    for i, (x, y) in enumerate(node_xy):
        solver.fixed_dofs[solver.dof_map.global_dof(i, 2)] = 0.0  # uy = 0 everywhere
        solver.fixed_dofs[solver.dof_map.global_dof(i, 1)] = eps * x  # ux = eps*x
    conv, _ = solver.solve_step(dt=1.0)
    assert conv
    res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    return solver, float(res["S"].data[0, 0])


def test_non_quad_topologies_use_real_shape_gradients():
    # uniaxial strain (ux=eps*x, uy=0): uniform eps_xx, exact S11 = C11*eps.
    E, nu, eps = 4000.0, 0.3, 1e-4
    c11 = E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    exact = c11 * eps
    # CPE3: right triangle; left edge (nodes 1,3) height 2
    _, s = _uniaxial_strain_dict("CPE3", [(0., 0.), (10., 0.), (0., 2.)], [1, 2, 3])
    assert abs(s - exact) / exact < 0.02, f"CPE3 S11={s:.6f} vs {exact:.6f}"
    # CPE6: same triangle with edge mids [m12, m23, m31]
    _, s = _uniaxial_strain_dict("CPE6", [(0., 0.), (10., 0.), (0., 2.), (5., 0.), (5., 1.), (0., 1.)],
                                 [1, 2, 3, 4, 5, 6])
    assert abs(s - exact) / exact < 0.02, f"CPE6 S11={s:.6f} vs {exact:.6f}"
    # CPE8: 10x2 quad with serendipity mids [b, r, t, l]
    _, s = _uniaxial_strain_dict("CPE8",
                                 [(0., 0.), (10., 0.), (10., 2.), (0., 2.),
                                  (5., 0.), (10., 1.), (5., 2.), (0., 1.)],
                                 [1, 2, 3, 4, 5, 6, 7, 8])
    assert abs(s - exact) / exact < 0.02, f"CPE8 S11={s:.6f} vs {exact:.6f}"


def test_large_rigid_rotation_rotates_cauchy():
    # tension along x with E != 1000, then rotate mesh+displacement by 90 deg;
    # recovery must return the rotated Cauchy tensor with the right magnitude.
    E, nu = 4000.0, 0.3
    sol, odb, sig_rf, s11, s22 = _tension_model(E, nu)
    u = sol.dof_map.gather_translational(sol.u).reshape(-1, 2)
    X = sol.mesh.nodes_array()[:, :2]
    th = np.pi / 2.0
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Xr = (R @ X.T).T
    xr = (R @ (X + u).T).T
    ur = xr - Xr
    from dispsolver.mesh2d.mesh2d import Mesh2D
    from dispsolver.solver2d.dynamic2d import DynamicSolver2D
    mesh2 = Mesh2D()
    for i, c in enumerate(Xr, 1):
        mesh2.add_node(i, float(c[0]), float(c[1]))
    mesh2.add_element(1, [1, 2, 3, 4], "CPE4", pid=1)
    sol2 = DynamicSolver2D(mesh2, materials={1: {"E": E, "nu": nu}}, nlgeom=True)
    uvec = np.zeros(sol2.num_dofs)
    tru = sol2.dof_map.transl_dofs
    for i in range(len(Xr)):
        uvec[tru[i, 0]] = ur[i, 0]
        uvec[tru[i, 1]] = ur[i, 1]
    sol2.u = uvec
    res = recover_2d_fields(sol2, ["S"], FieldPosition.CENTROID)
    s = res["S"].data[0]
    # original uniaxial S ~ [s11, ~0, s33, 0]; after +90deg: S11<->S22 swap,
    # and the magnitude must equal the reaction stress (catches E=1000 fallback).
    assert abs(s[1] - sig_rf) / max(abs(sig_rf), 1e-12) < 0.05, f"rotated S22={s[1]:.4f} vs RF/area={sig_rf:.4f}"
    assert abs(s[0]) / max(abs(sig_rf), 1e-12) < 0.05, f"rotated S11 should be ~0, got {s[0]:.4f}"
