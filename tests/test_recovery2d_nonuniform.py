"""RED (part 2): non-uniform strain must use per-GP strain + per-GP converged SDV.

Reference (t12): element mean Cauchy stress from nodal forces,
    mean = (1/v) sum_a f_a (x) x_a   (v, x deformed iff NLGEOM, else reference).
Single quad 2x1 with chk_rec tens+bend field, all nodes prescribed (so f_int
is the reaction everywhere). Materials: linear elastic and J2 (load + unload).
Elements: CPE4, CPE4I, CPE4R, CPE4H x NLGEOM NO/YES.
Plus one multi-element non-uniform bending case (2-quad cantilever, shear
force equilibrium V/A per element, elastic and J2).
"""
import numpy as np
import pytest

from dispsolver.mesh2d.mesh2d import Mesh2D
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.material3d.numba_materials import MAT_J2_PLASTICITY
from dispsolver.output import FieldPosition
from dispsolver.output.recovery2d import recover_2d_fields

X1 = np.array([[0., 0.], [2., 0.], [2., 1.], [0., 1.]])


def tens_bend_field(X, e):
    c = X.mean(0)
    d = X - c
    return np.c_[0.5 * e * d[:, 0] + 2 * e * d[:, 0] * d[:, 1], -e * 0.2 * d[:, 1]]


def solve_all_prescribed(et, nlgeom, mat, e, steps=4, unload_to=None):
    mesh = Mesh2D()
    for i, (x, y) in enumerate(X1, 1):
        mesh.add_node(i, float(x), float(y))
    mesh.add_element(1, [1, 2, 3, 4], et, pid=1)
    solver = DynamicSolver2D(mesh, materials={1: mat}, nlgeom=nlgeom)
    traj = [e * (i + 1) / steps for i in range(steps)]
    if unload_to is not None:
        down = [e - (e - unload_to) * (i + 1) / steps for i in range(steps)]
        traj = traj + down
    for ee in traj:
        u = tens_bend_field(X1, ee)
        for i in range(4):
            solver.fixed_dofs[solver.dof_map.global_dof(i, 1)] = float(u[i, 0])
            solver.fixed_dofs[solver.dof_map.global_dof(i, 2)] = float(u[i, 1])
        conv, _ = solver.solve_step(dt=0.25)
        assert conv, f"solve failed et={et} nl={nlgeom} e={ee}"
    return solver


def force_mean(solver, nlgeom):
    u = solver.dof_map.gather_translational(solver.u).reshape(-1, 2)
    x = X1 + (u if nlgeom else 0.0)
    a = 0.5 * abs(sum(x[i, 0] * x[(i + 1) % 4, 1] - x[(i + 1) % 4, 0] * x[i, 1]
                      for i in range(4)))
    f = solver.dof_map.gather_translational(solver.f_int).reshape(-1, 2)
    v = f.T @ x / a
    return np.array([v[0, 0], v[1, 1], 0.5 * (v[0, 1] + v[1, 0])])


def check_case(et, nlgeom, mat, e, tol, tag):
    solver = solve_all_prescribed(et, nlgeom, mat, e)
    ref = force_mean(solver, nlgeom)
    res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0][[0, 1, 3]]
    # re-calling recovery on the converged state must not advance plasticity
    res2 = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res2["S"].data)[0][[0, 1, 3]]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"{tag}: recovery not idempotent {out} vs {out2}"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < tol, f"{tag}: diff={r:.2%} ref={np.round(ref, 5)} out={np.round(out, 5)}"
    return ref, out, r


ELASTIC = {"E": 4000.0, "nu": 0.3}
J2 = {"mat_type": MAT_J2_PLASTICITY, "E": 4000.0, "nu": 0.3,
      "yield_stress": 40.0, "hardening_modulus": 400.0}


@pytest.mark.parametrize("et", ["CPE4", "CPE4I", "CPE4R", "CPE4H"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_elastic_tens_bend_small(et, nlgeom):
    check_case(et, nlgeom, ELASTIC, 1e-3, 0.02, f"elastic {et} NL={int(nlgeom)}")


@pytest.mark.parametrize("et", ["CPE4", "CPE4R", "CPE4H"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tens_bend_load(et, nlgeom):
    # 3 % strain: tolerance covers kernel stress-measure housing only
    # (CR-frame/deformed-volume bookkeeping at finite strain); the 20-48 %
    # GP0-history error must be gone.
    check_case(et, nlgeom, J2, 0.03, 0.05, f"J2-load {et} NL={int(nlgeom)}")


def _solve_cpe4i_model_j2(nlgeom, e_load, e_unload=None):
    # CPE4I+EAS+J2 cannot be driven through tens+bend by fixed dict stepping
    # (the element-internal alpha solve stalls from the manual states); the
    # adaptive Model driver gets through. 1-row perfect-plasticity table per
    # t12 (2-row piecewise carries the separate A8 kernel defect).
    from dispsolver.model import Model
    m = Model("T", dim=2)
    p = m.Part("P", dim=2)
    for i, c in enumerate(X1, 1):
        p.add_node(i, list(c))
    p.add_element(1, "CPE4I", [1, 2, 3, 4])
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    M = m.Material("M")
    M.Elastic(E=4000., nu=.3)
    M.Plastic(table=[(40., 0.)])
    m.SolidSection("S", material="M", thickness=1.0)
    for i in range(1, 5):
        p.create_set(f"N{i}", nodes=[i])
    m.root_assembly.Instance("I", p)

    def add_step(name, e):
        s = m.Step(name, time_period=1.0, dt_init=0.25, nlgeom=nlgeom)
        u = tens_bend_field(X1, e)
        for i in range(4):
            m.DisplacementBC(f"b{name}{i}", createStepName=name, region=f"I.N{i+1}",
                             u1=float(u[i, 0]), u2=float(u[i, 1]))
        s.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
        return s

    s1 = add_step("s1", e_load)
    sol, sys = m.create_solver2d("s1")

    def run(step):
        odb = sol.solve_with_odb(step=step, sys=sys, verbose=False)
        # solve_with_odb does not return the solve status: an aborted step leaves its last frame short of the period
        assert odb.steps[step.name].frames[-1].frameValue == pytest.approx(1.0), f"step {step.name} did not finish"
        return odb

    odb = run(s1)
    if e_unload is not None:
        s2 = add_step("s2", e_unload)
        odb = run(s2)
        lname = "s2"
    else:
        lname = "s1"
    return sol, odb, lname


def _force_mean_odb(odb, lname, nlgeom):
    f = odb.steps[lname].frames[-1].fieldOutputs
    rf = np.asarray(f["RF"].data)[:, :2]
    u = np.asarray(f["U"].data)[:, :2] if "U" in f else np.zeros_like(X1)
    x = X1 + (u if nlgeom else 0.0)
    a = 0.5 * abs(sum(x[i, 0] * x[(i + 1) % 4, 1] - x[(i + 1) % 4, 0] * x[i, 1]
                      for i in range(4)))
    v = rf.T @ x / a
    return np.array([v[0, 0], v[1, 1], 0.5 * (v[0, 1] + v[1, 0])]), f


@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tens_bend_load_cpe4i(nlgeom):
    sol, odb, lname = _solve_cpe4i_model_j2(nlgeom, 0.03)
    ref, f = _force_mean_odb(odb, lname, nlgeom)
    out = np.asarray(f["S"].data)[0][[0, 1, 3]]
    res = recover_2d_fields(sol, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res["S"].data)[0][[0, 1, 3]]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"CPE4I J2-load NL={int(nlgeom)}: recovery not idempotent"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.05, f"CPE4I J2-load NL={int(nlgeom)}: diff={r:.2%} " \
        f"ref={np.round(ref, 5)} out={np.round(out, 5)}"


@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tens_bend_unload_cpe4i(nlgeom):
    sol, odb, lname = _solve_cpe4i_model_j2(nlgeom, 0.03, e_unload=0.015)
    ref, f = _force_mean_odb(odb, lname, nlgeom)
    out = np.asarray(f["S"].data)[0][[0, 1, 3]]
    res = recover_2d_fields(sol, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res["S"].data)[0][[0, 1, 3]]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"CPE4I J2-unload NL={int(nlgeom)}: recovery not idempotent"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.05, f"CPE4I J2-unload NL={int(nlgeom)}: diff={r:.2%} " \
        f"ref={np.round(ref, 5)} out={np.round(out, 5)}"


@pytest.mark.parametrize("et", ["CPE4", "CPE4R", "CPE4H"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tens_bend_unload(et, nlgeom):
    solver = solve_all_prescribed(et, nlgeom, J2, 0.03, unload_to=0.015)
    ref = force_mean(solver, nlgeom)
    res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0][[0, 1, 3]]
    res2 = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res2["S"].data)[0][[0, 1, 3]]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"J2-unload {et}: recovery not idempotent"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.05, f"J2-unload {et} NL={int(nlgeom)}: diff={r:.2%} " \
        f"ref={np.round(ref, 5)} out={np.round(out, 5)}"


def cantilever(mat, tip_uy, tag, tol):
    # 2 quads end to end, 20 long, 2 tall; root clamped, tip uy prescribed.
    # Shear force V is constant -> mean S12 of each element = V/A (equilibrium,
    # plasticity-independent). Centroid S11 ~ 0 (neutral axis).
    Xn = np.array([[0., -1.], [10., -1.], [20., -1.],
                   [0., 1.], [10., 1.], [20., 1.]])
    mesh = Mesh2D()
    for i, (x, y) in enumerate(Xn, 1):
        mesh.add_node(i, float(x), float(y))
    mesh.add_element(1, [1, 2, 5, 4], "CPE4", pid=1)
    mesh.add_element(2, [2, 3, 6, 5], "CPE4", pid=1)
    solver = DynamicSolver2D(mesh, materials={1: mat}, nlgeom=False)
    for nid in (1, 4):
        solver.fix_dof(nid, 0, 0.0)
        solver.fix_dof(nid, 1, 0.0)
    for nid in (3, 6):
        solver.fix_dof(nid, 1, tip_uy)
    conv, _ = solver.solve_step(dt=1.0)
    assert conv
    f = solver.dof_map.gather_translational(solver.f_int).reshape(-1, 2)
    V = float(f[2, 1] + f[5, 1])  # tip RFy (rows 2,5 = nodes 3,6)
    res = recover_2d_fields(solver, ["S"], FieldPosition.CENTROID)
    s = np.asarray(res["S"].data)
    for e_idx in range(2):
        assert abs(s[e_idx, 3] - V / 2.0) / max(abs(V / 2.0), 1e-12) < tol, \
            f"{tag} elem{e_idx + 1}: S12={s[e_idx, 3]:.4f} vs V/A={V / 2.0:.4f}"
        fiber = abs(V * 15.0) / (2.0 * 8.0 / 12.0)  # |M*c/I| at elem centroid
        assert abs(s[e_idx, 0]) < 0.05 * fiber, \
            f"{tag} elem{e_idx + 1}: centroid S11={s[e_idx, 0]:.4f} not ~0"


def test_cantilever_elastic():
    cantilever(ELASTIC, -0.1, "cantilever-elastic", 0.03)


def test_cantilever_j2():
    cantilever(J2, -0.3, "cantilever-J2", 0.05)
