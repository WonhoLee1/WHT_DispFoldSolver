"""Output S/E of C3D8I and CPE4IH against references that do not use the output code.

S: the volume average of the stress the element assembled, taken from the nodal reactions,
sum f_a (x) x_a / v (the enhanced modes are included).  E: the average displacement gradient from the
boundary values (the enhanced strain integrates to zero).
One element, every nodal displacement prescribed, tension plus bending.
"""
import numpy as np
import pytest

from dispsolver.model import Model
from dispsolver.output import FieldPosition
from dispsolver.output.recovery2d import recover_2d_fields
from dispsolver.output.recovery3d import recover_3d_fields

QUADS = {"rect": [[0, 0], [2, 0], [2, 1], [0, 1]],
         "isosceles": [[0, 0], [2, 0], [1.65, 1], [0.35, 1]],     # symmetric: no element frame rotation
         "skewed": [[0, 0], [2, 0], [1.6, 1], [0.3, 1]]}
E0, NU = 4000.0, 0.3


def _field(q, e):
    x, y = q[:, 0], q[:, 1]
    return np.column_stack([(x - 1.0) * e * (-0.225 + 0.9 * y), e * 0.045 * (1.0 - 2.0 * y)])


def _solve(et, shape, plastic, nlgeom, e, angle=0.0, viscous=False):
    """One element with every node prescribed. Returns (solver, output S, output E, X, u, reactions)."""
    dim = 3 if et.startswith("C3D") else 2
    q = np.array(QUADS[shape], dtype=float)
    X = q if dim == 2 else np.array([[*p, z] for z in (0.0, 1.0) for p in q])
    uq = _field(q, e)
    u = uq if dim == 2 else np.array([[*v, 0.0] for _ in (0, 1) for v in uq])
    c, s = np.cos(angle), np.sin(angle)
    Q = np.eye(dim)
    Q[:2, :2] = [[c, -s], [s, c]]
    u = (X + u) @ Q.T - X                                        # rigid rotation on top of the deformation

    m = Model("T", dim=dim)
    p = m.Part("P", dim=dim)
    for i, co in enumerate(X, 1):
        p.add_node(i, list(co))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, len(X) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=E0, nu=NU)
    if plastic:
        mat.Plastic(table=[(40.0, 0.0)])
    if viscous:
        mat.Viscoelastic(table=((0.5, 0.0, 0.25),))             # relaxes during the step
    if dim == 3:
        m.SolidSection("S", material="M")
    else:
        m.SolidSection("S", material="M", thickness=1.0)
    m.root_assembly.Instance("I", p)
    step = m.Step("s1", time_period=1.0, dt_init=0.25, nlgeom=nlgeom)
    for i in range(len(X)):
        kw = dict(u1=float(u[i, 0]), u2=float(u[i, 1]))
        if dim == 3:
            kw["u3"] = float(u[i, 2])
        m.DisplacementBC(f"b{i}", createStepName="s1", region=f"I.N{i + 1}", **kw)
    step.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    solver, system = (m.create_solver2d if dim == 2 else m.create_solver)("s1")
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    last = odb.steps["s1"].frames[-1]
    assert last.frameValue == pytest.approx(1.0), "the step did not finish"
    rec = (recover_2d_fields if dim == 2 else recover_3d_fields)(solver, ["S", "E"], FieldPosition.CENTROID)
    rf = np.asarray(last.fieldOutputs["RF"].data)[:, :dim]
    return solver, np.asarray(rec["S"].data)[0], np.asarray(rec["E"].data)[0], X, u, rf


def _area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _average_stress(X, u, rf, current):
    """sum f_a (x) x_a / v, in-plane part [S11, S22, S12]. current: finite-strain kernel."""
    x = X + u if current else X
    v = rf.T @ x / (_area(x[:4, :2]) * 1.0)                      # thickness 1
    return np.array([v[0, 0], v[1, 1], 0.5 * (v[0, 1] + v[1, 0])])


def _average_strain(shape, e):
    """(1/A) boundary integral of sym(u (x) n): [E11, E22, 2 E12] of the small-strain average."""
    q = np.array(QUADS[shape], dtype=float)
    u = _field(q, e)
    G = np.zeros((2, 2))
    for a in range(4):
        b = (a + 1) % 4
        edge = q[b] - q[a]
        G += np.outer(0.5 * (u[a] + u[b]), [edge[1], -edge[0]])   # outward normal times length
    G /= _area(q)
    return np.array([G[0, 0], G[1, 1], G[0, 1] + G[1, 0]])


# (element, shape, plastic, nlgeom, reference uses current coordinates)
CASES = [(et, shape, plastic, nl, et == "C3D8I" and plastic)     # C3D8I + J2 runs the total-Lagrangian kernel
         for et in ("C3D8I", "CPE4IH")
         for plastic in (False, True)
         for nl in (False, True)
         for shape in ("rect", "isosceles" if nl else "skewed")]


@pytest.mark.parametrize("et,shape,plastic,nlgeom,current", CASES)
def test_output_stress_is_the_average_the_element_assembled(et, shape, plastic, nlgeom, current):
    _, S, E, X, u, rf = _solve(et, shape, plastic, nlgeom, 0.03)
    ref = _average_stress(X, u, rf, current)
    np.testing.assert_allclose(S[[0, 1, 3]], ref, rtol=0, atol=1e-7 * np.abs(ref).max())
    if not current:                                              # small-strain kernel: E is its strain
        np.testing.assert_allclose(E[[0, 1, 3]], _average_strain(shape, 0.03), rtol=0, atol=1e-12)


@pytest.mark.parametrize("et", ["C3D8I", "CPE4IH"])
def test_output_rotates_with_the_element(et):
    """Co-rotational kernels: a rigid rotation on top of the deformation turns S by R S R^T and leaves E."""
    angle = 0.5
    _, S0, E_0, *_ = _solve(et, "rect", False, True, 0.01)
    _, S1, E_1, *_ = _solve(et, "rect", False, True, 0.01, angle=angle)
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    T0 = np.array([[S0[0], S0[3]], [S0[3], S0[1]]])
    T1 = R @ T0 @ R.T
    np.testing.assert_allclose(S1[[0, 1, 3]], [T1[0, 0], T1[1, 1], T1[0, 1]], rtol=0, atol=1e-7 * np.abs(T0).max())
    np.testing.assert_allclose(E_1, E_0, rtol=0, atol=1e-10)


@pytest.mark.parametrize("et,nlgeom", [("C3D8I", False), ("C3D8I", True), ("CPE4IH", False), ("CPE4IH", True)])
def test_output_does_not_change_the_converged_state(et, nlgeom):
    """The output evaluates on copies: the state variables stay bit for bit, and a second call agrees."""
    solver, S, *_ = _solve(et, "rect", True, nlgeom, 0.03)
    before = np.array(solver.elem_sdvs, copy=True)
    assert np.abs(before).max() > 0.0
    recover = recover_3d_fields if et == "C3D8I" else recover_2d_fields
    again = np.asarray(recover(solver, ["S"], FieldPosition.CENTROID)["S"].data)[0]
    np.testing.assert_array_equal(solver.elem_sdvs, before)
    np.testing.assert_array_equal(again, S)


@pytest.mark.parametrize("et,nlgeom", [("C3D8I", False), ("C3D8I", True), ("CPE4IH", False), ("CPE4IH", True)])
def test_output_stress_with_a_time_dependent_material(et, nlgeom):
    """Prony relaxation: the output evaluates the converged state with dt=0 and must give the relaxed stress."""
    shape = "isosceles" if nlgeom else "skewed"
    solver, S, E, X, u, rf = _solve(et, shape, False, nlgeom, 0.03, viscous=True)
    current = et == "C3D8I"                                      # C3D8I runs the total-Lagrangian kernel
    ref = _average_stress(X, u, rf, current)
    np.testing.assert_allclose(S[[0, 1, 3]], ref, rtol=0, atol=1e-7 * np.abs(ref).max())
    elastic = _solve(et, shape, False, nlgeom, 0.03)[1]
    assert np.abs(S - elastic).max() > 0.1 * np.abs(elastic).max()      # it did relax
