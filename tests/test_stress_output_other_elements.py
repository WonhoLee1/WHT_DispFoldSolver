"""Output S of C3D8_FBAR, CPE6, CPE6M, CPE8, CPE8R, CAX4, CAX8, CAX8R with plasticity and a non-uniform strain.

The reference does not use the output code: the volume average of the assembled stress from the nodal
reactions, sum f_a (x) x_a / v.  Axisymmetric: sum f_z z = int Szz dV, sum f_r r = int (Srr + Stt) dV,
sum f_z r = int Srz dV (reactions and dV both include 2 pi).
"""
import numpy as np
import pytest

from dispsolver.model import Model
from dispsolver.output import FieldPosition
from dispsolver.output.recovery2d import recover_2d_fields
from dispsolver.output.recovery3d import recover_3d_fields
from tests.test_element_material_guards import HEX, HEX20, QUAD, QUAD8, TET10, TRI6, WEDGE

E_STRAIN = 0.03
ELEMENTS = {"C3D8_FBAR": HEX, "CPE6": TRI6, "CPE6M": TRI6, "CPE8": QUAD8, "CPE8R": QUAD8,
            "CAX4": QUAD + [1.0, 0.0], "CAX8": QUAD8 + [1.0, 0.0], "CAX8R": QUAD8 + [1.0, 0.0]}
PLANE_AND_HEX = [e for e in ELEMENTS if not e.startswith("CAX")]


def _solve(et, nlgeom, angle=0.0, plastic=True):
    """One element, every node prescribed: tension plus bending, then an optional rigid rotation."""
    X = np.array(ELEMENTS[et], dtype=float)
    dim = X.shape[1]
    c_, L = X - X.mean(axis=0), np.ptp(X, axis=0)
    u = np.zeros_like(X)
    u[:, 0] = E_STRAIN * c_[:, 0] * (0.5 + 2.0 * c_[:, 1] / L[1])
    u[:, 1] = -E_STRAIN * 0.2 * c_[:, 1]
    if et.startswith("CAX"):
        u[:, 0] = E_STRAIN * X[:, 0] * (0.2 + c_[:, 1] / L[1])     # radial: hoop strain u_r / r
        u[:, 1] = E_STRAIN * c_[:, 1] * (0.6 + 0.5 * c_[:, 0] / L[0])
    Q = np.eye(dim)
    Q[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    u = (X + u) @ Q.T - X

    m = Model("T", dim=dim)
    p = m.Part("P", dim=dim)
    for i, x in enumerate(X, 1):
        p.add_node(i, list(x))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, len(X) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(E=4000.0, nu=0.3)
    if plastic:
        mat.Plastic(table=[(40.0, 0.0)])
    m.SolidSection("S", material="M", thickness=1.0)
    m.root_assembly.Instance("I", p)
    step = m.Step("s", time_period=1.0, dt_init=0.25, nlgeom=nlgeom)
    for i, v in enumerate(u, 1):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         **{f"u{d + 1}": float(v[d]) for d in range(dim)})
    step.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    solver, system = getattr(m, f"create_solver{dim}d")("s")
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    last = odb.steps["s"].frames[-1]
    assert last.frameValue == pytest.approx(1.0), "the step did not finish"
    recover = recover_3d_fields if dim == 3 else recover_2d_fields
    S = np.asarray(recover(solver, ["S"], FieldPosition.CENTROID)["S"].data)[0]
    return solver, S, X, u, np.asarray(last.fieldOutputs["RF"].data)[:, :dim]


def _area(x):
    c = x[:3] if len(x) == 6 else x[:4]
    return 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], -1)) - np.dot(c[:, 1], np.roll(c[:, 0], -1)))


@pytest.mark.parametrize("et", PLANE_AND_HEX)
def test_output_stress_is_the_average_the_element_assembled(et):
    _, S, X, u, rf = _solve(et, False)
    if et == "C3D8_FBAR":                                    # total-Lagrangian kernel: current coordinates
        x = X + u
        volume = _area(x[:4, :2])                            # prism of height 1
    else:
        x, volume = X, _area(X)
    v = rf.T @ x / volume
    ref = np.array([v[0, 0], v[1, 1], 0.5 * (v[0, 1] + v[1, 0])])
    np.testing.assert_allclose(S[[0, 1, 3]], ref, rtol=0, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("et", [e for e in ELEMENTS if e.startswith("CAX")])
def test_output_stress_of_axisymmetric_elements(et):
    _, S, X, _, rf = _solve(et, False)
    r, z = X[:, 0], X[:, 1]
    volume = np.pi * (r.max() ** 2 - r.min() ** 2) * (z.max() - z.min())
    ref = np.array([rf[:, 0] @ r, rf[:, 1] @ z, rf[:, 1] @ r]) / volume
    got = np.array([S[0] + S[2], S[1], S[3]])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("et", ["CPE6", "CPE6M", "CPE8", "CPE8R"])
def test_output_rotates_with_the_co_rotated_element(et):
    """NLGEOM=YES: a rigid rotation on top of the deformation turns S by R S R^T.

    Elastic, because the displacements are ramped linearly: the path to the rotated state is not a rigid
    rotation, so a plastic solution would differ.
    """
    angle = 0.5
    S0 = _solve(et, True, plastic=False)[1]
    S1 = _solve(et, True, angle=angle, plastic=False)[1]
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    T1 = R @ np.array([[S0[0], S0[3]], [S0[3], S0[1]]]) @ R.T
    tol = 1e-6 * np.abs(S0).max()
    np.testing.assert_allclose(S1[[0, 1, 3]], [T1[0, 0], T1[1, 1], T1[0, 1]], rtol=0, atol=tol)
    np.testing.assert_allclose(S1[2], S0[2], rtol=0, atol=tol)


@pytest.mark.parametrize("et", ["CPE8", "CPE8R"])
def test_co_rotated_plastic_output_is_the_stress_of_the_nodal_forces(et):
    """NLGEOM=YES with a rotation: this field gives a rectangle exactly that frame rotation, and the
    element's local forces then balance on the rotated reference shape R X."""
    angle = 0.5
    _, S, X, _, rf = _solve(et, True, angle=angle)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    v = rf.T @ (X @ R.T) / _area(X)
    ref = np.array([v[0, 0], v[1, 1], 0.5 * (v[0, 1] + v[1, 0])])
    np.testing.assert_allclose(S[[0, 1, 3]], ref, rtol=0, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("et", ["CPE8", "CPE8R"])
def test_nlgeom_output_without_rotation_is_the_small_strain_output(et):
    """This field gives a rectangle no frame rotation, so NLGEOM=YES and NO evaluate the same element."""
    S0 = _solve(et, False)[1]
    np.testing.assert_allclose(_solve(et, True)[1], S0, rtol=0, atol=1e-6 * np.abs(S0).max())


@pytest.mark.parametrize("et", list(ELEMENTS))
def test_output_does_not_change_the_converged_state(et):
    solver, S, *_ = _solve(et, False)
    before = np.array(solver.elem_sdvs, copy=True)
    assert np.abs(before).max() > 0.0
    recover = recover_3d_fields if et.startswith("C3D") else recover_2d_fields
    again = np.asarray(recover(solver, ["S"], FieldPosition.CENTROID)["S"].data)[0]
    np.testing.assert_array_equal(solver.elem_sdvs, before)
    np.testing.assert_array_equal(again, S)


def _kabsch(X, x):
    U, _, Vt = np.linalg.svd((x - x.mean(axis=0)).T @ (X - X.mean(axis=0)))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def _solve_solid(et, X, u, nlgeom):
    """Elastic 3D element with every node prescribed: (S [11,22,33,12,13,23] as a tensor)."""
    m = Model("T", dim=3)
    p = m.Part("P", dim=3)
    for i, x in enumerate(X, 1):
        p.add_node(i, list(x))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, len(X) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    m.Material("M").Elastic(E=4000.0, nu=0.3)
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    step = m.Step("s", time_period=1.0, dt_init=0.25, nlgeom=nlgeom)
    for i, v in enumerate(u, 1):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}", u1=float(v[0]), u2=float(v[1]), u3=float(v[2]))
    step.FieldOutputRequest(name="F", variables=["S"], frequency=1, position="CENTROID")
    solver, system = m.create_solver3d("s")
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    assert odb.steps["s"].frames[-1].frameValue == pytest.approx(1.0)
    s = np.asarray(recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)["S"].data)[0]
    return np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])


@pytest.mark.parametrize("et, X", [("C3D10", TET10), ("C3D10M", TET10), ("C3D6", WEDGE),
                                   ("C3D20", HEX20), ("C3D20R", HEX20)], ids=lambda v: v if isinstance(v, str) else "")
def test_co_rotated_solid_output_integrates_over_the_reference_volume(et, X):
    """NLGEOM=YES of a small-strain kernel: S = R S_small(u_local) R^T, R the element (Kabsch) rotation.

    The reference solves the local displacements with NLGEOM=NO and rotates the result.
    """
    X = np.asarray(X, float)
    c_, L = X - X.mean(axis=0), np.ptp(X, axis=0)
    u = np.zeros_like(X)
    u[:, 0] = E_STRAIN * c_[:, 0] * (0.5 + 2.0 * c_[:, 1] / L[1])
    u[:, 1] = -E_STRAIN * 0.2 * c_[:, 1]
    u[:, 2] = E_STRAIN * c_[:, 2] * c_[:, 1] / L[1]            # strain varies over a wedge too
    x = X + u
    R = _kabsch(X, x)
    u_local = (x - x.mean(axis=0)) @ R - c_
    ref = R @ _solve_solid(et, X, u_local, False) @ R.T
    got = _solve_solid(et, X, u, True)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6 * np.abs(ref).max())
