"""RED (A13-1): *INITIAL CONDITIONS, TYPE=STRESS must appear in the S output.

- Zero-deformation first increment: S == s0 exactly (material stress 0).
- Deformed: S must match the force-based mean Cauchy stress, which INCLUDES
  the initial-stress force term (std order, carried with the element frame).
- NLGEOM YES + rigid rotation: s0 rotates with the element, S = R s0 R^T.
- Derived quantities (MISES, PRESS, nodal average) inherit S.
3D: C3D8R ("added") and C3D8H ("native").  2D: CPE4 ("added").
"""
import numpy as np
import pytest

from dispsolver.model import Model
from dispsolver.output import FieldPosition
from dispsolver.output.recovery3d import recover_3d_fields
from dispsolver.output.recovery2d import recover_2d_fields

X3 = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
               [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
S0_SHEAR = [0., 0., 0., 5., 0., 0.]   # Abaqus order: S12=5

_a = np.radians(40.)
R40 = np.array([[np.cos(_a), -np.sin(_a), 0.],
                [np.sin(_a), np.cos(_a), 0.], [0., 0., 1.]])


def _run3d(et, nl, e, s0=None, rot=False):
    m = Model("T", dim=3)
    p = m.Part("P", dim=3)
    for i, c in enumerate(X3, 1):
        p.add_node(i, list(c))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, 9)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    M = m.Material("M")
    M.Elastic(E=4000., nu=.3)
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    st = m.Step("s", time_period=1.0, dt_init=1.0, nlgeom=nl)
    u = np.zeros((8, 3))
    if e:
        u = X3 @ (e * np.array([[1., .3, .7], [.1, -.3, .2], [.1, .3, -.4]])).T
    if rot:
        u = (X3 + u) @ R40.T - X3
    for i in range(8):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i+1}",
                         u1=float(u[i, 0]), u2=float(u[i, 1]), u3=float(u[i, 2]))
    if s0 is not None:
        m.PredefinedField("s0", "STRESS", "I.A", list(s0))
    st.FieldOutputRequest(name="F", variables=["S", "MISES", "PRESS", "RF"],
                          frequency=1, position="CENTROID")
    sol, sy = m.create_solver("s")
    odb = sol.solve_with_odb(step=st, sys=sy, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    rf = np.asarray(f["RF"].data)[:, :3]
    x = X3 + (u if nl else 0)
    vol = 1.0
    if nl:
        vol = abs(float(np.linalg.det(np.eye(3) + e * np.array([[1., .3, .7], [.1, -.3, .2], [.1, .3, -.4]]))))
    v = rf.T @ x / vol
    v = (v + v.T) / 2
    ref = np.array([v[0, 0], v[1, 1], v[2, 2], v[0, 1], v[0, 2], v[1, 2]])
    out = np.asarray(f["S"].data)[0][:6]
    res = recover_3d_fields(sol, ["S", "MISES", "PRESS"], FieldPosition.CENTROID)
    return sol, ref, out, res


@pytest.mark.parametrize("et", ["C3D8R", "C3D8H"])
def test_3d_initial_stress_zero_deformation(et):
    sol, ref, out, res = _run3d(et, nl=False, e=0.0, s0=S0_SHEAR)
    assert np.allclose(out, [0, 0, 0, 5., 0, 0], atol=1e-9), \
        f"zero deformation: S must equal s0, got {out}"


@pytest.mark.parametrize("et", ["C3D8R", "C3D8H"])
def test_3d_initial_stress_deformed_matches_force(et):
    sol, ref, out, res = _run3d(et, nl=False, e=1e-3, s0=S0_SHEAR)
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.03, f"{et}: diff={r:.2%} force={np.round(ref, 4)} out={np.round(out, 4)}"


def test_3d_initial_stress_rotated_nlgeom():
    sol, ref, out, res = _run3d("C3D8R", nl=True, e=0.0, s0=S0_SHEAR, rot=True)
    # rigid rotation: material stress 0, s0 carried with the element
    s0_t = np.array([[0., 5., 0.], [5., 0., 0.], [0., 0., 0.]])
    want = R40 @ s0_t @ R40.T
    want6 = np.array([want[0, 0], want[1, 1], want[2, 2], want[0, 1], want[0, 2], want[1, 2]])
    r = np.linalg.norm(want6 - out) / max(np.linalg.norm(want6), 1e-30)
    assert r < 0.03, f"rotated s0: diff={r:.2%} want={np.round(want6, 4)} out={np.round(out, 4)}"
    r2 = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r2 < 0.03, f"rotated s0 force-based: diff={r2:.2%}"


def test_3d_initial_stress_derived_mises():
    # pure shear s0=5: MISES = sqrt(3)*5
    sol, ref, out, res = _run3d("C3D8R", nl=False, e=0.0, s0=S0_SHEAR)
    assert abs(float(res["MISES"].data[0]) - np.sqrt(3.0) * 5.0) < 1e-9, \
        f"MISES={res['MISES'].data[0]} want {np.sqrt(3.0) * 5.0}"
    assert abs(float(res["PRESS"].data[0])) < 1e-9


X2 = np.array([[0., 0.], [2., 0.], [2., 1.], [0., 1.]])


def _run2d(et, nl, e, s0=None):
    m = Model("T", dim=2)
    p = m.Part("P", dim=2)
    for i, c in enumerate(X2, 1):
        p.add_node(i, list(c))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, 5)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    M = m.Material("M")
    M.Elastic(E=4000., nu=.3)
    m.SolidSection("S", material="M", thickness=1.0)
    m.root_assembly.Instance("I", p)
    st = m.Step("s", time_period=1.0, dt_init=1.0, nlgeom=nl)
    u = np.zeros((4, 2))
    if e:
        u = X2 @ (e * np.array([[1., .5], [.2, -.3]])).T
    if nl:
        a = np.radians(40.)
        R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        u = (X2 + u) @ R2.T - X2
    for i in range(4):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i+1}",
                         u1=float(u[i, 0]), u2=float(u[i, 1]))
    if s0 is not None:
        m.PredefinedField("s0", "STRESS", "I.A", list(s0))
    st.FieldOutputRequest(name="F", variables=["S", "RF"], frequency=1, position="CENTROID")
    sol, sy = m.create_solver("s")
    odb = sol.solve_with_odb(step=st, sys=sy, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    rf = np.asarray(f["RF"].data)[:, :2]
    x = X2 + (u if nl else 0)
    vol = 2.0 * (1.0 + (e * (-0.3) if e else 0.0)) if nl else 2.0
    v = rf.T @ x / vol
    ref = np.array([v[0, 0], v[1, 1], 0.0, v[0, 1]])
    out = np.asarray(f["S"].data)[0][:4]
    return sol, ref, out


def test_2d_initial_stress_zero_deformation():
    sol, ref, out = _run2d("CPE4", nl=False, e=0.0, s0=[0., 0., 0., 5.])
    assert np.allclose(out, [0, 0, 0, 5.], atol=1e-9), f"S must equal s0, got {out}"


def test_2d_initial_stress_deformed_matches_force():
    sol, ref, out = _run2d("CPE4", nl=False, e=1e-3, s0=[0., 0., 0., 5.])
    # in-plane components only: the 2D force cannot see S33 (plane strain)
    r = np.linalg.norm(ref[[0, 1, 3]] - out[[0, 1, 3]]) / max(np.linalg.norm(ref[[0, 1, 3]]), 1e-30)
    assert r < 0.03, f"2D: diff={r:.2%} force={np.round(ref, 4)} out={np.round(out, 4)}"


def test_2d_initial_stress_rotated_nlgeom():
    # rigid rotation 40 deg, s0 carried with the element
    sol, ref, out = _run2d("CPE4", nl=True, e=0.0, s0=[0., 0., 0., 5.])
    a = np.radians(40.)
    R2 = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    s0_t = np.array([[0., 5.], [5., 0.]])
    w = R2 @ s0_t @ R2.T
    want = np.array([w[0, 0], w[1, 1], 0.0, w[0, 1]])
    r = np.linalg.norm(want - out) / max(np.linalg.norm(want), 1e-30)
    assert r < 0.03, f"2D rotated s0: diff={r:.2%} want={np.round(want, 4)} out={np.round(out, 4)}"
