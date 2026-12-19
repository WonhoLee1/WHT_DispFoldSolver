"""RED (part 3): 3D stress output for C3D8R/I/H/IH, C3D10/10M, C3D6, C3D20/R.

Mirrors t12's chk_rec3.py: single element, affine field u = X@(eG)^T with all
six strain components distinct (so any 13/23 swap shows), optional +40 deg
rigid rotation, all nodes prescribed. Reference is the force-based mean
Cauchy stress (1/v) sum_a f_a (x) x_a. Materials: linear elastic (e=1e-3,
tol 2 %) and 1-row perfect J2 (e=0.03, tol 5 % -- kernel-frame/deformed-volume
housing only). C3D20/C3D20R J2 and all hyperelastic rows are excluded per
task (kernel does not apply them / A7); C3D10/C3D4 J2 are solver-refused
elastic-only kernels, also excluded.
"""
import numpy as np
import pytest

from dispsolver.model import Model
from dispsolver.output import FieldPosition
from dispsolver.output.recovery3d import recover_3d_fields

H = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
              [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
T = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
W = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)


def _mid(X, edges):
    return np.vstack([X] + [(X[a] + X[b]) / 2 for a, b in edges])


T10 = _mid(T, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])
H20 = _mid(H, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
               (0, 4), (1, 5), (2, 6), (3, 7)])
EL = {"C3D8R": H, "C3D8I": H, "C3D8H": H, "C3D8IH": H,
      "C3D4": T, "C3D10": T10, "C3D10M": T10, "C3D6": W,
      "C3D20": H20, "C3D20R": H20}
G = np.array([[1., .3, .7], [.1, -.3, .2], [.1, .3, -.4]])
_a = np.radians(40)
ROT = np.array([[np.cos(_a), -np.sin(_a), 0], [np.sin(_a), np.cos(_a), 0], [0, 0, 1]])


def run(et, kind, nl, rot):
    X = EL[et]
    e = 1e-3 if kind == "elastic" else 0.03
    u = X @ (e * G).T
    if rot:
        u = (X + u) @ ROT.T - X
    m = Model("T", dim=3)
    p = m.Part("P", dim=3)
    for i, c in enumerate(X, 1):
        p.add_node(i, list(c))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, et, list(range(1, len(X) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    M = m.Material("M")
    M.Elastic(E=4000., nu=.3)
    if kind == "J2":
        M.Plastic(table=[(40., 0.)])
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    s = m.Step("s", time_period=1., dt_init=.25, nlgeom=nl)
    for i in range(len(X)):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i+1}",
                         u1=float(u[i, 0]), u2=float(u[i, 1]), u3=float(u[i, 2]))
    s.FieldOutputRequest(name="F", variables=["U", "S", "RF"], frequency=1, position="CENTROID")
    sol, sy = m.create_solver("s")
    odb = sol.solve_with_odb(step=s, sys=sy, verbose=False)
    f = odb.steps["s"].frames[-1].fieldOutputs
    rf = np.asarray(f["RF"].data)[:, :3]
    x = X + (u if nl else 0)
    vol = 1. if len(X) in (8, 20) else (.5 if len(X) == 6 else 1 / 6)
    if nl:
        vol *= np.linalg.det(np.eye(3) + e * G)
    v = rf.T @ x / vol
    v = (v + v.T) / 2
    ref = np.array([v[0, 0], v[1, 1], v[2, 2], v[0, 1], v[0, 2], v[1, 2]])
    res = recover_3d_fields(sol, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0][:6]
    # idempotence on the converged state
    res2 = recover_3d_fields(sol, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res2["S"].data)[0][:6]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"{et} {kind} NL={int(nl)} rot={int(rot)}: recovery not idempotent"
    return ref, out


def check(et, kind, nl, rot):
    ref, out = run(et, kind, nl, rot)
    tol = 0.02 if kind == "elastic" else 0.05
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < tol, f"{et} {kind} NL={int(nl)} rot={int(rot)}: diff={r:.2%} " \
        f"ref={np.round(ref, 4)} out={np.round(out, 4)}"


ELASTIC_ETS = ["C3D8R", "C3D8I", "C3D8H", "C3D8IH", "C3D4", "C3D10", "C3D10M", "C3D6", "C3D20", "C3D20R"]
J2_ETS = ["C3D8R", "C3D8I", "C3D8H", "C3D8IH", "C3D10M", "C3D6"]


@pytest.mark.parametrize("et", ELASTIC_ETS)
@pytest.mark.parametrize("nl,rot", [(False, False), (True, False), (True, True)])
def test_elastic_affine(et, nl, rot):
    check(et, "elastic", nl, rot)


@pytest.mark.parametrize("et", J2_ETS)
@pytest.mark.parametrize("nl,rot", [(False, False), (True, False), (True, True)])
def test_j2_affine(et, nl, rot):
    check(et, "J2", nl, rot)
