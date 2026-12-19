"""RED (part 2): 3D stress output must use per-GP strain + per-GP converged SDV.

Reference (t12): element mean Cauchy stress from nodal forces,
    mean = (1/v) sum_a f_a (x) x_a   (v, x deformed iff NLGEOM, else reference).
Single unit-cube hex with tension / shear / tens+bend fields (all nodes
prescribed, so f_int is the reaction everywhere). Materials: linear elastic
and linear J2 (load + unload). Elements: C3D8, C3D8R x NLGEOM NO/YES.
Plus one multi-element non-uniform bending case (2-hex cantilever, shear
force equilibrium V/A per element, elastic + J2).
"""
import numpy as np
import pytest

from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D
from dispsolver.material3d.numba_materials import MAT_J2_PLASTICITY
from dispsolver.output import FieldPosition
from dispsolver.output.recovery3d import recover_3d_fields

X1 = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
               [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])


def tens_field(X, e):
    c = X.mean(0); d = X - c
    return np.c_[e * d[:, 0], -0.4 * e * d[:, 1], -0.4 * e * d[:, 2]]


def bend_field(X, e):
    c = X.mean(0); d = X - c
    return np.c_[0.5 * e * d[:, 0] + 2 * e * d[:, 0] * d[:, 1],
                 -e * 0.2 * d[:, 1], np.zeros(len(X))]


def shear_field(X, e):
    c = X.mean(0); d = X - c
    return np.c_[e * d[:, 1], np.zeros(len(X)), np.zeros(len(X))]


def solve_all_prescribed(et, nlgeom, mat, field, e, steps=4, unload_to=None):
    mesh = Mesh3D()
    for i, (x, y, z) in enumerate(X1, 1):
        mesh.add_node(i, float(x), float(y), float(z))
    mesh.add_element(1, [1, 2, 3, 4, 5, 6, 7, 8], et, pid=1)
    solver = DynamicSolver3D(mesh, materials={1: mat}, nlgeom=nlgeom)
    traj = [e * (i + 1) / steps for i in range(steps)]
    if unload_to is not None:
        traj = traj + [e - (e - unload_to) * (i + 1) / steps for i in range(steps)]
    for ee in traj:
        u = field(X1, ee)
        for i in range(8):
            solver.fix_dof(i + 1, 0, float(u[i, 0]))
            solver.fix_dof(i + 1, 1, float(u[i, 1]))
            solver.fix_dof(i + 1, 2, float(u[i, 2]))
        conv, _ = solver.solve_step(dt=0.1)
        assert conv, f"solve failed et={et} nl={nlgeom} e={ee}"
    return solver


def force_mean(solver, nlgeom):
    u = solver.dof_map.gather_translational(solver.u).reshape(-1, 3)
    x = X1 + (u if nlgeom else 0.0)
    f = solver.dof_map.gather_translational(solver.f_int).reshape(-1, 3)
    v = _hex_volume(x) if nlgeom else 1.0  # reference unit cube
    m = f.T @ x / v
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]]), v


def _hex_volume(x):
    # 2x2x2 Gauss quadrature of detJ for the 8-node hex
    g = 1.0 / np.sqrt(3.0)
    vol = 0.0
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                dN = _hex_dN(xi, eta, zeta)
                J = dN @ x
                vol += abs(float(np.linalg.det(J)))
    return vol


def _hex_dN(xi, eta, zeta):
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    dN = np.zeros((3, 8))
    for a in range(8):
        dN[0, a] = 0.125 * s[a, 0] * (1 + s[a, 1] * eta) * (1 + s[a, 2] * zeta)
        dN[1, a] = 0.125 * s[a, 1] * (1 + s[a, 0] * xi) * (1 + s[a, 2] * zeta)
        dN[2, a] = 0.125 * s[a, 2] * (1 + s[a, 0] * xi) * (1 + s[a, 1] * eta)
    return dN


def check_case(et, nlgeom, mat, field, e, tol, tag, unload_to=None):
    solver = solve_all_prescribed(et, nlgeom, mat, field, e, unload_to=unload_to)
    ref, _ = force_mean(solver, nlgeom)
    res = recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0]
    res2 = recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)
    out2 = np.asarray(res2["S"].data)[0]
    assert np.allclose(out, out2, rtol=1e-12, atol=1e-12), \
        f"{tag}: recovery not idempotent"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < tol, f"{tag}: diff={r:.2%} ref={np.round(ref, 5)} out={np.round(out, 5)}"
    return ref, out, r


ELASTIC = {"E": 4000.0, "nu": 0.3}
J2 = {"mat_type": MAT_J2_PLASTICITY, "E": 4000.0, "nu": 0.3,
      "yield_stress": 40.0, "hardening_modulus": 400.0}


@pytest.mark.parametrize("et", ["C3D8", "C3D8R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_elastic_tension_3d(et, nlgeom):
    check_case(et, nlgeom, ELASTIC, tens_field, 1e-3, 0.02, f"elastic-tens {et} NL={int(nlgeom)}")


@pytest.mark.parametrize("et", ["C3D8", "C3D8R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_elastic_bend_3d(et, nlgeom):
    check_case(et, nlgeom, ELASTIC, bend_field, 1e-3, 0.02, f"elastic-bend {et} NL={int(nlgeom)}")


@pytest.mark.parametrize("et", ["C3D8", "C3D8R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tension_3d(et, nlgeom):
    check_case(et, nlgeom, J2, tens_field, 0.01, 0.05, f"J2-tens {et} NL={int(nlgeom)}")


@pytest.mark.parametrize("et", ["C3D8", "C3D8R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_bend_3d(et, nlgeom):
    check_case(et, nlgeom, J2, bend_field, 0.01, 0.05, f"J2-bend {et} NL={int(nlgeom)}")


@pytest.mark.parametrize("et", ["C3D8", "C3D8R"])
@pytest.mark.parametrize("nlgeom", [False, True])
def test_j2_tens_unload_3d(et, nlgeom):
    check_case(et, nlgeom, J2, tens_field, 0.01, 0.05,
               f"J2-unload {et} NL={int(nlgeom)}", unload_to=0.005)


def shear13_field(X, e):
    # gamma12 = e, gamma31 = 2e: S13 must be ~2x S12 (catches 13/23 swaps)
    c = X.mean(0); d = X - c
    return np.c_[e * d[:, 1] + 2 * e * d[:, 2],
                 np.zeros(len(X)), np.zeros(len(X))]


NH = {"hyperelastic": {"model": "NEO_HOOKEAN", "c10": 0.5, "d1": 0.002}}


@pytest.mark.parametrize("nlgeom", [False, True])
def test_s13_vs_s23_order_elastic(nlgeom):
    # S12 ~ mu*e, S13 ~ mu*2e, S23 ~ 0; a 13/23 swap would halve/double these.
    # e=0.01 keeps the NL=1 CR-frame geometric gap O(e^2) negligible.
    solver = solve_all_prescribed("C3D8", nlgeom, ELASTIC, shear13_field, 0.01)
    ref, _ = force_mean(solver, nlgeom)
    res = recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0]
    mu = 4000.0 / (2.0 * 1.3)
    assert abs(out[3] - mu * 0.01) / (mu * 0.01) < 0.05, f"S12={out[3]}"
    assert abs(out[4] - mu * 0.02) / (mu * 0.02) < 0.05, f"S13={out[4]}"
    assert abs(out[5]) / (mu * 0.02) < 0.05, f"S23={out[5]} should be ~0"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.05, f"shear13 elastic NL={int(nlgeom)}: diff={r:.2%}"


@pytest.mark.parametrize("nlgeom", [False, True])
def test_s13_vs_s23_order_hyper(nlgeom):
    # The C3D8 kernels feed engineering strain to the finite-strain NH law
    # (A7: kernel-level, out of scope), so only kernel parity is asserted:
    # recovery must equal the force-based mean, with S13/S12 ~ 2 (order check;
    # a 13/23 index swap would give ~0.5).
    solver = solve_all_prescribed("C3D8", nlgeom, NH, shear13_field, 0.01)
    ref, _ = force_mean(solver, nlgeom)
    res = recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)
    out = np.asarray(res["S"].data)[0]
    assert abs(out[4] / max(abs(out[3]), 1e-12) - 2.0) < 0.1, \
        f"S13/S12 should be ~2, got {out[4] / max(abs(out[3]), 1e-12)}"
    r = np.linalg.norm(ref - out) / max(np.linalg.norm(ref), 1e-30)
    assert r < 0.05, f"shear13 hyper NL={int(nlgeom)}: diff={r:.2%}"


def cantilever_3d(mat, tip_uy, tag, tol):
    # 2 hexes end to end: 2 long, 1x1 cross-section, root clamped, tip uy.
    # Shear force V is constant -> mean S12 of each element = V/A.
    Xn = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.],
                   [0., 1., 0.], [1., 1., 0.], [2., 1., 0.],
                   [0., 0., 1.], [1., 0., 1.], [2., 0., 1.],
                   [0., 1., 1.], [1., 1., 1.], [2., 1., 1.]])
    mesh = Mesh3D()
    for i, (x, y, z) in enumerate(Xn, 1):
        mesh.add_node(i, float(x), float(y), float(z))
    mesh.add_element(1, [1, 2, 5, 4, 7, 8, 11, 10], "C3D8", pid=1)
    mesh.add_element(2, [2, 3, 6, 5, 8, 9, 12, 11], "C3D8", pid=1)
    solver = DynamicSolver3D(mesh, materials={1: mat}, nlgeom=False)
    for nid in (1, 4, 7, 10):
        solver.fix_dof(nid, 0, 0.0)
        solver.fix_dof(nid, 1, 0.0)
        solver.fix_dof(nid, 2, 0.0)
    for nid in (3, 6, 9, 12):
        solver.fix_dof(nid, 1, tip_uy)
    conv, _ = solver.solve_step(dt=1.0)
    assert conv
    f = solver.dof_map.gather_translational(solver.f_int).reshape(-1, 3)
    V = float(f[2, 1] + f[5, 1] + f[8, 1] + f[11, 1])
    res = recover_3d_fields(solver, ["S"], FieldPosition.CENTROID)
    s = np.asarray(res["S"].data)
    for e_idx in range(2):
        assert abs(s[e_idx, 3] - V / 1.0) / max(abs(V), 1e-12) < tol, \
            f"{tag} elem{e_idx + 1}: S12={s[e_idx, 3]:.4f} vs V/A={V:.4f}"


def test_cantilever_elastic_3d():
    cantilever_3d(ELASTIC, -0.05, "cantilever-elastic-3d", 0.03)


def test_cantilever_j2_3d():
    cantilever_3d(J2, -0.15, "cantilever-J2-3d", 0.05)
