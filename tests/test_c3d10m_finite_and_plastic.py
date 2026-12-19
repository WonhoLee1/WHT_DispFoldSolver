"""C3D10M: finite-strain hyperelasticity (kernel 25), plasticity, loads and mass.

Oracles: Abaqus 2024 LE results (tests/data/c3d10m_abaqus), the material routine evaluated on a
known deformation gradient, finite differences, and volume derivatives (pressure load).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from scipy.optimize import least_squares

from dispsolver.element3d.c3d10m_numba import (
    _assemble33_finite, _hex_volume_derivatives, _prepare,
    c3d10m_hyperelastic_point_state, compute_c3d10m_element_numba,
    compute_c3d10m_hyperelastic_element_numba,
)
from dispsolver.loads.integration import body_force_weights, face_pressure_forces
from dispsolver.material3d.numba_materials import (
    MAT_HYPERELASTIC_ARRUDA_BOYCE, MAT_HYPERELASTIC_MOONEY_RIVLIN, MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_HYPERELASTIC_YEOH, MAT_J2_PLASTICITY, MAT_J2_PLASTICITY_TABULAR, MAT_LINEAR_ELASTIC,
    material_dispatch_3d,
)
from dispsolver.mesh3d import Mesh3D
from dispsolver.solver3d import DynamicSolver3D

DATA = os.path.join(os.path.dirname(__file__), "data", "c3d10m_abaqus")
EDGES = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]


def _p(*values):
    out = np.zeros(64)
    out[:len(values)] = values
    return out


NH = _p(200.0, 500.0)                                   # mu = 2 C10, K = 2/D1 for C10 = 100, D1 = 0.004
HYPER = [
    (MAT_HYPERELASTIC_NEOHOOKEAN, NH),
    (MAT_HYPERELASTIC_NEOHOOKEAN, _p(1.0, 2000.0)),     # nearly incompressible (mu, K)
    (MAT_HYPERELASTIC_YEOH, _p(0.5, -0.01, 0.001, 0.01, 0.001, 0.0001)),
    (MAT_HYPERELASTIC_MOONEY_RIVLIN, _p(0.8, 0.2, 0.01)),
    (MAT_HYPERELASTIC_ARRUDA_BOYCE, _p(1.0, 3.0, 100.0)),
]


def _tet(corners):
    c = np.asarray(corners, dtype=np.float64)
    return np.vstack([c, [(c[a] + c[b]) / 2 for a, b in EDGES]])


def _distorted(seed=5, corner=0.2, mid=0.06):
    rng = np.random.default_rng(seed)
    X = _tet(np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]) + rng.uniform(-corner, corner, (4, 3)))
    X[4:] += rng.uniform(-mid, mid, (6, 3))
    return X


F0 = np.array([[1.30, 0.25, -0.10], [-0.05, 0.85, 0.15], [0.10, -0.20, 1.10]])


def _affine_u(X, F):
    return (X @ (F - np.eye(3)).T).ravel()


def _cauchy(mat, props, F):
    """sigma(F) from the material routine alone."""
    E = 0.5 * (F.T @ F - np.eye(3))
    Ev = np.array([E[0, 0], E[1, 1], E[2, 2], 2 * E[0, 1], 2 * E[1, 2], 2 * E[2, 0]])
    S, _D, _s, err = material_dispatch_3d(mat, props, np.zeros(48), Ev, F, np.linalg.det(F), 1.0)
    assert err == 0
    S3 = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
    return F @ S3 @ F.T / np.linalg.det(F)


def _volume(X, x, mat=MAT_LINEAR_ELASTIC, props=_p(1000.0, 0.3)):
    """Volume of the four sub-hexahedra at the positions x (11,3) and its derivative."""
    P = _prepare(X, mat, props, 1.0)[6]
    v, dv = 0.0, np.zeros((11, 3))
    for se in range(4):
        vc, dvc, _H = _hex_volume_derivatives(P[se] @ x)
        v += vc
        dv += P[se].T @ dvc
    return v, dv


def _hyp(X, u, mat=MAT_HYPERELASTIC_NEOHOOKEAN, props=NH):
    K, f, err = compute_c3d10m_hyperelastic_element_numba(X, u, mat, props, np.zeros((5, 3)), 1.0)
    assert err == 0
    return K, f


# ------------------------------------------------------------------ Abaqus finite strain
def _abaqus(case):
    d = json.load(open(os.path.join(DATA, "nl_nh.json")))["nh_" + case]
    return {k: np.array(v) for k, v in d.items()}


def _voigt(sig):
    return np.array([[s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[0, 2], s[1, 2]] for s in sig])


@pytest.mark.parametrize("case, force_tol", [("all", 1.3e-4), ("free", 1.4e-2)])
def test_finite_strain_force_and_volume_against_abaqus(case, force_tol):
    """Element at the Abaqus nodal displacements (body centre from f11 = 0). The force error
    level is the one of the formula fit (task sheet, addition 4): 1e-4 / 1 % of the largest
    reaction."""
    a = _abaqus(case)
    _K, f = _hyp(a["X"], a["U"].ravel())
    assert np.abs(f.reshape(10, 3) - a["RF"]).max() < force_tol * np.abs(a["RF"]).max()
    _sig, ivol, _u11, err = c3d10m_hyperelastic_point_state(
        a["X"], a["U"].ravel(), MAT_HYPERELASTIC_NEOHOOKEAN, NH, np.zeros((5, 3)), 1.0)
    assert err == 0 and np.abs(ivol - a["ivol"]).max() < 2e-4     # printed with 4 digits


def test_finite_strain_stress_against_abaqus_all_nodes_prescribed():
    a = _abaqus("all")
    sig, _iv, _u11, err = c3d10m_hyperelastic_point_state(
        a["X"], a["U"].ravel(), MAT_HYPERELASTIC_NEOHOOKEAN, NH, np.zeros((5, 3)), 1.0)
    assert err == 0
    assert np.abs(_voigt(sig) - a["stress"]).max() < 3e-4 * np.abs(a["stress"]).max()


@pytest.mark.parametrize("case", ["all", "free"])
def test_finite_strain_kinematics_against_abaqus_with_abaqus_body_centre(case):
    """Stress law and kinematics alone: the body-centre position (not printed by Abaqus) is
    fitted to the four Abaqus stresses (24 values, 3 unknowns). The element's own equilibrium
    position differs by up to 1.5e-3, which in the 'free' case gives 2.3e-3 stress error: the
    part of the internal force that is not identified (task sheet, addition 4)."""
    a = _abaqus(case)
    X11, Geff, V0, gam, _Jc, dk, P, err = _prepare(a["X"], MAT_HYPERELASTIC_NEOHOOKEAN, NH, 1.0)
    assert err == 0

    def residual(z):
        x = X11 + np.vstack([a["U"], z])
        sig = _assemble33_finite(x, Geff, V0, gam, dk, P, MAT_HYPERELASTIC_NEOHOOKEAN, NH,
                                 np.zeros((4, 3)), 1.0)[4]
        return (_voigt(sig) - a["stress"]).ravel()

    z0 = c3d10m_hyperelastic_point_state(a["X"], a["U"].ravel(), MAT_HYPERELASTIC_NEOHOOKEAN, NH,
                                         np.zeros((5, 3)), 1.0)[2]
    fit = least_squares(residual, z0, xtol=1e-14, ftol=1e-14)
    assert np.abs(fit.fun).max() < 3e-4 * np.abs(a["stress"]).max()


def test_known_difference_to_abaqus_at_own_equilibrium():
    """Known difference (task sheet, addition 4; not pursued further). 'free' case (midsides free
    in Abaqus) with the element's own body centre (f11 = 0) at the Abaqus displacements: stress
    2.3e-3 of the largest stress, nodal force 1.3 % of the largest reaction. The bounds sit just
    above these measured values."""
    a = _abaqus("free")
    _K, f = _hyp(a["X"], a["U"].ravel())
    sig, _iv, _u11, err = c3d10m_hyperelastic_point_state(
        a["X"], a["U"].ravel(), MAT_HYPERELASTIC_NEOHOOKEAN, NH, np.zeros((5, 3)), 1.0)
    assert err == 0
    assert np.abs(_voigt(sig) - a["stress"]).max() < 2.4e-3 * np.abs(a["stress"]).max()
    assert np.abs(f.reshape(10, 3) - a["RF"]).max() < 1.35e-2 * np.abs(a["RF"]).max()


# ------------------------------------------------------------------ finite strain: element properties
@pytest.mark.parametrize("mat, props", HYPER)
def test_finite_strain_uniform_deformation_gives_the_material_stress(mat, props):
    X = _distorted()
    u = _affine_u(X, F0)
    sig, ivol, u11, err = c3d10m_hyperelastic_point_state(X, u, mat, props, np.zeros((5, 3)), 1.0)
    assert err == 0
    ref = _cauchy(mat, props, F0)
    assert np.abs(sig - ref).max() < 1e-9 * np.abs(ref).max()
    V = body_force_weights(X, "C3D10M").sum()
    assert abs(ivol.sum() - V * np.linalg.det(F0)) < 1e-9 * V
    # nodal forces of a uniform stress: sigma . dv/dx of the current element
    X11 = _prepare(X, mat, props, 1.0)[0]
    x11 = X11 + np.vstack([u.reshape(10, 3), u11])
    _v, dv = _volume(X, x11, mat, props)
    _K, f = _hyp(X, u, mat, props)
    assert np.abs(f.reshape(10, 3) - (dv @ ref)[:10]).max() < 1e-8 * np.abs(f).max()


@pytest.mark.parametrize("mat, props", HYPER)
def test_finite_strain_tangent_is_the_force_derivative(mat, props):
    X = _distorted()
    u = _affine_u(X, F0) + 0.04 * np.random.default_rng(1).standard_normal(30)
    K, _f = _hyp(X, u, mat, props)
    h = 1e-6
    Kfd = np.column_stack([(_hyp(X, u + h * e, mat, props)[1] - _hyp(X, u - h * e, mat, props)[1]) / (2 * h)
                           for e in np.eye(30)])
    assert np.abs(K - Kfd).max() < 1e-6 * np.abs(Kfd).max()


def test_finite_strain_rigid_rotation_and_translation():
    X = _distorted()
    c, s = np.cos(1.9), np.sin(1.9)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]])
    u = _affine_u(X, F0) + 0.04 * np.random.default_rng(2).standard_normal(30)
    K, f = _hyp(X, u)
    x = X + u.reshape(10, 3)
    Kr, fr = _hyp(X, (x @ R.T + [3.0, -2.0, 1.0] - X).ravel())
    T = np.kron(np.eye(10), R)
    assert np.abs(fr - T @ f).max() < 1e-9 * np.abs(f).max()
    assert np.abs(Kr - T @ K @ T.T).max() < 1e-8 * np.abs(K).max()
    _K, f0 = _hyp(X, (X @ R.T - X).ravel())
    assert np.abs(f0).max() < 1e-9 * np.abs(K).max()


def test_finite_strain_undeformed_tangent_equals_small_strain_element():
    X = _distorted()
    G, B = 200.0, 500.0
    lin = _p(9 * B * G / (3 * B + G), (3 * B - 2 * G) / (2 * (3 * B + G)))
    K0, f0 = _hyp(X, np.zeros(30))
    Kl, _fl, err = compute_c3d10m_element_numba(X, np.zeros(30), MAT_LINEAR_ELASTIC, lin, np.zeros((5, 3)), 1.0)
    assert err == 0 and np.abs(f0).max() < 1e-9
    assert np.abs(K0 - Kl).max() < 1e-7 * np.abs(Kl).max()
    w = np.linalg.eigvalsh(0.5 * (K0 + K0.T))
    assert np.all(np.abs(w[:6]) < 1e-8 * w[-1]) and w[6] > 1e-4 * w[-1]


# ------------------------------------------------------------------ distorted patch
def _patch():
    """Unit cube split into 12 tets around a displaced interior node."""
    cube = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    pts = [*cube, np.array([0.37, 0.61, 0.43])]
    tets = []
    for a, b, c, d in faces:
        for tri in ((a, b, c), (a, c, d)):
            t = [*tri, 8]
            if np.linalg.det(np.array([pts[t[i]] - pts[t[0]] for i in (1, 2, 3)])) < 0:
                t[1], t[2] = t[2], t[1]
            tets.append(t)
    mids, conn = {}, []
    for t in tets:
        row = list(t)
        for a, b in EDGES:
            key = tuple(sorted((t[a], t[b])))
            if key not in mids:
                mids[key] = len(pts)
                pts.append((pts[key[0]] + pts[key[1]]) / 2)
            row.append(mids[key])
        conn.append(row)
    pts = np.array(pts)
    inner = [i for i, p in enumerate(pts) if np.all(p > 1e-9) and np.all(p < 1 - 1e-9)]
    return pts, np.array(conn), inner


@pytest.mark.parametrize("finite", [False, True])
def test_distorted_patch(finite):
    pts, conn, inner = _patch()
    F = F0 if finite else np.eye(3) + 1e-3 * (F0 - np.eye(3))
    u = _affine_u(pts, F)
    f = np.zeros(u.size)
    scale = 0.0
    for row in conn:
        dofs = (3 * row[:, None] + np.arange(3)).ravel()
        if finite:
            _K, fe = _hyp(pts[row], u[dofs])
        else:
            _K, fe, err = compute_c3d10m_element_numba(pts[row], u[dofs], MAT_LINEAR_ELASTIC,
                                                       _p(1000.0, 0.3), np.zeros((5, 3)), 1.0)
            assert err == 0
        f[dofs] += fe
        scale = max(scale, np.abs(fe).max())
    assert len(inner) >= 9
    assert np.abs(f.reshape(-1, 3)[inner]).max() < 1e-9 * scale


# ------------------------------------------------------------------ small strain: linearity, plasticity
def test_small_strain_force_is_linear_and_tangent_constant():
    X = _distorted()
    u = 0.03 * np.random.default_rng(4).standard_normal(30)    # far beyond small strain
    args = (MAT_LINEAR_ELASTIC, _p(1000.0, 0.3))
    K1, f1, e1 = compute_c3d10m_element_numba(X, u, *args, np.zeros((5, 3)), 1.0)
    K2, f2, e2 = compute_c3d10m_element_numba(X, -2 * u, *args, np.zeros((5, 3)), 1.0)
    assert e1 == 0 and e2 == 0
    assert np.abs(K2 - K1).max() < 1e-10 * np.abs(K1).max()
    assert np.abs(f2 + 2 * f1).max() < 1e-9 * np.abs(f1).max()
    assert np.abs(f1 - K1 @ u).max() < 1e-9 * np.abs(f1).max()


E_, NU_ = 2000.0, 0.3
TABLE = (20.0, 0.0, 30.0, 0.005, 36.0, 0.02, 40.0, 0.1)        # *PLASTIC rows (stress, plastic strain)
PLASTIC = [
    (MAT_J2_PLASTICITY, _p(E_, NU_, 20.0, 150.0)),
    (MAT_J2_PLASTICITY_TABULAR, _p(E_, NU_, 4, 10.0, 0.0, *TABLE)),
]


@pytest.mark.parametrize("mat, props", PLASTIC)
def test_plastic_uniform_strain_equals_material_and_c3d8(mat, props):
    """Homogeneous strain beyond yield: sub-cell state = C3D8 Gauss-point state, forces = the
    C3D8 stress acting on the element surface."""
    from dispsolver.element3d.c3d8_corotational_numba import compute_c3d8_corotational_element_umat_numba
    H = np.array([[0.03, 0.012, -0.004], [0.002, -0.01, 0.006], [0.0, -0.008, -0.006]])
    H = 0.5 * (H + H.T)
    X = _distorted()
    sd10 = np.zeros((5, 13))
    _K, f, err = compute_c3d10m_element_numba(X, (X @ H.T).ravel(), mat, props, sd10, 1.0)
    assert err == 0
    cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.0]])
    eps = np.array([H[0, 0], H[1, 1], H[2, 2], 2 * H[0, 1], 2 * H[1, 2], 2 * H[0, 2]])
    S, _D, sdv, merr = material_dispatch_3d(mat, props, np.zeros(13), eps, np.eye(3), 1 + np.trace(H), 1.0)
    assert merr == 0 and sdv[:13].any()
    sig = np.array([[S[0], S[3], S[5]], [S[3], S[1], S[4]], [S[5], S[4], S[2]]])
    sd8 = np.zeros((8, 13))
    out = compute_c3d8_corotational_element_umat_numba(cube, (cube @ H.T).ravel(), mat, props, sd8, 1.0, small_strain=True)
    face_x1 = [1, 2, 5, 6]
    assert np.allclose(out[0].reshape(8, 3)[face_x1].sum(axis=0), sig[0], rtol=1e-9)
    n = len(sdv)
    assert np.allclose(sd8[:, :n], sdv, rtol=1e-9, atol=1e-12)
    assert np.allclose(sd10[:4, :n], sdv, rtol=1e-9, atol=1e-12)
    X11 = _prepare(X, mat, props, 1.0)[0]
    _v, dv = _volume(X, X11, mat, props)                        # reference surface (small strain)
    assert np.abs(f.reshape(10, 3) - (dv @ sig)[:10]).max() < 1e-9 * np.abs(f).max()


@pytest.mark.parametrize("mat, props", PLASTIC)
def test_plastic_tangent_after_condensation(mat, props):
    X = _distorted()
    u = 0.02 * np.random.default_rng(7).standard_normal(30)

    def run(v):
        sd = np.zeros((5, 13))
        K, f, err = compute_c3d10m_element_numba(X, v, mat, props, sd, 1.0)
        assert err == 0
        return K, f, sd

    K, _f, sd = run(u)
    assert np.all(sd[:4, :13].any(axis=1))                      # every sub-hexahedron has yielded
    h = 1e-7
    Kfd = np.column_stack([(run(u + h * e)[1] - run(u - h * e)[1]) / (2 * h) for e in np.eye(30)])
    assert np.abs(K - Kfd).max() < 1e-6 * np.abs(Kfd).max()


def _one_element_solver(X, material, nlgeom):
    mesh = Mesh3D()
    for i, p in enumerate(X):
        mesh.add_node(i + 1, *p)
    mesh.add_element(1, list(range(1, 11)), elem_type="C3D10M", pid=0)
    return DynamicSolver3D(mesh, materials={0: material}, nlgeom=nlgeom)


def test_solver_nlgeom_plasticity_is_objective():
    """NLGEOM=YES plasticity runs in the co-rotated frame: rotating a yielded state rotates the
    forces and leaves the state variables unchanged."""
    X = _distorted()
    s = _one_element_solver(X, {"mat_type": MAT_J2_PLASTICITY, "E": E_, "nu": NU_,
                                "sigma_y0": 20.0, "H_iso": 150.0}, True)
    stretch = np.diag([1.03, 0.99, 0.99])
    c, si = np.cos(1.2), np.sin(1.2)
    R = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1.0]])
    Xc = X.mean(axis=0)
    out = []
    for Q in (np.eye(3), R):
        u = ((X - Xc) @ (Q @ stretch).T + Xc - X).ravel()
        _K, f = s.assemble_system(u, dt=1.0, update_state=True)
        out.append((f.copy(), s.elem_sdvs.copy()))
        s.elem_sdvs[:] = 0.0
    f0, f1 = out[0][0].reshape(10, 3), out[1][0].reshape(10, 3)
    assert out[0][1][0, :4, 6].min() > 0.0                      # yielded
    assert np.abs(f1 - f0 @ R.T).max() < 1e-8 * np.abs(f0).max()
    assert np.allclose(out[1][1][0, :4, :13], out[0][1][0, :4, :13], rtol=1e-8, atol=1e-12)


def test_solver_hyperelastic_routing_and_solve():
    """NLGEOM=YES runs kernel 25; a uniaxial stretch solved by the global Newton iteration gives
    the material stress; NLGEOM=NO is refused."""
    X = _tet([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    mat = {"mat_type": MAT_HYPERELASTIC_NEOHOOKEAN, "c10": 100.0, "d1": 0.004}
    with pytest.raises(NotImplementedError, match="NLGEOM=YES"):
        _one_element_solver(X, mat, False)
    s = _one_element_solver(X, mat, True)
    assert list(s.elem_kernel_groups) == [(25, 10)]
    lam = 1.4
    for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9):                    # all nodes but one corner: affine x
        s.fix_dof(i + 1, 0, (lam - 1) * X[i, 0])
    for i, p in enumerate(X):
        for d in (1, 2):
            if p[d] == 0.0:
                s.fix_dof(i + 1, d, 0.0)
    assert s.solve_step(dt=1.0)
    # the step criterion is Abaqus-like (0.5 % of the average force): finish the Newton iteration
    fixed = [3 * i for i in range(10)] + [3 * i + d for i, p in enumerate(X) for d in (1, 2) if p[d] == 0.0]
    free = np.setdiff1d(np.arange(30), fixed)
    v = s.u[:30].copy()
    for _ in range(4):
        K, f = s.assemble_system(np.concatenate([v, s.u[30:]]), dt=1.0, update_state=False)
        v[free] -= np.linalg.solve(K.toarray()[np.ix_(free, free)], f[free])
    assert np.abs(v - s.u[:30]).max() < 5e-3
    u = v.reshape(10, 3)
    lt = 1.0 + u[2, 1]
    F = np.diag([lam, lt, lt])
    assert np.abs(u - X @ (F - np.eye(3)).T).max() < 1e-6
    sig = _cauchy(MAT_HYPERELASTIC_NEOHOOKEAN, NH, F)
    assert abs(sig[1, 1]) < 1e-5 * sig[0, 0]


# ------------------------------------------------------------------ loads and mass
def test_pressure_load_is_the_volume_derivative():
    """Pressure on all faces of a distorted, curved element = -p dV/dx of the four
    sub-hexahedra: the load and the element kinematics describe the same surface."""
    X = _distorted(seed=9)
    X11 = _prepare(X, MAT_LINEAR_ELASTIC, _p(1000.0, 0.3), 1.0)[0]
    _v, dv = _volume(X, X11)
    total = np.zeros((10, 3))
    for face in (1, 2, 3, 4):
        idx, f = face_pressure_forces(X, "C3D10M", face, 2.5)
        total[idx] += f
    assert np.abs(dv[10]).max() < 1e-12                         # the body centre is interior
    assert np.abs(total + 2.5 * dv[:10]).max() < 1e-12


def test_pressure_on_flat_straight_face_is_one_twelfth_and_one_quarter():
    X = _tet([[0, 0, 0], [2.0, 0.1, 0], [0.4, 1.5, 0], [0.3, 0.2, 1.0]])
    idx, f = face_pressure_forces(X, "C3D10M", 1, 1.0)
    area = 0.5 * np.linalg.norm(np.cross(X[1] - X[0], X[2] - X[0]))
    assert np.allclose(f[:, 2], area * np.array([1 / 12] * 3 + [1 / 4] * 3), rtol=1e-12)
    assert np.allclose(f[:, :2], 0.0, atol=1e-13)


@pytest.mark.parametrize("name", ["a1", "rndc", "box3"])
def test_body_weights_equal_abaqus_lumped_mass(name):
    """Abaqus *MATRIX OUTPUT, MASS (density 1, body centre is matrix node 1); its body-centre mass
    goes to the element nodes with the reference weights Gamma."""
    lines = open(os.path.join(DATA, name + ".inp")).read().split("*ELEMENT")
    nodes = {int(l.split(",")[0]): [float(v) for v in l.split(",")[1:]]
             for l in lines[0].split("*NODE")[1].strip().splitlines()}
    conn = [int(v) for v in lines[1].split("\n")[1].split(",")[1:]]
    M = np.zeros(11)
    for ln in open(os.path.join(DATA, name + "_MASS1.mtx")):
        t = ln.split()
        if len(t) == 3 and not ln.startswith("*") and t[0] == t[1] and (int(t[0]) - 1) % 3 == 0:
            M[(int(t[0]) - 1) // 3] = float(t[2])
    srt = sorted(conn)
    mass = np.array([M[1 + srt.index(c)] for c in conn])
    gamma = np.array([0.006803281] * 4 + [0.162131146] * 6)
    w = body_force_weights(np.array([nodes[c] for c in conn]), "C3D10M")
    assert np.abs(w - (mass + gamma * M[0])).max() < 1e-12 * w.sum()
