"""Finite-strain hyperelastic elements: exact stress is in test_element_material_guards; here the stiffness, rigid
rotation, distorted patches, incompressible bending, and the increment history of the incompatible-mode element."""
import numpy as np
import pytest

from dispsolver.element3d.hyperelastic_eas_numba import assemble_finite_strain_hyperelastic, extra_state
from dispsolver.material.resolve import material_id, pack_props
from dispsolver.model import Model
from tests.test_element_material_guards import HEX, QUAD, QUAD8, TET, TET10, TRI, TRI6, WEDGE

RULES = {"QUAD4_FBAR": QUAD, "TRI3": TRI, "TRI6": TRI6, "TRI6_MODIFIED": TRI6, "QUAD8": QUAD8, "QUAD8_REDUCED": QUAD8,
         "QUAD4_INCOMPATIBLE": QUAD, "HEX8_FBAR": HEX, "TET4": TET, "TET10": TET10, "WEDGE6": WEDGE}
MATERIALS = {"NEO_HOOKEAN": (1, (0.5, 0.02)), "MOONEY_RIVLIN": (1, (0.4, 0.1, 0.02)), "ARRUDA_BOYCE": (1, (1.0, 3.0, 0.02)),
             "YEOH": (3, (0.5, -0.01, 0.001, 0.02, 0.2, 0.2)), "OGDEN": (1, (1.0, 2.0, 0.02))}


def packed(name, row=None):
    n, default = MATERIALS[name]
    mat = Model("T", dim=3).Material("M")
    mat.Hyperelastic(name, n=n, table=[list(row or default)])
    return int(material_id(mat)), np.asarray(pack_props(mat), float)


def element(rule, X, material, state=None):
    """u -> (f, K, state after the increment)"""
    mid, props = packed(*material) if isinstance(material, tuple) else packed(material)
    n = X.shape[1]
    conn = np.arange(len(X))[None]
    start = np.zeros((1, 9 if n == 2 else 8, 7 + extra_state(n))) if state is None else state

    def evaluate(u):
        s = start.copy()
        f, K, err = assemble_finite_strain_hyperelastic(rule, X, conn, np.asarray(u, float).ravel(), np.array([mid]),
                                                        props[None], s, 1.0)
        assert not err
        return f[0], K[0], s
    return evaluate


@pytest.mark.parametrize("rule, material", [(r, "NEO_HOOKEAN") for r in RULES]
                         + [(r, m) for r in ("QUAD4_FBAR", "HEX8_FBAR", "QUAD4_INCOMPATIBLE") for m in MATERIALS])
def test_stiffness_is_the_derivative_of_the_force(rule, material):
    rng = np.random.default_rng(1)
    X = RULES[rule] + rng.normal(0, 0.03, RULES[rule].shape)
    n = X.shape[1]
    G = rng.normal(0, 0.1, (n, n))
    G -= np.trace(G) / n * np.eye(n)          # near incompressible: a volume change of 10 % is a pressure of 10 mu
    u = (X @ G + rng.normal(0, 0.01, X.shape)).ravel()
    ev, h = element(rule, X, material), 1e-6
    K = ev(u)[1]
    Kfd = np.array([(ev(u + h * e)[0] - ev(u - h * e)[0]) / (2 * h) for e in np.eye(u.size)]).T
    assert np.abs(K - Kfd).max() < 1e-6 * np.abs(K).max()
    assert np.abs(K - K.T).max() < 1e-6 * np.abs(K).max()


@pytest.mark.parametrize("rule", RULES)
def test_force_rotates_with_the_body(rule):
    X = RULES[rule]
    n = X.shape[1]
    c, s = np.cos(2.0), np.sin(2.0)
    R = np.eye(n)
    R[:2, :2] = [[c, -s], [s, c]]
    ev = element(rule, X, "NEO_HOOKEAN")
    u = 0.02 * np.random.default_rng(2).normal(0, 1, X.shape)
    f, K, _ = ev(u)
    turned = ev((X + u) @ R.T - X)[0]
    np.testing.assert_allclose(turned.reshape(-1, n), f.reshape(-1, n) @ R.T, atol=1e-9 * np.abs(K).max())
    assert np.abs(ev(X @ R.T - X)[0]).max() < 1e-11 * np.abs(K).max()


@pytest.mark.parametrize("rule, zero", [(r, 3 if X.shape[1] == 2 else 6) for r, X in RULES.items()])
def test_only_rigid_motions_have_no_stiffness(rule, zero):
    w = np.linalg.eigvalsh(element(rule, RULES[rule], "NEO_HOOKEAN")(np.zeros(RULES[rule].size))[1])
    extra = {"QUAD8_REDUCED": 1}.get(rule, 0)          # its known hourglass mode, not communicable
    assert (np.abs(w) < 1e-9 * w.max()).sum() == zero + extra and w.min() > -1e-9 * w.max()


def test_modes_pass_the_patch_test_of_an_increment_from_a_distorted_state():
    """Abaqus Theory Guide 3.2.5: what the incremental form is for; the total form of Simo and Armero fails here."""
    outer = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    inner = np.array([[0.6, 0.5], [1.5, 0.7], [1.2, 1.4], [0.5, 1.3]])
    X = np.vstack([outer, inner])
    cells = [[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    F1 = np.array([[1.3, 0.2], [0.1, 0.8]])
    u0 = X @ (F1 - np.eye(2)).T
    F2 = np.array([[0.9, 0.25], [-0.2, 1.15]])
    u1 = X @ (F2 @ F1 - np.eye(2)).T
    total = np.zeros((8, 2))
    for c in cells:
        state = element("QUAD4_INCOMPATIBLE", X[c], "NEO_HOOKEAN")(u0[c])[2]
        total[c] += element("QUAD4_INCOMPATIBLE", X[c], "NEO_HOOKEAN", state)(u1[c])[0].reshape(4, 2)
    assert np.abs(total[4:]).max() < 1e-9 * np.abs(total).max()


def _cook(rule, m, increments=10):
    """Tip deflection of Cook's membrane (mu = 1, K = 1000) with an m x m mesh under a shear load; about 17 % deflection."""
    s = np.linspace(0, 1, m + 1)
    X = np.array([[48 * a, 44 * a + b * (44 * (1 - a) + 16 * a)] for a in s for b in s]) / 48
    conn = np.array([[i * (m + 1) + j, (i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1]
                     for i in range(m) for j in range(m)])
    mid, props = packed("NEO_HOOKEAN", (0.5, 0.002))
    ne, nd = len(conn), X.size
    dof = (conn[:, :, None] * 2 + np.arange(2)).reshape(ne, -1)
    free = np.arange(2 * (m + 1), nd)
    state = np.zeros((ne, 9, 7 + extra_state(2)))
    load = np.zeros(nd)
    for j in range(m):
        for k in (j, j + 1):
            load[2 * (m * (m + 1) + k) + 1] += 0.5 / m
    u = np.zeros(nd)
    for step in range(1, increments + 1):
        P = 0.03 * step / increments * load
        for _ in range(40):
            s_new = state.copy()
            f, K, err = assemble_finite_strain_hyperelastic(rule, X, conn, u, np.full(ne, mid), np.tile(props, (ne, 1)),
                                                            s_new, 1.0)
            assert not err
            r, A = P.copy(), np.zeros((nd, nd))
            np.add.at(r, dof, -f)
            np.add.at(A, (dof[:, :, None], dof[:, None, :]), K)
            du = np.linalg.solve(A[np.ix_(free, free)], r[free])
            u[free] += du
            if np.abs(du).max() < 1e-10:
                break
        else:
            raise AssertionError("no convergence")
        state = s_new
    return u[-1]


def test_no_volumetric_locking_in_bending():
    reference = _cook("QUAD4_FBAR", 24)
    coarse = {rule: _cook(rule, 8) / reference for rule in ("QUAD4_FBAR", "QUAD4_INCOMPATIBLE")}
    assert all(0.93 < v < 1.03 for v in coarse.values()), coarse


def test_modes_converge_with_the_increment_size():
    few, many, more = (_cook("QUAD4_INCOMPATIBLE", 4, n) for n in (10, 20, 60))
    assert abs(many - more) < 0.5 * abs(few - more) + 1e-9 and abs(few / more - 1) < 0.02


def test_cpe6m_matrix_is_that_of_abaqus():
    """Eigenvalues of the element matrix Abaqus 2024 writes (*MATRIX GENERATE) for the CPE6M of the verification deck
    ece6ske1, with its centre node eliminated."""
    X = np.array([[0, 0], [7, 0], [7, 7], [3.5, 0], [7, 3.5], [3.5, 3.5]])
    E, nu = 3.0e6, 0.3
    K = element("TRI6_MODIFIED", X, ("NEO_HOOKEAN", (E / (4 * (1 + nu)), 6 * (1 - 2 * nu) / E)))(np.zeros(12))[1]
    abaqus = [284839.456327561, 1006944.4830694852, 1128185.3611891272, 1234873.9156455966, 1766917.912413706,
              3426999.6116313376, 3541103.768873809, 5437712.559540982, 9296670.671066355]
    np.testing.assert_allclose(np.linalg.eigvalsh(K)[3:], abaqus, rtol=1e-6)
