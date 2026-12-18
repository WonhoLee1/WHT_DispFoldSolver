"""P2-1 Stage A verification tests: 2D CPE4H / CPE4H_CR hyperelastic TL Q1P0.

Verifies:
1. Variational Total Lagrangian Q1P0 core tangent symmetry (||K-K.T||/||K|| < 1e-12)
   and central finite-difference consistency (< 1e-8) under finite simple shear.
2. Exact 6-significant-digit agreement with incompressible Neo-Hookean analytical
   simple shear force Fx = mu_0 * gamma at gamma = 1.37.
3. CPE4H_CR hyperelastic bypass preserves exact frame invariance, symmetry (< 1e-12),
   and FD tangent consistency (< 1e-8) under 38.5 deg rotation + 137% shear.
4. No ZeroDivisionError under extreme Newton trial displacement (u_top_x = 42.6).
5. MAT_HYPER_VISCOELASTIC SDV-copy isolation & tangent consistency (< 1e-8) with
   non-zero Prony history, plus all 8 hyperelastic material types.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from dispsolver.element2d.cpe4h_numba import compute_cpe4h_element_numba
from dispsolver.element2d.cr_wrapper_2d import compute_cpe4h_cr_element_numba
from dispsolver.material.resolve import resolve_material
from dispsolver.material3d.numba_materials import (
    MAT_HYPERELASTIC_ARRUDA_BOYCE,
    MAT_HYPERELASTIC_MARLOW,
    MAT_HYPERELASTIC_MOONEY_RIVLIN,
    MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_HYPERELASTIC_OGDEN,
    MAT_HYPERELASTIC_POLYNOMIAL,
    MAT_HYPERELASTIC_YEOH,
    MAT_HYPER_VISCOELASTIC,
)


def _psa_neohookean():
    mat_id, props = resolve_material(
        {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499},
        dim=3,
    )
    return mat_id, props, 2.0 * 8.3388926e-3


def _fd_jacobian(
    eval_fn,
    coords: np.ndarray,
    u: np.ndarray,
    mat_id: int,
    props: np.ndarray,
    sdvs_base: np.ndarray | None = None,
    h: float = 1e-7,
) -> np.ndarray:
    Kfd = np.zeros((8, 8), dtype=np.float64)
    base = np.zeros((4, 8), dtype=np.float64) if sdvs_base is None else sdvs_base
    for j in range(8):
        up = u.copy()
        um = u.copy()
        up[j] += h
        um[j] -= h
        fp, _, _ = eval_fn(coords, up, mat_id, props, base.copy(), 1.0, None)
        fm, _, _ = eval_fn(coords, um, mat_id, props, base.copy(), 1.0, None)
        Kfd[:, j] = (fp - fm) / (2.0 * h)
    return Kfd


@pytest.mark.parametrize(
    "name,coords",
    [
        ("unit_square", np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)),
        ("psa_ar16", np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.03], [0.0, 0.03]], dtype=np.float64)),
    ],
)
def test_cpe4h_hyperelastic_core_tangent_is_symmetric_and_matches_fd(name: str, coords: np.ndarray):
    """Hyperelastic CPE4H core must derive (f, K) from one potential so K == K.T == d f / d u."""
    mat_id, props, _ = _psa_neohookean()
    height = float(coords[3, 1] - coords[0, 1])
    gamma = 1.37
    u_shear = np.array([0.0, 0.0, 0.0, 0.0, gamma * height, 0.0, gamma * height, 0.0], dtype=np.float64)

    _, Ke, err = compute_cpe4h_element_numba(
        coords, u_shear, mat_id, props, np.zeros((4, 8), dtype=np.float64), 1.0, None
    )
    assert err == 0

    Kfd = _fd_jacobian(compute_cpe4h_element_numba, coords, u_shear, mat_id, props)
    fd_rel = float(np.linalg.norm(Ke - Kfd) / np.linalg.norm(Kfd))
    asym_rel = float(np.linalg.norm(Ke - Ke.T) / np.linalg.norm(Ke))

    assert fd_rel < 1e-8, f"{name}: CPE4H core FD tangent mismatch {fd_rel:.3e}"
    assert asym_rel < 1e-12, (
        f"{name}: CPE4H core tangent is non-variational/asymmetric: "
        f"||K-K.T||/||K||={asym_rel:.3e}"
    )


def test_cpe4h_simple_shear_matches_exact_neohookean():
    """Unit square under simple shear F=[[1, gamma],[0, 1]] must give top Fx = mu_0 * gamma (6 digits)."""
    mat_id, props, mu0 = _psa_neohookean()
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    gamma = 1.37
    u_shear = np.array([0.0, 0.0, 0.0, 0.0, gamma, 0.0, gamma, 0.0], dtype=np.float64)

    fe, _, err = compute_cpe4h_element_numba(
        coords, u_shear, mat_id, props, np.zeros((4, 8), dtype=np.float64), 1.0, None
    )
    assert err == 0

    fx_top = float(fe[4] + fe[6])
    fx_exact = mu0 * gamma
    rel_err = abs(fx_top - fx_exact) / fx_exact
    assert f"{fx_top:.6f}" == f"{fx_exact:.6f}"
    assert rel_err < 1e-6, (
        f"CPE4H simple shear (gamma={gamma}) differs from exact Neo-Hookean Fx: "
        f"got {fx_top:.8f} vs exact {fx_exact:.8f} (rel={rel_err:.3e})"
    )


def test_cpe4h_cr_wrapper_tangent_matches_fd_under_rotation_and_shear():
    """CPE4H_CR tangent must match central-FD Jacobian (<1e-8) and be symmetric (<1e-12) under 38.5 deg rotation + 137% shear."""
    mat_id, props, _ = _psa_neohookean()
    coords = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.03], [0.0, 0.03]], dtype=np.float64)
    gamma = 1.37
    height = 0.03
    th = math.radians(38.5)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)

    u_loc = np.array([0.0, 0.0, 0.0, 0.0, gamma * height, 0.0, gamma * height, 0.0], dtype=np.float64)
    u_rot = np.zeros(8, dtype=np.float64)
    for a in range(4):
        u_rot[2 * a:2 * a + 2] = R @ (coords[a] + u_loc[2 * a:2 * a + 2]) - coords[a]

    fe_cr, Ke_cr, err = compute_cpe4h_cr_element_numba(
        coords, u_rot, mat_id, props, np.zeros((4, 8), dtype=np.float64), 1.0, None
    )
    assert err == 0

    Kfd_cr = _fd_jacobian(compute_cpe4h_cr_element_numba, coords, u_rot, mat_id, props)
    fd_rel = float(np.linalg.norm(Ke_cr - Kfd_cr) / np.linalg.norm(Kfd_cr))
    asym_rel = float(np.linalg.norm(Ke_cr - Ke_cr.T) / np.linalg.norm(Ke_cr))
    assert fd_rel < 1e-8, f"CPE4H_CR FD tangent mismatch: {fd_rel:.3e}"
    assert asym_rel < 1e-12, f"CPE4H_CR asymmetry: {asym_rel:.3e}"

    fe_tl, Ke_tl, _ = compute_cpe4h_element_numba(
        coords, u_rot, mat_id, props, np.zeros((4, 8), dtype=np.float64), 1.0, None
    )
    np.testing.assert_array_equal(fe_cr, fe_tl)
    np.testing.assert_array_equal(Ke_cr, Ke_tl)


def test_cpe4h_cr_large_trial_displacement_does_not_raise_zerodivision():
    """Extreme line-search trial displacement must return clean error/finite state, never ZeroDivisionError."""
    mat_id, props, _ = _psa_neohookean()
    coords = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.03], [0.0, 0.03]], dtype=np.float64)
    u_trial = np.array([0.0, 0.0, 0.0, 0.0, 42.6, 0.0, 42.6, 0.0], dtype=np.float64)

    fe, Ke, err = compute_cpe4h_cr_element_numba(
        coords, u_trial, mat_id, props, np.zeros((4, 8), dtype=np.float64), 1.0, None
    )
    assert err != 0 or (np.all(np.isfinite(fe)) and np.all(np.isfinite(Ke)))


def test_cpe4h_hyper_viscoelastic_sdv_copy_and_tangent():
    """MAT_HYPER_VISCOELASTIC K_bulk check must not corrupt SDVs, and trial copies must reproduce bit-identical response."""
    props = np.zeros(64, dtype=np.float64)
    props[0] = 1.0
    props[1] = 0.01667779
    props[2] = 8.33333333
    props[4] = 1.0
    props[5] = 0.2
    props[6] = 3.33

    coords = np.array([[0.0, 0.0], [0.5, 0.0], [0.52, 0.032], [0.01, 0.03]], dtype=np.float64)
    th = math.radians(38.5)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)

    u_step1_loc = np.array([0.0, 0.0, 0.01, -0.001, 0.02, 0.002, 0.02, -0.001], dtype=np.float64)
    u_step1 = np.zeros(8, dtype=np.float64)
    for a in range(4):
        u_step1[2 * a:2 * a + 2] = R @ (coords[a] + u_step1_loc[2 * a:2 * a + 2]) - coords[a]

    # Step 1 commits non-zero Prony overstress history into `sdvs_committed`.
    sdvs_committed = np.zeros((4, 42), dtype=np.float64)
    _, _, err1 = compute_cpe4h_element_numba(
        coords, u_step1, MAT_HYPER_VISCOELASTIC, props, sdvs_committed, 1.0, None
    )
    assert err1 == 0
    assert np.linalg.norm(sdvs_committed) > 0.0

    # Step 2 evaluates at rotated+sheared trial using `.copy()` so reference snapshot stays intact.
    u_step2_loc = np.array([0.0, 0.0, 0.02, -0.003, 1.37 * 0.03 + 0.01, 0.004, 1.37 * 0.03, -0.002], dtype=np.float64)
    u_step2 = np.zeros(8, dtype=np.float64)
    for a in range(4):
        u_step2[2 * a:2 * a + 2] = R @ (coords[a] + u_step2_loc[2 * a:2 * a + 2]) - coords[a]

    sdv_a = sdvs_committed.copy()
    sdv_b = sdvs_committed.copy()
    fe_a, Ke_a, err_a = compute_cpe4h_element_numba(
        coords, u_step2, MAT_HYPER_VISCOELASTIC, props, sdv_a, 1.0, None
    )
    fe_b, Ke_b, err_b = compute_cpe4h_cr_element_numba(
        coords, u_step2, MAT_HYPER_VISCOELASTIC, props, sdv_b, 1.0, None
    )
    assert err_a == 0 and err_b == 0
    np.testing.assert_array_equal(fe_a, fe_b)
    np.testing.assert_array_equal(Ke_a, Ke_b)
    np.testing.assert_array_equal(sdv_a, sdv_b)

    # Consistent FD Jacobian holding committed SDV fixed (`sdvs_committed.copy()` per perturbation).
    Kfd = _fd_jacobian(
        compute_cpe4h_element_numba, coords, u_step2, MAT_HYPER_VISCOELASTIC, props, sdvs_base=sdvs_committed
    )
    fd_rel = float(np.linalg.norm(Ke_a - Kfd) / np.linalg.norm(Kfd))
    asym_rel = float(np.linalg.norm(Ke_a - Ke_a.T) / np.linalg.norm(Ke_a))
    assert fd_rel < 1e-8, f"MAT_HYPER_VISCOELASTIC FD tangent mismatch: {fd_rel:.3e}"
    assert asym_rel < 1e-12, f"MAT_HYPER_VISCOELASTIC asymmetry: {asym_rel:.3e}"


@pytest.mark.parametrize(
    "label,mat_type,p_init",
    [
        ("NEOHOOKEAN", MAT_HYPERELASTIC_NEOHOOKEAN, [0.01667779, 8.33333333]),
        ("ARRUDA_BOYCE", MAT_HYPERELASTIC_ARRUDA_BOYCE, [0.16785, 3.0, 8.3333]),
        ("YEOH", MAT_HYPERELASTIC_YEOH, [0.00834, 0.001, 0.0001, 0.24, 0.0, 0.0]),
        ("MOONEY_RIVLIN", MAT_HYPERELASTIC_MOONEY_RIVLIN, [0.006, 0.002, 0.24]),
        ("OGDEN", MAT_HYPERELASTIC_OGDEN, [1.0, 0.24, 0.0167, 2.0]),
        ("POLYNOMIAL", MAT_HYPERELASTIC_POLYNOMIAL, [0.006, 0.002, 0.001, 0.0005, 0.0002, 0.24, 0.0]),
        ("MARLOW", MAT_HYPERELASTIC_MARLOW, [0.00834, 0.001, 0.0001, 0.24, 0.0, 0.0]),
        ("HYPER_VISCOELASTIC", MAT_HYPER_VISCOELASTIC, [1.0, 0.01667779, 8.33333333, 0.0, 1.0, 0.2, 3.33]),
    ],
)
def test_cpe4h_all_hyperelastic_models_fd_and_symmetry(label: str, mat_type: int, p_init: list[float]):
    """All 8 hyperelastic material branches routed through CPE4H/CPE4H_CR must give exact symmetric tangents."""
    props = np.zeros(64, dtype=np.float64)
    props[:len(p_init)] = p_init
    coords = np.array([[0.0, 0.0], [0.5, 0.0], [0.52, 0.032], [0.01, 0.03]], dtype=np.float64)
    th = math.radians(38.5)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)
    u_loc = np.array([0.0, 0.0, 0.02, -0.003, 1.37 * 0.03 + 0.01, 0.004, 1.37 * 0.03, -0.002], dtype=np.float64)
    u_rot = np.zeros(8, dtype=np.float64)
    for a in range(4):
        u_rot[2 * a:2 * a + 2] = R @ (coords[a] + u_loc[2 * a:2 * a + 2]) - coords[a]

    sdvs0 = np.zeros((4, 42), dtype=np.float64)
    _, Ke, err = compute_cpe4h_cr_element_numba(coords, u_rot, mat_type, props, sdvs0.copy(), 1.0, None)
    assert err == 0

    Kfd = _fd_jacobian(
        compute_cpe4h_cr_element_numba, coords, u_rot, mat_type, props, sdvs_base=sdvs0
    )
    fd_rel = float(np.linalg.norm(Ke - Kfd) / np.linalg.norm(Kfd))
    asym_rel = float(np.linalg.norm(Ke - Ke.T) / np.linalg.norm(Ke))
    assert fd_rel < 1e-8, f"{label}: FD tangent error {fd_rel:.3e}"
    assert asym_rel < 1e-12, f"{label}: symmetry error {asym_rel:.3e}"
