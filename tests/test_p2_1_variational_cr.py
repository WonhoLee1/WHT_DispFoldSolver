"""P2-1 Stage B T6 RED tests: variational co-rotational wrapper (PRD §9.2 R6, seam S6).

For every 4-node 2D CR element (CPE4_CR, CPE4I_CR, CPE4H_CR non-hyperelastic,
CPE4R_CR, CPE4IH_CR) under rigid rotation + deformation:

- central-FD tangent match <= 1e-7 (relative Frobenius, h = 1e-7)
- symmetry, sum of forces = 0, sum of moments = 0 (relative)
- whole-motion rigid-rotation covariance: f(R x) = R f(x) per node
- pure rigid rotation (no deformation) -> zero force
- J2 plasticity history state: tangent still matches FD with non-trivial SDVs

Hyperelastic CPE4H_CR keeps its Stage A total-Lagrangian bypass and is
characterized here only for frame invariance / zero rigid force.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from dispsolver.element2d.cpe4_cr_numba import compute_cpe4_cr_element_numba
from dispsolver.element2d.cr_wrapper_2d import (
    compute_cpe4h_cr_element_numba,
    compute_cpe4i_cr_element_numba,
    compute_cpe4ih_cr_element_numba,
    compute_cpe4r_cr_element_numba,
)
from dispsolver.element2d.cpe4i_numba import compute_cpe4i_element_numba
from dispsolver.material.resolve import resolve_material

COORDS = np.array(
    [[0.0, 0.0], [0.52, 0.03], [0.49, 0.085], [-0.02, 0.06]], dtype=np.float64
)
U_DEF = np.array(
    [[0.0, 0.0], [0.015, 0.008], [0.022, 0.012], [-0.004, 0.005]], dtype=np.float64
)
THETA = math.radians(40.0)
R40 = np.array(
    [[math.cos(THETA), -math.sin(THETA)], [math.sin(THETA), math.cos(THETA)]],
    dtype=np.float64,
)
X_ROT = (COORDS + U_DEF) @ R40.T + np.array([1.2, -0.7])
U_ELEM = (X_ROT - COORDS).reshape(8).copy()

FD_TOL = 1e-7
H_FD = 1e-7


def _elastic_props(E: float, nu: float) -> np.ndarray:
    mat_id, props = resolve_material({"type": "ELASTIC", "E": E, "nu": nu}, dim=2)
    assert mat_id == 0, f"expected linear-elastic mat_id 0, got {mat_id}"
    props = np.asarray(props, dtype=np.float64)
    if props.size < 24:
        props = np.pad(props, (0, 24 - props.size))
    return props


def _plastic_props(E: float, nu: float, sy: float, H: float):
    mat_id, props = resolve_material(
        {"type": "J2_PLASTICITY", "E": E, "nu": nu, "yield_stress": sy, "hardening": H}, dim=2
    )
    props = np.asarray(props, dtype=np.float64)
    if props.size < 24:
        props = np.pad(props, (0, 24 - props.size))
    return mat_id, props


def _eval(fn, coords, u, mat_id, props, sdvs, dt=1.0):
    """One element evaluation. `sdvs` is passed through (mutated in place by the
    kernel) so callers that build history states see the written-back SDVs; the
    FD helper copies it itself before every trial call."""
    return fn(np.ascontiguousarray(coords, dtype=np.float64),
              np.ascontiguousarray(u, dtype=np.float64), mat_id, props, sdvs, dt, None)


def _fd_jacobian(fn, coords, u, mat_id, props, sdvs, h=H_FD) -> np.ndarray:
    """Central FD Jacobian of the force w.r.t. u_elem (fixed start-of-increment sdvs)."""
    Kfd = np.zeros((len(u), len(u)), dtype=np.float64)
    for j in range(len(u)):
        up = u.copy()
        um = u.copy()
        up[j] += h
        um[j] -= h
        fp, _, _ = _eval(fn, coords, up, mat_id, props, sdvs.copy())
        fm, _, _ = _eval(fn, coords, um, mat_id, props, sdvs.copy())
        Kfd[:, j] = (fp - fm) / (2.0 * h)
    return Kfd


def _relative_err(K: np.ndarray, Kref: np.ndarray) -> float:
    return float(np.linalg.norm(K - Kref) / max(np.linalg.norm(Kref), 1e-30))


def _check_variational(fn, mat_id, props, sdvs_start, label: str):
    """All evaluations start from the SAME copied state (a plasticity kernel
    writes its converged state back into the array it is handed)."""
    sdvs = sdvs_start.copy()
    fe, Ke, err = _eval(fn, COORDS, U_ELEM, mat_id, props, sdvs)
    assert err == 0, f"{label}: element error {err}"
    Kfd = _fd_jacobian(fn, COORDS, U_ELEM, mat_id, props, sdvs_start)
    fd_err = _relative_err(Ke, Kfd)
    assert fd_err <= FD_TOL, f"{label}: K vs central FD = {fd_err:.3e} > {FD_TOL}"
    asym = _relative_err(Ke, Ke.T)
    assert asym <= 1e-12, f"{label}: tangent asymmetry {asym:.3e} > 1e-12"

    f_xy = fe.reshape(4, 2)
    f_scale = max(float(np.linalg.norm(fe)), 1e-30)
    f_sum = float(np.linalg.norm(f_xy.sum(axis=0))) / f_scale
    assert f_sum <= 1e-12, f"{label}: force sum imbalance {f_sum:.3e} > 1e-12"
    m_sum = abs(float(np.sum(X_ROT[:, 0] * f_xy[:, 1] - X_ROT[:, 1] * f_xy[:, 0])))
    m_sum /= max(float(np.linalg.norm(fe) * np.linalg.norm(X_ROT)), 1e-30)
    assert m_sum <= 1e-12, f"{label}: moment sum imbalance {m_sum:.3e} > 1e-12"

    # Whole-motion rigid rotation covariance: rotate the deformed motion by R40 again.
    x_rot2 = X_ROT @ R40.T + np.array([-0.4, 0.9])
    u2 = (x_rot2 - COORDS).reshape(8)
    fe2, _, err2 = _eval(fn, COORDS, u2, mat_id, props, sdvs_start.copy())
    assert err2 == 0, f"{label}: rotated element error {err2}"
    fe2_xy = fe2.reshape(4, 2)
    f_cov = float(np.linalg.norm(fe2_xy - f_xy @ R40.T) / f_scale)
    assert f_cov <= 1e-12, f"{label}: force rotation covariance {f_cov:.3e} > 1e-12"

    # Pure rigid rotation -> zero force (state without residual stress), or a
    # rotation-COVARIANT force (a plastic history freezes a per-GP residual
    # stress: f_loc(u_loc=0) != 0). Covariance is with the RELATIVE rotation
    # between the two motions (the same rule the deformed covariance follows):
    # motion2 = motion1 rotated further by R40, so f2 must be R40 f1.
    x_pure = COORDS @ R40.T + np.array([2.5, -1.3])
    u_rbm = (x_pure - COORDS).reshape(8)
    f_rbm, _, err3 = _eval(fn, COORDS, u_rbm, mat_id, props, sdvs_start.copy())
    assert err3 == 0, f"{label}: pure-rotation element error {err3}"
    rbm = float(np.linalg.norm(f_rbm)) / f_scale
    if float(np.linalg.norm(sdvs_start)) == 0.0:
        assert rbm <= 1e-12, f"{label}: pure rigid rotation force (rel) {rbm:.3e} > 1e-12"
    else:
        Q2 = R40 @ R40  # motion2 = RBM by 2*40deg; relative to motion1 this is R40
        x_pure2 = COORDS @ Q2.T + np.array([-1.1, 0.6])
        f_rbm2, _, err4 = _eval(fn, COORDS, (x_pure2 - COORDS).reshape(8), mat_id, props, sdvs_start.copy())
        assert err4 == 0, f"{label}: rotated pure-rotation element error {err4}"
        cov_rbm = float(np.linalg.norm(f_rbm2.reshape(4, 2) - f_rbm.reshape(4, 2) @ R40.T)
                        / max(float(np.linalg.norm(f_rbm)), 1e-30))
        assert cov_rbm <= 1e-12, f"{label}: pure-rotation force covariance {cov_rbm:.3e} > 1e-12"


ELEMENTS_ELASTIC = [
    ("CPE4I_CR", compute_cpe4i_cr_element_numba),
    ("CPE4H_CR", compute_cpe4h_cr_element_numba),
    ("CPE4R_CR", compute_cpe4r_cr_element_numba),
    ("CPE4IH_CR", compute_cpe4ih_cr_element_numba),
    ("CPE4_CR", compute_cpe4_cr_element_numba),
]

# Cores that cannot carry a plastic history at all (their kernel is elastic-only
# by catalog: KernelInfo.elastic_only, e.g. CPE4_CR hardcodes E/nu).
J2_CAPABLE = [
    ("CPE4I_CR", compute_cpe4i_cr_element_numba),
    ("CPE4H_CR", compute_cpe4h_cr_element_numba),
    ("CPE4R_CR", compute_cpe4r_cr_element_numba),
    ("CPE4IH_CR", compute_cpe4ih_cr_element_numba),
]


@pytest.mark.parametrize("label,fn", ELEMENTS_ELASTIC, ids=[n for n, _ in ELEMENTS_ELASTIC])
@pytest.mark.parametrize("E,nu", [(4000.0, 0.30), (70000.0, 0.22)])
def test_variational_cr_elastic(label, fn, E, nu):
    """Elastic 4-node CR elements: variational force/tangent under 40deg rotation + deformation."""
    props = _elastic_props(E, nu)
    sdvs = np.zeros((4, 8), dtype=np.float64)
    _check_variational(fn, 0, props, sdvs, f"{label} E={E:g}")


@pytest.mark.parametrize("label,fn", J2_CAPABLE, ids=[n for n, _ in J2_CAPABLE])
def test_variational_cr_j2_history(label, fn):
    """With a non-trivial J2 history state, K is still the Jacobian of f (fixed start sdvs)."""
    mat_id, props = _plastic_props(4000.0, 0.30, sy=80.0, H=400.0)
    # Build a genuine post-yield SDV state by evaluating the core on the sheared+rotated
    # motion once (strains ~0.2 >> yield), then reuse its history SDVs as the fixed
    # start-of-increment state every evaluation starts from.
    if fn is compute_cpe4_cr_element_numba:
        core = compute_cpe4_cr_element_numba
    elif fn is compute_cpe4i_cr_element_numba:
        core = compute_cpe4i_element_numba
    else:
        core = fn  # wrapper itself carries the history into sdvs on evaluation
    sdvs_hist = np.zeros((4, 8), dtype=np.float64)
    th_shear = math.radians(40.0)
    R_s = np.array([[math.cos(th_shear), -math.sin(th_shear)], [math.sin(th_shear), math.cos(th_shear)]])
    u_sh = np.zeros((4, 2), dtype=np.float64)
    u_sh[:, 0] = COORDS[:, 1]  # gamma = 1 simple shear
    x_sh = (COORDS + u_sh) @ R_s.T + np.array([1.2, -0.7])
    _, _, err = _eval(core, COORDS, (x_sh - COORDS).reshape(8), mat_id, props, sdvs_hist)
    assert err == 0, f"{label}: history-build core error {err}"
    assert np.linalg.norm(sdvs_hist) > 0.0, f"{label}: history SDVs unexpectedly zero"
    _check_variational(fn, mat_id, props, sdvs_hist, f"{label} J2-history")


def test_cpe4_cr_is_elastic_only_characterization():
    """Characterization: the CPE4_CR kernel hardcodes linear elasticity (catalog
    elastic_only=True), so it carries no plastic history -- mat_type and SDVs are ignored."""
    mat_id, props = _plastic_props(4000.0, 0.30, sy=80.0, H=400.0)
    sdvs = np.zeros((4, 8), dtype=np.float64)
    fe, Ke, err = _eval(compute_cpe4_cr_element_numba, COORDS, U_ELEM, mat_id, props, sdvs)
    assert err == 0
    assert float(np.linalg.norm(sdvs)) == 0.0, "CPE4_CR unexpectedly wrote SDVs"
    elastic = _elastic_props(4000.0, 0.30)
    fe_el, _, _ = _eval(compute_cpe4_cr_element_numba, COORDS, U_ELEM, 0, elastic, np.zeros((4, 8)))
    np.testing.assert_allclose(fe, fe_el, rtol=0.0, atol=0.0)


def test_cpe4h_cr_hyperelastic_bypass_unchanged_characterization():
    """Characterization: hyperelastic CPE4H_CR stays on the Stage A TL path (frame invariant)."""
    mat_id, props = resolve_material(
        {"type": "NEOHOOKEAN", "c10": 8.3388926e-3, "d1": 0.24, "nu": 0.499}, dim=3
    )
    props = np.asarray(props, dtype=np.float64)
    if props.size < 24:
        props = np.pad(props, (0, 24 - props.size))
    sdvs = np.zeros((4, 8), dtype=np.float64)
    fe, Ke, err = _eval(compute_cpe4h_cr_element_numba, COORDS, U_ELEM, mat_id, props, sdvs)
    assert err == 0, "hyperelastic CPE4H_CR element error"
    Kfd = _fd_jacobian(compute_cpe4h_cr_element_numba, COORDS, U_ELEM, mat_id, props, sdvs)
    assert _relative_err(Ke, Kfd) <= FD_TOL, (
        f"hyperelastic bypass FD {_relative_err(Ke, Kfd):.3e} > {FD_TOL}"
    )
    x_rot2 = X_ROT @ R40.T + np.array([0.3, 0.5])
    fe2, _, err2 = _eval(
        compute_cpe4h_cr_element_numba, COORDS, (x_rot2 - COORDS).reshape(8), mat_id, props, sdvs
    )
    assert err2 == 0
    cov = float(np.linalg.norm(fe2.reshape(4, 2) - fe.reshape(4, 2) @ R40.T)
                / max(float(np.linalg.norm(fe)), 1e-30))
    assert cov <= 1e-12, f"hyperelastic bypass covariance {cov:.3e} > 1e-12"
    x_pure = COORDS @ R40.T + np.array([1.0, 2.0])
    f_rbm, _, err3 = _eval(
        compute_cpe4h_cr_element_numba, COORDS, (x_pure - COORDS).reshape(8), mat_id, props, sdvs
    )
    assert err3 == 0
    assert float(np.linalg.norm(f_rbm)) <= 1e-12 * max(float(np.linalg.norm(fe)), 1e-30)
