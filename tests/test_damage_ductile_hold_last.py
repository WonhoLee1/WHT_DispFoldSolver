# -*- coding: utf-8 -*-
"""Ductile damage material (MAT_J2_DUCTILE_DAMAGE) with a *PLASTIC table: hardening is
linear up to the table's last plastic strain and holds the last yield stress beyond it,
as Abaqus does. Tables whose points do not lie on one straight line stay refused."""
import numpy as np
import pytest

from dispsolver.material3d.numba_materials import material_dispatch_3d, MAT_J2_DUCTILE_DAMAGE

E, NU, SY0, H, EP_LAST = 200000.0, 0.3, 250.0, 2000.0, 0.01
SY_LAST = SY0 + H * EP_LAST  # 270


def _props(ep_last=EP_LAST):
    # constant fracture strain far beyond the loading, so no damage initiates
    props = np.zeros(64, dtype=np.float64)
    props[:17] = [E, NU, SY0, H, 0, 10.0, 0, 0, 0, 0, 1.0, 1.0, 0, 20.0, 20.0, 1000.0, 1.0]
    props[17] = ep_last
    return props


def _uniax(e):
    return np.array([e, -NU * e, -NU * e, 0.0, 0.0, 0.0], dtype=np.float64)


def _call(props, E_voigt, sdv):
    return material_dispatch_3d(MAT_J2_DUCTILE_DAMAGE, props, sdv, E_voigt, np.eye(3), 1.0, 1.0)


def _mises(S):
    tr = (S[0] + S[1] + S[2]) / 3.0
    s = np.array([S[0] - tr, S[1] - tr, S[2] - tr])
    return float(np.sqrt(1.5 * (s @ s + 2.0 * (S[3] ** 2 + S[4] ** 2 + S[5] ** 2))))


def _fd(props, E_voigt, sdv, h=1e-8):
    _, C0, _, err = _call(props, E_voigt, sdv)
    assert err == 0
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(3):
        d = rng.standard_normal(6) * h
        Sp, _, _, _ = _call(props, E_voigt + d, sdv)
        Sm, _, _, _ = _call(props, E_voigt - d, sdv)
        ds = Sp - Sm
        worst = max(worst, float(np.linalg.norm(ds - C0 @ (2 * d)) / np.linalg.norm(ds)))
    return worst


def test_yield_stress_follows_table_then_holds_last():
    props = _props()
    sdv = np.zeros(10)
    passed_last = False
    for k in range(1, 31):
        S, _, sdv, err = _call(props, _uniax(0.001 * k), sdv)
        assert err == 0
        assert sdv[9] == 0.0
        if sdv[6] > 0.0:
            np.testing.assert_allclose(_mises(S), SY0 + H * min(sdv[6], EP_LAST), rtol=1e-10)
        passed_last = passed_last or sdv[6] > EP_LAST
    assert passed_last
    np.testing.assert_allclose(_mises(S), SY_LAST, rtol=1e-10)


def test_one_step_crossing_the_last_point():
    S, _, sdv, err = _call(_props(), _uniax(0.03), np.zeros(10))
    assert err == 0
    assert sdv[6] > EP_LAST
    np.testing.assert_allclose(_mises(S), SY_LAST, rtol=1e-10)


def test_no_table_end_keeps_linear_hardening():
    # props[17] = 0 (no table end, e.g. a hand-built np.zeros(64) array) or absent
    # keeps the unbounded linear law
    S, _, sdv, _ = _call(_props(ep_last=0.0), _uniax(0.03), np.zeros(10))
    np.testing.assert_allclose(_mises(S), SY0 + H * sdv[6], rtol=1e-10)
    S13, _, sdv13, _ = _call(_props()[:13].copy(), _uniax(0.03), np.zeros(10))
    np.testing.assert_allclose(_mises(S13), SY0 + H * sdv13[6], rtol=1e-10)


def test_tangent_fd_on_the_flat_branch_and_across_the_last_point():
    props = _props()
    _, _, hist_flat, _ = _call(props, _uniax(0.02), np.zeros(10))
    assert hist_flat[6] > EP_LAST
    assert _fd(props, _uniax(0.025), hist_flat) < 1e-6
    _, _, hist_hard, _ = _call(props, _uniax(0.005), np.zeros(10))
    assert 0.0 < hist_hard[6] < EP_LAST
    _, _, after, _ = _call(props, _uniax(0.02), hist_hard)
    assert after[6] > EP_LAST
    assert _fd(props, _uniax(0.02), hist_hard) < 1e-6


def _material(table):
    from dispsolver.model.material import Material
    mat = Material(name="Dmg")
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=table)
    mat.DamageInitiation(type="DUCTILE", table=((0.02,),))
    mat.DamageEvolution(type="ENERGY_LINEAR", Gf=1.0, L=1.0)
    return mat


def test_two_point_and_straight_tables_pack_the_last_plastic_strain():
    from dispsolver.material.resolve import resolve_material
    mid, props = resolve_material(_material([(SY0, 0.0), (SY_LAST, EP_LAST)]), 3)
    assert mid == MAT_J2_DUCTILE_DAMAGE
    np.testing.assert_allclose(props[2:4], [SY0, H], rtol=1e-12)
    assert props[17] == EP_LAST
    mid, props = resolve_material(_material([(SY0, 0.0), (SY0 + H * 0.01, 0.01), (SY0 + H * 0.03, 0.03)]), 3)
    assert mid == MAT_J2_DUCTILE_DAMAGE
    np.testing.assert_allclose(props[3], H, rtol=1e-12)
    assert props[17] == 0.03


def test_bent_table_is_refused():
    from dispsolver.material.resolve import resolve_material
    with pytest.raises(NotImplementedError, match="not one straight"):
        resolve_material(_material([(SY0, 0.0), (SY0 + H * 0.01, 0.01), (SY0 + H * 0.01 + 5.0, 0.03)]), 3)


def test_flat_table_is_accepted_and_equal_strain_rows_are_refused():
    from dispsolver.material.resolve import resolve_material
    mid, props = resolve_material(_material([(SY0, 0.0), (SY0, 0.0), (SY0, 0.05)]), 3)
    assert mid == MAT_J2_DUCTILE_DAMAGE
    assert props[3] == 0.0
    with pytest.raises(NotImplementedError, match="not one straight"):
        resolve_material(_material([(SY0, 0.0), (SY_LAST, 0.0)]), 3)
