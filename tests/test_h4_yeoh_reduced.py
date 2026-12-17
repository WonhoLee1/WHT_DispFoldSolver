# H4: YEOH table parsing (d1 must not be C30) and REDUCED POLYNOMIAL representation.
# Regression for the A8 session hyperelastic family rewrite (t12 handoff, 추가 2/H4).
import numpy as np
import pytest

from dispsolver.model.material import Material
from dispsolver.material.catalog import material_id, pack_props
from dispsolver.material3d.numba_materials import (
    material_dispatch_3d,
    MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_HYPERELASTIC_ARRUDA_BOYCE,
    MAT_YEOH,
    _neohookean_pk2_voigt,
    _arruda_boyce_pk2_voigt,
)


def _mat(model, **kw):
    m = Material(name="H4")
    m.Hyperelastic(model, **kw)
    return m


def test_yeoh_table_d1_is_row3_not_c30():
    """Direct table call: d1 must come from row[3]; the old parser read
    d1 = row[2] (= C30) and the later setdefault could not override it."""
    m = _mat("YEOH", table=((0.1, 0.02, 0.003, 0.01, 0.0, 0.0),))
    h = m.hyperelastic
    assert h["c10"] == 0.1 and h["c20"] == 0.02 and h["c30"] == 0.003
    assert h["d1"] == 0.01 and h["d2"] == 0.0 and h["d3"] == 0.0
    assert material_id(m) == MAT_YEOH
    p = pack_props(m)
    assert p[:6] == pytest.approx([0.1, 0.02, 0.003, 0.01, 0.0, 0.0])


def test_reduced_polynomial_n2_is_yeoh_with_c30_zero():
    m = _mat("REDUCED_POLYNOMIAL", n=2, table=((0.1, 0.02, 0.01, 0.0),))
    assert material_id(m) == MAT_YEOH
    p = pack_props(m)
    assert p[0] == pytest.approx(0.1) and p[1] == pytest.approx(0.02)
    assert p[2] == 0.0 and p[3] == pytest.approx(0.01) and p[4] == pytest.approx(0.0)


def test_reduced_polynomial_n1_is_neo_hookean():
    m = _mat("REDUCED_POLYNOMIAL", n=1, table=((0.1, 0.01),))
    assert material_id(m) == MAT_HYPERELASTIC_NEOHOOKEAN
    p = pack_props(m)
    assert p[0] == pytest.approx(0.2)      # mu = 2*C10
    assert p[1] == pytest.approx(200.0)    # K = 2/D1


def test_reader_reduced_polynomial_n1_maps_to_neo_hookean():
    """The keyword reader maps REDUCED POLYNOMIAL N=1 to the Neo-Hooke model."""
    from dispsolver.io.abaqus_reader import read_inp
    deck = "*MATERIAL, NAME=M\n*HYPERELASTIC, REDUCED POLYNOMIAL, N=1\n0.1, 0.01\n"
    model = read_inp(deck, strict=False)
    mat = model.materials["M"]
    h = mat.hyperelastic
    assert material_id(mat) == MAT_HYPERELASTIC_NEOHOOKEAN
    assert h["c10"] == pytest.approx(0.1) and h["d1"] == pytest.approx(0.01)


# --- H3: ONE kernel layout per model, the old value-shape guessing is gone ---

def test_nh_kernel_layout_is_mu_K():
    """The old decoder read (mu=2, K=0.4) as [E, nu]; it must now decode as-is."""
    E6 = np.array([0.01, -0.005, 0.003, 0.002, 0.0, 0.0])
    props = np.zeros(64); props[0] = 2.0; props[1] = 0.4
    S, _, _, err = material_dispatch_3d(MAT_HYPERELASTIC_NEOHOOKEAN, props, np.zeros(0), E6, np.eye(3), 1.0, 1.0)
    assert err == 0
    assert S == pytest.approx(_neohookean_pk2_voigt(E6, 2.0, 0.4), abs=1e-14)


def test_ab_kernel_layout_is_mu_lambda_m_K():
    """The old decoder read props[2]=0.4 as D=0.4 (K=2/D=10); it must now be K."""
    E6 = np.array([0.01, -0.005, 0.003, 0.002, 0.0, 0.0])
    props = np.zeros(64); props[0] = 1.0; props[1] = 3.0; props[2] = 0.4
    S, _, _, err = material_dispatch_3d(MAT_HYPERELASTIC_ARRUDA_BOYCE, props, np.zeros(0), E6, np.eye(3), 1.0, 1.0)
    assert err == 0
    assert S == pytest.approx(_arruda_boyce_pk2_voigt(E6, 1.0, 3.0, 0.4), abs=1e-14)
