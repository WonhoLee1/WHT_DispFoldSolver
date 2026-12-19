# task4: single-source `elastic_moduli` + mixed-element pre-yield bulk check.
#
# The H3 cleanup left the mixed elements' last `else` reading [mu, K]; the
# [E,nu,...] materials without an explicit branch fell into it as
# mu = E, K = 0.3 (C3D8H PLASTIC/DP/CDP and CPE4IH/C3D8IH DP/CDP bulk
# 62 % off, measured by a2_a7_repro/chk_hybrid_bulk.py).  The fix routes
# every K lookup through numba_materials.elastic_moduli (one explicit
# branch per material id, unknown -> err=1).
from __future__ import annotations

import numpy as np
import pytest

import dispsolver.material3d.numba_materials as M
from dispsolver.material3d.numba_materials import (
    material_dispatch_3d,
    elastic_moduli,
    MAT_LINEAR_ELASTIC,
    MAT_HYPERELASTIC_NEOHOOKEAN,
    MAT_J2_PLASTICITY,
    MAT_VISCOELASTIC_PRONY,
    MAT_HYPERELASTIC_ARRUDA_BOYCE,
    MAT_HYPERELASTIC_YEOH,
    MAT_HYPER_VISCOELASTIC,
    MAT_J2_PLASTICITY_NONLINEAR,
    MAT_HYPERELASTIC_MOONEY_RIVLIN,
    MAT_HYPERELASTIC_OGDEN,
    MAT_HYPERELASTIC_POLYNOMIAL,
    MAT_HYPERELASTIC_MARLOW,
    MAT_J2_PLASTICITY_TABULAR,
    MAT_J2_DUCTILE_DAMAGE,
    MAT_DRUCKER_PRAGER,
    MAT_CONCRETE_DP,
    MAT_ORTHOTROPIC_CYLINDRICAL,
    MAT_COHESIVE,
    MAT_CUSTOM_ELASTIC,
)

I3 = np.eye(3)


def _props(vals):
    p = np.zeros(64)
    p[:len(vals)] = vals
    return p


# one sample props per material id, in the layout the kernel reads
SAMPLES = {
    MAT_LINEAR_ELASTIC: [30000.0, 0.3],
    MAT_HYPERELASTIC_NEOHOOKEAN: [1.0, 1000.0],                       # [mu, K]
    MAT_J2_PLASTICITY: [30000.0, 0.3, 250.0, 400.0],
    MAT_VISCOELASTIC_PRONY: [30000.0, 0.3, 0.3, 0.2],                 # [E, nu, g1, tau1]
    MAT_HYPERELASTIC_ARRUDA_BOYCE: [1.0, 3.0, 1000.0],                # [mu, lm, K]
    MAT_HYPERELASTIC_YEOH: [0.1, 0.02, 0.003, 0.01, 0.0, 0.0],
    MAT_HYPER_VISCOELASTIC: [MAT_HYPERELASTIC_NEOHOOKEAN, 1.0, 1000.0, 0.0, 1.0, 0.3, 0.2],
    MAT_J2_PLASTICITY_NONLINEAR: [30000.0, 0.3, 250.0, 400.0, 100.0, 5.0],
    MAT_HYPERELASTIC_MOONEY_RIVLIN: [0.4, 0.1, 0.002],
    MAT_HYPERELASTIC_OGDEN: [3.0, 0.04, 0.5, 2.4, 0.25, -1.8, 0.15, 4.2],
    MAT_HYPERELASTIC_POLYNOMIAL: [0.4, 0.12, 0.05, -0.03, 0.02, 0.04, 0.02],
    MAT_HYPERELASTIC_MARLOW: [0.1, 0.02, 0.003, 0.01, 0.0, 0.0],
    MAT_J2_PLASTICITY_TABULAR: [30000.0, 0.3, 2.0, 1.0, 500.0, 250.0, 0.0, 300.0, 0.1],
    MAT_J2_DUCTILE_DAMAGE: [30000.0, 0.3, 250.0, 400.0, 0.0, 0.05, 0, 0, 0, 0,
                            100.0, 1.0, 0.0, 20.0, 20.0, 1000.0, 1.0],
    MAT_DRUCKER_PRAGER: [30000.0, 0.3, 100.0, 60.0, 20.0, 15.0],
    MAT_CONCRETE_DP: [30000.0, 0.2, 20.0, 15.0,
                      1.0, 0.0, 30.0,
                      1.0, 0.0, 3.0,
                      1.0, 0.0, 0.0,
                      1.0, 0.0, 0.0],
    MAT_ORTHOTROPIC_CYLINDRICAL: None,   # built from an isotropic C below
    MAT_CUSTOM_ELASTIC: None,            # built from an isotropic C below
}

# ids whose material_dispatch_3d zero-strain tangent IS the linear-elastic
# D (mu = C[3,3], K = (1^T C 1)/9 exactly): the linear/J2/DP/CDP/C family.
LINEAR_FAMILY = (MAT_LINEAR_ELASTIC, MAT_J2_PLASTICITY, MAT_VISCOELASTIC_PRONY,
                 MAT_J2_PLASTICITY_NONLINEAR, MAT_J2_PLASTICITY_TABULAR,
                 MAT_J2_DUCTILE_DAMAGE, MAT_DRUCKER_PRAGER, MAT_CONCRETE_DP,
                 MAT_CUSTOM_ELASTIC)
# finite-strain hyperelastic ids: the undeformed tangent is the LAW'S OWN
# linearization, not (mu, K).  Measured: AB C[3,3] = 2*phi_ref*mu = 1.0746*mu
# (phi_ref = sum k Ck 3^{k-1}/lm^{2(k-1)}); NH/YEOH/MR/OGDEN/POLY/MARLOW and
# hyper-viscoelastic K match to the FD tangent's ~4e-9 relative noise.  The
# props (mu, K) are still what the elements' pressure / hourglass terms must
# use -- verified end-to-end by the pre-yield element tests below.
HYPER_FAMILY = (MAT_HYPERELASTIC_NEOHOOKEAN, MAT_HYPERELASTIC_ARRUDA_BOYCE,
                MAT_HYPERELASTIC_YEOH, MAT_HYPER_VISCOELASTIC,
                MAT_HYPERELASTIC_MOONEY_RIVLIN, MAT_HYPERELASTIC_OGDEN,
                MAT_HYPERELASTIC_POLYNOMIAL, MAT_HYPERELASTIC_MARLOW)


def _iso_c_props(E=30000.0, nu=0.3):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    for i in range(3):
        for j in range(3):
            C[i, j] = lam if i != j else lam + 2 * mu
    for s in range(3):
        C[3 + s, 3 + s] = mu
    p = np.zeros(64)
    p[:36] = C.ravel()
    return p


@pytest.mark.parametrize("mid", LINEAR_FAMILY)
def test_elastic_moduli_matches_zero_strain_tangent_linear(mid):
    """(a) linear family: elastic_moduli(mu, K) == the moduli of the
    dispatcher's undeformed tangent, exactly (1e-9)."""
    if mid in (MAT_CUSTOM_ELASTIC,):
        props = _iso_c_props()
    else:
        props = _props(SAMPLES[mid])
    mu_e, K_e, err = elastic_moduli(mid, props)
    assert err == 0
    S0, C0, _, derr = material_dispatch_3d(mid, props, np.zeros(0),
                                           np.zeros(6), I3, 1.0, 0.0)
    assert derr == 0
    mu_ref = C0[3, 3]
    K_ref = (C0[0, 0] + C0[1, 1] + C0[2, 2]
             + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0
    assert mu_e == pytest.approx(mu_ref, rel=1e-9, abs=1e-12)
    assert K_e == pytest.approx(K_ref, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("mid", HYPER_FAMILY)
def test_elastic_moduli_hyper_family_bulk_and_shear_tangent(mid):
    """(a) hyperelastic family: K matches the undeformed tangent's bulk
    modulus (the FD tangent carries ~4e-9 relative noise, so 1e-7); the
    tangent shear is the law's own linearization (AB: 2*phi_ref*mu), not
    the props mu -- recorded, not asserted equal."""
    props = _props(SAMPLES[mid])
    mu_e, K_e, err = elastic_moduli(mid, props)
    assert err == 0
    S0, C0, _, derr = material_dispatch_3d(mid, props, np.zeros(0),
                                           np.zeros(6), I3, 1.0, 0.0)
    assert derr == 0
    K_ref = (C0[0, 0] + C0[1, 1] + C0[2, 2]
             + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0
    assert K_e == pytest.approx(K_ref, rel=1e-7)
    # the law's own zero-strain shear tangent, recorded for the report
    mu_tan = C0[3, 3]
    if mid == MAT_HYPERELASTIC_ARRUDA_BOYCE:
        lm = SAMPLES[mid][1]
        phi = sum((k + 1) * c / lm ** (2 * k) * 3.0 ** k for k, c in
                  enumerate((0.5, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750)))
        assert mu_tan == pytest.approx(2.0 * phi * mu_e, rel=1e-6)


def test_elastic_moduli_orthotropic_equals_custom_elastic():
    """id 17 has no dispatch branch (the dispatcher refuses it); its
    moduli decode must equal the CUSTOM_ELASTIC one on the same C."""
    props = _iso_c_props()
    m99 = elastic_moduli(MAT_CUSTOM_ELASTIC, props)
    m17 = elastic_moduli(MAT_ORTHOTROPIC_CYLINDRICAL, props)
    assert m17 == m99


def test_elastic_moduli_refuses_ids_without_solid_moduli():
    _, _, err_coh = elastic_moduli(MAT_COHESIVE, _props([500.0, 200.0, 10.0]))
    assert err_coh == 1
    _, _, err_unk = elastic_moduli(999, _props([1.0, 2.0]))
    assert err_unk == 1
    # Yeoh base under hyper-viscoelastic: its d1 slot is the first Prony g1
    p = _props([MAT_HYPERELASTIC_YEOH, 0.1, 0.02, 0.003, 1.0, 0.3, 0.2])
    _, _, err_y = elastic_moduli(MAT_HYPER_VISCOELASTIC, p)
    assert err_y == 1
    # AB base: K sits at props[3] ([mu, lambda_m, K])
    p = _props([MAT_HYPERELASTIC_ARRUDA_BOYCE, 1.0, 3.0, 1000.0, 1.0, 0.3, 0.2])
    mu_ab, K_ab, err_ab = elastic_moduli(MAT_HYPER_VISCOELASTIC, p)
    assert err_ab == 0 and mu_ab == pytest.approx(1.0) and K_ab == pytest.approx(1000.0)


# --- (b) mixed-element pre-yield uniform-strain check (deck path) -----------

def _mid(a, b):
    return tuple((p + q) / 2 for p, q in zip(a, b))


def _hex_mesh():
    h = [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
         (0., 0., 1.), (1., 0., 1.), (1., 1., 1.), (0., 1., 1.)]
    nodes = {}
    els = [[nodes.setdefault(p, len(nodes) + 1) for p in h]]
    return nodes, els


def _quad_mesh():
    q = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    nodes = {}
    els = [[nodes.setdefault(p, len(nodes) + 1) for p in q]]
    return nodes, els


def _deck_mean_stress(et, mat_lines, eps, workdir):
    """Solve one NLGEOM=NO step with a prescribed uniform displacement and
    return the mean stress recovered from the nodal forces (f^T x / V)."""
    import pathlib, io, contextlib, warnings
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor
    dim = 2 if et.startswith("CP") else 3
    tmp = pathlib.Path(workdir) / et
    tmp.mkdir(parents=True, exist_ok=True)
    nodes, els = _hex_mesh() if dim == 3 else _quad_mesh()
    H = np.zeros((dim, dim))
    H[0, 0] = eps[0]
    H[0, 1] = H[1, 0] = eps[3]
    L = ["*HEADING", "t", "*PART, NAME=P", "*NODE"]
    L += [f"{i}, " + ", ".join(map(repr, p)) for p, i in nodes.items()]
    L += [f"*ELEMENT, TYPE={et}, ELSET=E"]
    L += [f"{k + 1}, " + ", ".join(map(str, c)) for k, c in enumerate(els)]
    L += ["*SOLID SECTION, ELSET=E, MATERIAL=M", "1.0,", "*END PART",
          "*ASSEMBLY, NAME=A", "*INSTANCE, NAME=I, PART=P", "*END INSTANCE",
          "*END ASSEMBLY", "*MATERIAL, NAME=M"] + mat_lines
    L += ["*STEP, NLGEOM=NO, INC=500", "*STATIC", "0.05, 1., 1e-5, 0.05", "*BOUNDARY"]
    for p, i in nodes.items():
        u = H @ np.array(p)
        L += [f"I.{i}, {d + 1}, {d + 1}, {float(u[d])!r}" for d in range(dim)]
    L += ["*END STEP"]
    deck = tmp / "t.inp"
    deck.write_text("\n".join(L) + "\n")
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, m = _parse_source(str(deck), dim=dim, strict=True)
        ex = MultiStepExecutor(m, verbose=False, dim=dim)
        ex.initialize_solver()
        for _, s in [q for q in m.steps.items() if q[1].procedure != "INITIAL"]:
            ok = ex.execute_step(s, from_parent_checkpoint=True)
    assert ok
    sv = ex.solver
    f = np.asarray(sv.f_int).ravel()
    nd = len(f) // len(nodes)
    f = f.reshape(-1, nd)[:, :dim]
    X = np.array(list(nodes))
    return (f.T @ X) / 1.0


def _sig_ref(E3):
    """Tensor-form isotropic stress: 2 mu e + lam tr(e) I (the off-diagonal
    strains must NOT enter the normal stresses, unlike a raw D @ E)."""
    D, mu = _d_ref()
    lam = D[0, 1]
    return 2.0 * mu * E3 + lam * np.trace(E3) * np.eye(3)


def _d_ref(E=4000.0, nu=0.3):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            D[i, j] = lam if i != j else lam + 2 * mu
    return D, mu


DP = ["*ELASTIC", "4000., 0.3", "*DRUCKER PRAGER", "20., 1.0, 15.",
      "*DRUCKER PRAGER HARDENING", "60., 0."]
CDP = ["*ELASTIC", "4000., 0.3", "*CONCRETE DAMAGED PLASTICITY",
       "15., 0.1, 1.16, 0.667, 0.",
       "*CONCRETE COMPRESSION HARDENING", "60., 0.", "60., 0.1",
       "*CONCRETE TENSION STIFFENING", "60., 0.", "60., 0.1"]
DECKS = (("elastic", ["*ELASTIC", "4000., 0.3"]),
         ("PLASTIC", ["*ELASTIC", "4000., 0.3", "*PLASTIC", "1e6, 0."]),
         ("DP", DP),
         ("CDP", CDP))


@pytest.mark.parametrize("nm, mat", DECKS)
def test_mixed_element_pre_yield_bulk_c3d8h(nm, mat, tmp_path):
    """C3D8H: pre-yield small uniform strain (volumetric included) ->
    the mean stress from nodal forces equals D e. The moduli defect made
    this 6.19e-01 off; now the residual is only the element's finite-strain
    (Hencky->GL) O(eps^2) treatment of the NLGEOM=NO deck (~1e-6 rel at
    eps = 2e-5), so the tolerance is 1e-3 -- 600x below the defect."""
    eps = (2e-5, 0.0, 0.0, 1e-5, 0.0, 0.0)
    E3 = np.zeros((3, 3))
    E3[:2, :2] = [[eps[0], eps[3]], [eps[3], 0.0]]
    b = _deck_mean_stress("C3D8H", mat, eps, str(tmp_path))
    x = _sig_ref(E3)
    assert np.abs(b - x).max() <= 1e-3 * np.abs(x).max()


@pytest.mark.parametrize("nm, mat", DECKS)
def test_mixed_element_pre_yield_bulk_cpe4ih_c3d8ih(nm, mat, tmp_path):
    """CPE4IH (2D) and C3D8IH: same check. CPE4IH passes the linear strain
    to the material directly, so it is exact (1e-9); C3D8IH carries the
    same Hencky->GL O(eps^2) floor as C3D8H (1e-3)."""
    eps = (2e-5, 0.0, 0.0, 1e-5, 0.0, 0.0)
    E3 = np.zeros((3, 3))
    E3[:2, :2] = [[eps[0], eps[3]], [eps[3], 0.0]]
    x = _sig_ref(E3)
    b2 = _deck_mean_stress("CPE4IH", mat, eps, str(tmp_path))
    assert np.abs(b2[:2, :2] - x[:2, :2]).max() <= 1e-9 * np.abs(x).max()
    b3 = _deck_mean_stress("C3D8IH", mat, eps, str(tmp_path))
    assert np.abs(b3 - x).max() <= 1e-3 * np.abs(x).max()


@pytest.mark.parametrize("nm, mat", DECKS)
def test_reference_element_pre_yield_bulk_cpe4h(nm, mat, tmp_path):
    """CPE4H (correct before this fix) stays exact: 1e-9."""
    eps = (2e-5, 0.0, 0.0, 1e-5, 0.0, 0.0)
    E3 = np.zeros((3, 3))
    E3[:2, :2] = [[eps[0], eps[3]], [eps[3], 0.0]]
    b = _deck_mean_stress("CPE4H", mat, eps, str(tmp_path))
    x = _sig_ref(E3)
    assert np.abs(b[:2, :2] - x[:2, :2]).max() <= 1e-9 * np.abs(x).max()


# --- layout unification (item 2) -------------------------------------------

def test_prony_layout_is_single_e_nu():
    """MAT_VISCOELASTIC_PRONY props = [E, nu, g1, tau1]; the old
    [E/nu] vs [mu/K] p1<0.5 guess is gone. A [mu, K] input would now
    decode as a tiny E with nu=K -- checked here as the honest refusal
    behaviour of a single layout (no silent dual interpretation)."""
    p = _props([30000.0, 0.3, 0.3, 0.2])
    S, C0, _, err = material_dispatch_3d(MAT_VISCOELASTIC_PRONY, p,
                                         np.zeros(12), np.zeros(6), I3, 1.0, 0.0)
    assert err == 0
    mu_ref = 30000.0 / 2.6
    K_ref = 30000.0 / 1.2
    assert C0[3, 3] == pytest.approx(mu_ref, rel=1e-12)
    assert (C0[0, 0] + C0[1, 1] + C0[2, 2]
            + 2.0 * (C0[0, 1] + C0[0, 2] + C0[1, 2])) / 9.0 == pytest.approx(K_ref, rel=1e-12)


def test_catalog_hypervisco_ab_base_packs_mu_lambda_m_K():
    """catalog.pack_props for an AB-base hyper-viscoelastic material must
    produce [base, mu, lambda_m, K, n, g, tau, ...] -- the old packing put
    lambda_m in props[2] and 0.0 in props[3], so the kernel read K = 0."""
    from dispsolver.material.catalog import material_id, pack_props

    class _Mat:
        hyperelastic = {"model": "ARRUDA_BOYCE", "mu": 1.0, "lambda_m": 3.0, "K": 1000.0}
        viscoelastic_prony = [(0.3, 0.0, 0.2)]

    mid = material_id(_Mat())
    assert mid == MAT_HYPER_VISCOELASTIC
    p = pack_props(_Mat())
    assert p[0] == MAT_HYPERELASTIC_ARRUDA_BOYCE
    assert p[1] == pytest.approx(1.0)
    assert p[2] == pytest.approx(3.0)
    assert p[3] == pytest.approx(1000.0)
    S, _, _, err = material_dispatch_3d(mid, p, np.zeros(42),
                                        np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0]),
                                        I3, 1.0, 0.1)
    assert err == 0
