"""PEEQ in the output database against hand calculations, and the variables that are not supported.

One element with every node prescribed to a homogeneous strain, so every Gauss point has the same state.
3D and axisymmetric elements: uniaxial tension.  Plane elements (plane strain cannot be in uniaxial
stress): in-plane pure shear.  The strains are about 3e-5, so the finite-strain and the small-strain
kernels agree with the small-strain hand values to about 3e-5.
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from dispsolver.material.catalog import (MAT_CONCRETE_DP, MAT_J2_DUCTILE_DAMAGE, MAT_J2_PLASTICITY,
                                         MAT_J2_PLASTICITY_NONLINEAR, MAT_J2_PLASTICITY_TABULAR)
from dispsolver.model import Model
from tests.test_element_material_guards import HEX, HEX20, QUAD, QUAD8, TET, TET10, TRI, TRI6, WEDGE

E, NU, SY, H, EPS = 4000.0, 0.3, 0.04, 400.0, 3e-5
G = E / (2.0 * (1.0 + NU))
EP_UNIAXIAL = (E * EPS - SY) / (E + H)
EP_SHEAR = (2.0 * np.sqrt(3.0) * G * EPS - SY) / (3.0 * G + H)


def j2(mat):
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=[(SY, 0.0), (SY + H * 0.001, 0.001)])


def _displacements(X, element, ep):
    """Uniaxial tension (3D, CAX) or plane pure shear, with the plastic strain ep."""
    if element.startswith("C3D"):
        lat = NU * (EPS - ep) + 0.5 * ep
        return X * np.array([EPS, -lat, -lat])
    if element.startswith("CAX"):                                  # x = radius, y = axis
        lat = NU * (EPS - ep) + 0.5 * ep
        return X * np.array([-lat, EPS])
    return X * np.array([EPS, -EPS])


def _run(element, X, material, ep=0.0, nlgeom=False, variables=("PEEQ",)):
    dim = X.shape[1]
    m = Model("T", dim=dim)
    p = m.Part("P", dim=dim)
    for i, x in enumerate(X, 1):
        p.add_node(i, list(x))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, element, list(range(1, len(X) + 1)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    material(m.Material("M"))
    m.SolidSection("S", material="M", thickness=1.0)
    m.root_assembly.Instance("I", p)
    step = m.Step("s", time_period=1.0, dt_init=0.25, nlgeom=nlgeom)
    u = _displacements(X, element, ep)
    for i, v in enumerate(u, 1):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         **{f"u{d + 1}": float(v[d]) for d in range(dim)})
    step.FieldOutputRequest(name="F", variables=list(variables), frequency=1, position="CENTROID")
    solver, system = getattr(m, f"create_solver{dim}d")("s")
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    last = odb.steps["s"].frames[-1]
    assert last.frameValue == pytest.approx(1.0), "the step did not finish"
    return solver, last.fieldOutputs


ELEMENTS = [
    ("C3D8", HEX), ("C3D8I", HEX), ("C3D8R", HEX), ("C3D8H", HEX), ("C3D8IH", HEX), ("C3D8_FBAR", HEX),
    ("C3D8_CR", HEX), ("C3D4", TET), ("C3D4H", TET), ("C3D10", TET10), ("C3D10M", TET10), ("C3D6", WEDGE),
    ("C3D20", HEX20), ("C3D20R", HEX20),
    ("CPE4", QUAD), ("CPE4I", QUAD), ("CPE4R", QUAD), ("CPE4H", QUAD), ("CPE4IH", QUAD), ("CPE3", TRI),
    ("CPE6", TRI6), ("CPE6M", TRI6), ("CPE8", QUAD8), ("CPE8R", QUAD8),
    ("CAX4", QUAD), ("CAX8", QUAD8), ("CAX8R", QUAD8),
]


def _expected(element):
    return EP_SHEAR if element.startswith("CPE") else EP_UNIAXIAL


@pytest.mark.parametrize("element, X", ELEMENTS, ids=[e for e, _ in ELEMENTS])
def test_peeq_of_each_element_family(element, X):
    ep = _expected(element)
    _, out = _run(element, X, j2, ep)
    np.testing.assert_allclose(np.asarray(out["PEEQ"].data), [ep], rtol=2e-3)


@pytest.mark.parametrize("element, X", [("C3D8I", HEX), ("C3D8R", HEX), ("C3D8", HEX),
                                        ("CPE4", QUAD), ("CPE4R", QUAD), ("CPE4IH", QUAD)])
def test_peeq_with_the_nlgeom_kernels(element, X):
    ep = _expected(element)
    _, out = _run(element, X, j2, ep, nlgeom=True)
    np.testing.assert_allclose(np.asarray(out["PEEQ"].data), [ep], rtol=2e-3)


def _kinematic(mat):
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=[(SY, 0.0), (SY + H * 0.001, 0.001)], hardening="KINEMATIC")


def _voce(mat):
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=[(SY, 0.0)])
    mat.CyclicHardening(R_inf=SY, b=2000.0)
    mat.sigma_y0 = SY          # the Voce branch takes the yield stress from here, not from *PLASTIC (else 400)


def _ductile(mat):                                                 # the damage kernel takes one-row *PLASTIC
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=[(SY, 0.0)])
    mat.DamageInitiation(type="DUCTILE", table=((1.0,),))          # far from initiation
    mat.DamageEvolution(type="ENERGY_LINEAR", Gf=1.0, L=1.0)


EP_VOCE = brentq(lambda ep: E * (EPS - ep) - SY * (2.0 - np.exp(-2000.0 * ep)), 0.0, EPS)


@pytest.mark.parametrize("material, mat_type, ep", [
    (j2, MAT_J2_PLASTICITY_TABULAR, EP_UNIAXIAL),
    (_kinematic, MAT_J2_PLASTICITY, EP_UNIAXIAL),
    (_voce, MAT_J2_PLASTICITY_NONLINEAR, EP_VOCE),
    (_ductile, MAT_J2_DUCTILE_DAMAGE, EPS - SY / E),
], ids=["tabular", "kinematic", "voce", "ductile"])
def test_peeq_of_each_plastic_material(material, mat_type, ep):
    solver, out = _run("C3D8", HEX, material, ep)
    assert int(solver.elem_mat_types[0]) == mat_type
    np.testing.assert_allclose(np.asarray(out["PEEQ"].data), [ep], rtol=2e-3)


def test_peeq_of_concrete_is_the_compressive_plastic_strain():
    def concrete(mat):
        mat.Elastic(E=30000.0, nu=0.2)
        mat.ConcreteDP(beta=20.0, psi=15.0, compression=((0.0, 0.3), (0.001, 0.35)),
                       tension=((0.0, 3.0), (0.001, 0.2)), dt_table=((0.0, 0.0), (0.001, 0.0)),
                       dc_table=((0.0, 0.0), (0.001, 0.0)))

    m = Model("T", dim=3)
    p = m.Part("P", dim=3)
    for i, x in enumerate(HEX, 1):
        p.add_node(i, list(x))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, "C3D8", list(range(1, 9)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    concrete(m.Material("M"))
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    step = m.Step("s", time_period=1.0, dt_init=0.25, nlgeom=False)
    for i, x in enumerate(HEX, 1):                                  # compression along x
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         u1=float(-1e-4 * x[0]), u2=float(2e-5 * x[1]), u3=float(2e-5 * x[2]))
    step.FieldOutputRequest(name="F", variables=["PEEQ"], frequency=1, position="CENTROID")
    solver, system = m.create_solver3d("s")
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    assert int(solver.elem_mat_types[0]) == MAT_CONCRETE_DP
    kappa_c, kappa_t = solver.elem_sdvs[0, :8, 6], solver.elem_sdvs[0, :8, 7]
    assert kappa_c.min() > 0.0 and np.abs(kappa_t).max() < 1e-12
    np.testing.assert_allclose(np.asarray(odb.steps["s"].frames[-1].fieldOutputs["PEEQ"].data),
                               [kappa_c.mean()], rtol=1e-12)


def test_peeq_is_zero_without_plasticity_and_no_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*PEEQ.*")
        _, out = _run("CPE4", QUAD, lambda mat: mat.Elastic(E=E, nu=NU))
    np.testing.assert_array_equal(np.asarray(out["PEEQ"].data), [0.0])


def test_peeq_of_drucker_prager_is_not_reported_as_a_number():
    def dp(mat):
        mat.Elastic(E=E, nu=NU)
        mat.DruckerPrager(beta=20.0, psi=15.0, d0=0.04, H=0.0)

    with pytest.warns(UserWarning, match="PEEQ is not supported"):
        _, out = _run("C3D8", HEX, dp, EP_UNIAXIAL)
    assert np.isnan(np.asarray(out["PEEQ"].data)).all()


@pytest.mark.parametrize("element, X", [("C3D8", HEX), ("CPE4", QUAD)])
def test_sener_is_reported_as_not_supported(element, X):
    with pytest.warns(UserWarning, match="SENER output is not supported"):
        _, out = _run(element, X, j2, _expected(element), variables=("PEEQ", "SENER"))
    assert "SENER" not in out
