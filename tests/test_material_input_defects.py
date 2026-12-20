"""Material input that used to be replaced or ignored without a word.

1. Voce hardening was packed with a yield stress of 400 whatever the input said; *CYCLIC HARDENING is, in
   Abaqus, only part of the combined model (*PLASTIC, HARDENING=COMBINED).
2. The solid-shell kernels compute linear elasticity from E, nu whatever the material is.

One unit hexahedron in uniaxial tension (lateral faces free), so the stress is known.
"""
import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp
from dispsolver.material.resolve import resolve_material
from dispsolver.model import Model
from dispsolver.output.recovery3d import recover_3d_fields

X = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
E, NU, STRAIN = 200000.0, 0.3, 0.01
ELASTIC = f"*ELASTIC\n{E}, {NU}\n"
VOCE = "*CYCLIC HARDENING, PARAMETERS\n250.0, 100.0, 10.0\n"


def _bcs(x, y, z):
    out = [(1, 0.0 if x == 0 else STRAIN)]
    if y == 0:
        out.append((2, 0.0))
    if z == 0:
        out.append((3, 0.0))
    return out


def _run_deck(tmp_path, element, material, nlgeom="NO"):
    nodes = "\n".join(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(X, 1))
    bcs = "\n".join(f"{i}, {d}, {d}, {v}" for i, p in enumerate(X, 1) for d, v in _bcs(*p))
    deck = tmp_path / "d.inp"
    deck.write_text(f"*NODE\n{nodes}\n*ELEMENT, TYPE={element}, ELSET=E\n1, 1,2,3,4,5,6,7,8\n"
                    f"*MATERIAL, NAME=M\n{material}*SOLID SECTION, ELSET=E, MATERIAL=M\n"
                    f"*STEP, NLGEOM={nlgeom}\n*STATIC\n0.25, 1.0\n*BOUNDARY\n{bcs}\n*END STEP\n")
    return execute_inp(str(deck), dim=3, verbose=False)


def _run_model(material):
    m = Model("T", dim=3)
    p = m.Part("P", dim=3)
    for i, x in enumerate(X, 1):
        p.add_node(i, list(x))
        p.create_set(f"N{i}", nodes=[i])
    p.add_element(1, "C3D8", list(range(1, 9)))
    p.create_set("A", elements=[1])
    p.SectionAssignment(region="A", sectionName="S")
    material(m.Material("M"))
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    step = m.Step("s", time_period=1.0, dt_init=0.25, nlgeom=False)
    for i, x in enumerate(X, 1):
        m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}",
                         **{f"u{d}": v for d, v in _bcs(*x)})
    step.FieldOutputRequest(name="F", variables=["U"], frequency=1)
    solver, system = m.create_solver3d("s")
    solver.solve_with_odb(step=step, sys=system, verbose=False)
    return float(np.asarray(recover_3d_fields(solver, ["S"])["S"].data)[0][0])


def _voce_stress(sy0, r_inf, b):
    """sigma = sy0 + r_inf (1 - exp(-b eps_p)), eps_p = strain - sigma / E."""
    s = sy0
    for _ in range(100):
        s = sy0 + r_inf * (1.0 - np.exp(-b * (STRAIN - s / E)))
    return s


@pytest.mark.parametrize("material", [
    ELASTIC + "*PLASTIC\n250.0, 0.0\n" + VOCE,
    ELASTIC + VOCE + "*PLASTIC\n250.0, 0.0\n",
    ELASTIC + VOCE,
    ELASTIC + "*PLASTIC\n250.0, 0.0\n260.0, 0.01\n" + VOCE,
], ids=["isotropic", "cyclic-first", "no-plastic", "isotropic-table"])
def test_deck_cyclic_hardening_without_the_combined_model_is_refused(tmp_path, material):
    with pytest.raises(NotImplementedError, match="CYCLIC HARDENING.*COMBINED"):
        _run_deck(tmp_path, "C3D8", material)


@pytest.mark.parametrize("hardening, message", [
    ("KINEMATIC", "CYCLIC HARDENING is not allowed.*HARDENING=KINEMATIC"),
    ("COMBINED", "CYCLIC HARDENING with.*HARDENING=COMBINED is not implemented"),
])
def test_deck_cyclic_hardening_with_a_kinematic_part_is_refused(tmp_path, hardening, message):
    material = ELASTIC + f"*PLASTIC, HARDENING={hardening}\n250.0, 0.0\n260.0, 0.01\n" + VOCE
    with pytest.raises(NotImplementedError, match=message):
        _run_deck(tmp_path, "C3D8", material)


@pytest.mark.parametrize("hardening", ["KINEMATIC", "COMBINED"])
def test_api_cyclic_hardening_with_a_kinematic_part_is_not_dropped(hardening):
    mat = Model("T", dim=3).Material("M")
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=((250.0, 0.0), (260.0, 0.01)), hardening=hardening)
    mat.CyclicHardening(table=((250.0, 100.0, 10.0),))
    with pytest.raises(NotImplementedError, match="CYCLIC HARDENING"):
        resolve_material(mat, 3)


def _voce_with_cyclic(mat):
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=((250.0, 0.0),))
    mat.CyclicHardening(table=((250.0, 100.0, 10.0),))


def _voce_with_plastic_row_only(mat):
    mat.Elastic(E=E, nu=NU)
    mat.Plastic(table=((250.0, 0.0),))
    mat.extra_params.update(R_inf=100.0, b_exp=10.0)


@pytest.mark.parametrize("material", [_voce_with_cyclic, _voce_with_plastic_row_only])
def test_voce_hardening_starts_at_the_given_yield_stress(material):
    np.testing.assert_allclose(_run_model(material), _voce_stress(250.0, 100.0, 10.0), rtol=1e-6)


def test_cyclic_hardening_value_is_the_size_of_the_elastic_range():
    def material(mat):
        mat.Elastic(E=E, nu=NU)
        mat.Plastic(table=((250.0, 0.0),))
        mat.CyclicHardening(table=((300.0, 100.0, 10.0),))

    np.testing.assert_allclose(_run_model(material), _voce_stress(300.0, 100.0, 10.0), rtol=1e-6)


@pytest.mark.parametrize("data", [
    {"mat_type": 2, "E": E, "nu": NU},
    {"mat_type": 7, "E": E, "nu": NU, "R_inf": 100.0, "b_exp": 10.0},
    {"mat_type": 7, "E": E, "nu": NU, "R_inf": 100.0, "yield_stress": 250.0},
], ids=["j2-no-yield", "voce-no-yield", "voce-no-b"])
def test_a_property_dict_without_a_constant_is_refused(data):
    from dispsolver.material.catalog import pack_props

    with pytest.raises(NotImplementedError, match="no default is assumed"):
        pack_props(data, 3)


def test_a_j2_material_without_a_yield_stress_is_refused():
    mat = Model("T", dim=3).Material("M")
    mat.Elastic(E=E, nu=NU)
    mat.mat_type = "J2_PLASTICITY"
    with pytest.raises(NotImplementedError, match="no default is assumed"):
        resolve_material(mat, 3)


NOT_LINEAR = {
    "plastic": ELASTIC + "*PLASTIC\n250.0, 0.0\n",
    "viscoelastic": ELASTIC + "*VISCOELASTIC, TIME=PRONY\n0.5, 0.0, 0.05\n",
    "hyperelastic": "*HYPERELASTIC, NEO HOOKE\n0.5, 0.002\n",
}


@pytest.mark.parametrize("element, nlgeom", [("SOLID_SHELL", "NO"), ("SOLID_SHELL", "YES"),
                                             ("SOLID_SHELL_CR", "YES"), ("SOLID_SHELL_LINEAR", "YES")])
@pytest.mark.parametrize("kind", list(NOT_LINEAR))
def test_solid_shell_refuses_a_material_it_would_ignore(tmp_path, element, nlgeom, kind):
    with pytest.raises(NotImplementedError, match=f"{element}\\b"):
        _run_deck(tmp_path, element, NOT_LINEAR[kind], nlgeom)


@pytest.mark.parametrize("element, nlgeom", [("SOLID_SHELL", "NO"), ("SOLID_SHELL", "YES")])
def test_solid_shell_still_runs_linear_elasticity(tmp_path, element, nlgeom):
    assert _run_deck(tmp_path, element, ELASTIC, nlgeom)["converged"]
