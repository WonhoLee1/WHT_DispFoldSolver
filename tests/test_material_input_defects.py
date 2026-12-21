"""Material input that used to be replaced or ignored without a word.

1. Voce hardening was packed with a yield stress of 400 whatever the input said; *CYCLIC HARDENING is, in
   Abaqus, only part of the combined model (*PLASTIC, HARDENING=COMBINED).
2. The solid-shell kernels compute linear elasticity from E, nu whatever the material is.

One unit hexahedron in uniaxial tension (lateral faces free), so the stress is known.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp
from dispsolver.material.required import require_material_for
from dispsolver.material.resolve import resolve_material
from dispsolver.material3d.numba_materials import MAT_COHESIVE, MAT_HYPERELASTIC_NEOHOOKEAN
from dispsolver.mesh2d.mesh2d import Mesh2D
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.model import Model
from dispsolver.output.recovery3d import recover_3d_fields
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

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


# ---------------------------------------------------------------------------------------------------
# Invented default constants: a missing required constant is an error naming the material and the item
# ---------------------------------------------------------------------------------------------------
def _mesh(dim, etype, pid=3):
    mesh = Mesh2D() if dim == 2 else Mesh3D()
    for i, p in enumerate(X[:4 if dim == 2 else 8], 1):
        mesh.add_node(i, *p[:dim])
    mesh.add_element(7, list(range(1, 5 if dim == 2 else 9)), etype, pid=pid)
    return mesh


def _elastic_material():
    mat = Model("T", dim=3).Material("M")
    mat.Elastic(E=E, nu=NU)
    return mat


@pytest.mark.parametrize("dim, cls, etype", [(2, DynamicSolver2D, "CPE4"), (3, DynamicSolver3D, "C3D8")])
@pytest.mark.parametrize("materials", ["empty", "wrong pid"])
def test_an_element_without_a_material_in_the_given_dict_is_refused(dim, cls, etype, materials):
    given = {} if materials == "empty" else {0: _elastic_material()}
    with pytest.raises(NotImplementedError, match=r"element 7 \(pid 3.*has no material"):
        cls(_mesh(dim, etype), materials=given)


@pytest.mark.parametrize("dim, cls, etype", [(2, DynamicSolver2D, "CPE4"), (3, DynamicSolver3D, "C3D8")])
def test_no_materials_argument_is_refused(dim, cls, etype):
    """Abaqus has no default material: E=4000 (2D) / 200000 (3D) used to be assumed."""
    with pytest.raises(NotImplementedError, match=r"has no material: no material was given"):
        cls(_mesh(dim, etype))


def test_an_explicit_fallback_still_builds():
    DynamicSolver3D(_mesh(3, "C3D8"), materials={0: _elastic_material()}, material_params={"E": E, "nu": NU})


def test_rigid_elements_need_no_material():
    require_material_for(1, SimpleNamespace(elem_type="R3D4"), 5, {})


def _material(build):
    mat = Model("T", dim=3).Material("RUBBER")
    build(mat)
    return mat


@pytest.mark.parametrize("model, missing", [
    ("NEO_HOOKEAN", "c10"), ("MOONEY_RIVLIN", "c10"), ("ARRUDA_BOYCE", "mu"), ("OGDEN", "mu_list"),
    ("YEOH", "c10"), ("POLYNOMIAL", "c10"),
])
def test_hyperelasticity_without_constants_is_refused(model, missing):
    with pytest.raises(NotImplementedError, match=f"RUBBER.*{missing}"):
        resolve_material(_material(lambda m: m.Hyperelastic(model=model)), 3)


@pytest.mark.parametrize("kwargs, missing", [
    (dict(model="NEO_HOOKEAN", c10=0.5), "d1"),
    (dict(model="ARRUDA_BOYCE", mu=0.2, K=10.0), "lambda_m"),
    (dict(model="ARRUDA_BOYCE", mu=0.2, lambda_m=3.0), "K"),
])
def test_partial_hyperelastic_constants_are_refused(kwargs, missing):
    with pytest.raises(NotImplementedError, match=f"RUBBER.*without.*{missing}"):
        resolve_material(_material(lambda m: m.Hyperelastic(**kwargs)), 3)


def test_hyperelastic_dict_without_constants_is_refused():
    with pytest.raises(NotImplementedError, match="neo-Hooke without c10, d1"):
        resolve_material({"mat_type": MAT_HYPERELASTIC_NEOHOOKEAN}, 3)


@pytest.mark.parametrize("kwargs", [
    dict(model="NEO_HOOKEAN", c10=0.5, d1=0.0),
    dict(model="ARRUDA_BOYCE", table=((0.2, 3.0, 0.0),)),
    dict(model="OGDEN", table=((0.2, 2.0, 0.0),)),
])
def test_incompressible_hyperelasticity_is_refused_as_the_deck_does(kwargs):
    with pytest.raises(NotImplementedError, match="incompressible hyperelasticity"):
        resolve_material(_material(lambda m: m.Hyperelastic(**kwargs)), 3)


@pytest.mark.parametrize("kwargs", [
    dict(c10=0.5, d1=0.0), dict(c10=0.5), dict(), dict(d1=0.01),
], ids=["d1-zero", "d1-omitted", "nothing", "c10-omitted"])
def test_hyper_viscoelasticity_does_not_invent_its_base_constants(kwargs):
    def build(mat):
        mat.Hyperelastic(model="NEO_HOOKEAN", **kwargs)
        mat.Viscoelastic(table=((0.2, 0.0, 1.0),))

    with pytest.raises(NotImplementedError, match="RUBBER"):
        resolve_material(_material(build), 3)


def test_viscoelasticity_without_a_prony_table_is_refused():
    def build(mat):
        mat.Elastic(E=E, nu=NU)
        mat.Viscoelastic()

    with pytest.raises(NotImplementedError, match="RUBBER.*g1"):
        resolve_material(_material(build), 3)


def test_prony_term_without_a_relaxation_time_is_refused(tmp_path):
    with pytest.raises(NotImplementedError, match="without a relaxation time"):
        _run_deck(tmp_path, "C3D8", ELASTIC + "*VISCOELASTIC, TIME=PRONY\n0.2\n")


def test_drucker_prager_without_constants_is_refused():
    def build(mat):
        mat.Elastic(E=E, nu=NU)
        mat.DruckerPrager()

    with pytest.raises(NotImplementedError, match="RUBBER.*beta.*d0"):
        resolve_material(_material(build), 3)


def test_drucker_prager_flat_constants_are_read():
    def build(mat):
        mat.mat_type = "DRUCKER_PRAGER"
        mat.elastic = (E, NU)
        mat.extra_params.update(d0=55.0, beta=30.0)

    props = resolve_material(_material(build), 3)[1]
    np.testing.assert_allclose(props[:6], [E, NU, 55.0, 0.0, 30.0, 0.0])


def test_cohesive_stiffness_has_no_default():
    with pytest.raises(NotImplementedError, match="RUBBER.*Knn"):
        _material(lambda m: m.Cohesive())
    with pytest.raises(NotImplementedError, match="without Knn"):
        resolve_material({"mat_type": MAT_COHESIVE, "E": E}, 3)


def test_omitted_poisson_ratio_is_zero():
    props = resolve_material(_material(lambda m: m.Elastic(table=((1000.0,),))), 3)[1]
    np.testing.assert_allclose(props[:2], [1000.0, 0.0])


@pytest.mark.parametrize("material, message", [
    (ELASTIC + "*PLASTIC\n250.0, 0.0\n*DAMAGE INITIATION, CRITERION=DUCTILE\n0.1\n"
               "*DAMAGE EVOLUTION, TYPE=DISPLACEMENT\n0.1\n", "TYPE=DISPLACEMENT is not implemented"),
    ("*ELASTIC, TYPE=ENGINEERING CONSTANTS\n1000.0, 1000.0, 1000.0\n", "needs 9 values"),
], ids=["evolution-displacement", "engineering-short"])
def test_deck_data_that_crashed_is_refused_with_a_reason(tmp_path, material, message):
    with pytest.raises(NotImplementedError, match=message):
        _run_deck(tmp_path, "C3D8", material)


def test_one_triaxiality_row_of_ductile_initiation_is_refused_with_a_reason():
    def build(mat):
        mat.Elastic(E=E, nu=NU)
        mat.Plastic(table=((250.0, 0.0),))
        mat.DamageInitiation("DUCTILE", table=((0.1, 0.33, 0.0),))
        mat.DamageEvolution("ENERGY", table=((10.0,),))

    with pytest.raises(NotImplementedError, match="RUBBER.*single row of 3 values"):
        resolve_material(_material(build), 3)


@pytest.mark.parametrize("nlgeom", ["NO", "YES"])
def test_solid_shell_stress_is_recovered(tmp_path, nlgeom):
    result = _run_deck(tmp_path, "SOLID_SHELL", ELASTIC, nlgeom)
    stress = np.asarray(recover_3d_fields(result["solver"], ["S"])["S"].data)[0]
    np.testing.assert_allclose(stress[:3], [E * STRAIN, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("element", ["SOLID_SHELL", "C3D8"])
@pytest.mark.parametrize("nlgeom", ["NO", "YES"])
def test_solid_shell_bending_stress_matches_the_beam_solution(tmp_path, element, nlgeom):
    """u_x = k x z on an element lying z in [1, 2] off the neutral plane: sigma_xx = E k 1.5 at its centre."""
    k = 1.0e-4
    points = [(x, y, z + 1) for x, y, z in X]
    nodes = "\n".join(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(points, 1))
    bcs = [f"{i}, 1, 1, {k * x * z}" for i, (x, y, z) in enumerate(points, 1)]
    bcs += [f"{i}, 2, 2, 0.0" for i, (x, y, z) in enumerate(points, 1) if y == 0]
    deck = tmp_path / "b.inp"
    deck.write_text(f"*NODE\n{nodes}\n*ELEMENT, TYPE={element}, ELSET=E\n1, 1,2,3,4,5,6,7,8\n*MATERIAL, NAME=M\n"
                    f"{ELASTIC}*SOLID SECTION, ELSET=E, MATERIAL=M\n*STEP, NLGEOM={nlgeom}\n*STATIC\n1.0, 1.0\n"
                    f"*BOUNDARY\n" + "\n".join(bcs + ["1, 3, 3, 0.0"]) + "\n*END STEP\n")
    result = execute_inp(str(deck), dim=3, verbose=False)
    stress = np.asarray(recover_3d_fields(result["solver"], ["S"])["S"].data)[0]
    np.testing.assert_allclose(stress[:3], [E * k * 1.5, 0.0, 0.0], rtol=1e-4, atol=1e-3)


def test_solid_shell_stress_turns_with_the_element(tmp_path):
    """Uniaxial stretch followed by a 30 degree rotation about z, every DOF prescribed."""
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    U = np.diag([1.0 + STRAIN, 1.0 - NU * STRAIN, 1.0 - NU * STRAIN])
    nodes = "\n".join(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(X, 1))
    bcs = "\n".join(f"{i}, {d}, {d}, {v:.15g}" for i, p in enumerate(X, 1)
                    for d, v in enumerate(R @ U @ np.array(p, float) - np.array(p, float), 1))
    deck = tmp_path / "r.inp"
    deck.write_text(f"*NODE\n{nodes}\n*ELEMENT, TYPE=SOLID_SHELL, ELSET=E\n1, 1,2,3,4,5,6,7,8\n*MATERIAL, NAME=M\n"
                    f"{ELASTIC}*SOLID SECTION, ELSET=E, MATERIAL=M\n*STEP, NLGEOM=YES\n*STATIC\n0.25, 1.0\n"
                    f"*BOUNDARY\n{bcs}\n*END STEP\n")
    result = execute_inp(str(deck), dim=3, verbose=False)
    stress = np.asarray(recover_3d_fields(result["solver"], ["S"])["S"].data)[0]
    expected = R @ np.diag([E * STRAIN, 0.0, 0.0]) @ R.T
    np.testing.assert_allclose(stress[:4], [expected[0, 0], expected[1, 1], expected[2, 2], expected[0, 1]], rtol=1e-6,
                               atol=1e-6)
