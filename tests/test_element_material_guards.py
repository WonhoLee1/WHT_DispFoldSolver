"""Elements refuse materials their kernel does not apply, instead of returning a wrong force.

One element under a homogeneous deformation: its mean Cauchy stress follows from the nodal forces,
(1/v) sum f_a (x) x_a, and for the compressible neo-Hookean law C10 (I1bar - 3) + (J - 1)^2 / D1 the
exact value is known.  The kernels marked `finite_strain` in the element catalog reproduce it; the others
hand the law their co-rotated small strain (shear of the wrong sign at 3 % strain) and are refused.
"""
import numpy as np
import pytest

from dispsolver.model import Model

C10, D1 = 0.5, 0.002
_M = lambda X, edges: np.vstack([X] + [(X[a] + X[b]) / 2 for a, b in edges])
QUAD = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
TRI = np.array([[0, 0], [1, 0], [0, 1]], float)
HEX = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
TET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
WEDGE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)
TRI6, QUAD8 = _M(TRI, [(0, 1), (1, 2), (2, 0)]), _M(QUAD, [(0, 1), (1, 2), (2, 3), (3, 0)])
TET10 = _M(TET, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])
HEX20 = _M(HEX, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])


def model_of(element, X, material, nlgeom, F=None):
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
    if F is not None:
        u = X @ F[:dim, :dim].T - X
        for i, v in enumerate(u, 1):
            m.DisplacementBC(f"b{i}", createStepName="s", region=f"I.N{i}", **{f"u{d + 1}": float(v[d]) for d in range(dim)})
        step.FieldOutputRequest(name="F", variables=["U", "RF"], frequency=1)
    solver, system = getattr(m, f"create_solver{dim}d")("s")
    return solver, system, step


def neo_hookean(mat):
    mat.Hyperelastic("NEO_HOOKEAN", n=1, table=[[C10, D1]])


def plastic(mat):
    mat.Elastic(E=4000.0, nu=0.3)
    mat.Plastic(table=[(40.0, 0.0)])


@pytest.mark.parametrize("element, X", [
    ("CPE4R", QUAD), ("C3D8I", HEX), ("C3D8_FBAR", HEX), ("CPE4", QUAD), ("CPE3", TRI), ("CPE6", TRI6), ("CPE8", QUAD8),
    ("CPE4I", QUAD), ("CPE6M", TRI6), ("CPE8R", QUAD8), ("C3D8", HEX), ("C3D8H", HEX), ("C3D4", TET), ("C3D10", TET10),
    ("C3D10M", TET10), ("C3D6", WEDGE)])
def test_the_finite_strain_kernels_give_the_exact_stress(element, X):
    dim = X.shape[1]
    F = np.eye(3)
    F[:dim, :dim] += 0.03 * np.array([[1.0, 0.3, 0.7], [0.1, -0.3, 0.2], [0.1, 0.3, -0.4]])[:dim, :dim]
    c, s = np.cos(0.7), np.sin(0.7)
    F = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ F
    solver, system, step = model_of(element, X, neo_hookean, True, F)
    odb = solver.solve_with_odb(step=step, sys=system, verbose=False)
    force = np.asarray(odb.steps["s"].frames[-1].fieldOutputs["RF"].data)[:, :dim]
    J, B = np.linalg.det(F), F @ F.T
    volume = {"CPE3": 0.5, "CPE6": 0.5, "CPE6M": 0.5, "C3D4": 1 / 6, "C3D10": 1 / 6, "C3D10M": 1 / 6, "C3D6": 0.5}.get(element, 2.0 if dim == 2 else 1.0) * J
    stress = force.T @ (X @ F[:dim, :dim].T) / volume
    exact = 2 * C10 / J ** (5 / 3) * (B - np.trace(B) / 3 * np.eye(3)) + 2 / D1 * (J - 1) * np.eye(3)
    np.testing.assert_allclose(stress, exact[:dim, :dim], atol=1e-6)
    from dispsolver.output.recovery2d import recover_2d_fields
    from dispsolver.output.recovery3d import recover_3d_fields
    output = np.asarray((recover_2d_fields if dim == 2 else recover_3d_fields)(solver, ["S"])["S"].data)[0]
    order = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)][:len(output)]
    np.testing.assert_allclose(output, [exact[ij] for ij in order], atol=1e-6)


WRONG = [("CPE4IH", QUAD), ("CPS4", QUAD), ("C3D8R", HEX), ("C3D8IH", HEX),
         ("SOLID_SHELL", HEX)]


@pytest.mark.parametrize("element, X", WRONG)
def test_hyperelastic_with_nlgeom_is_refused(element, X):
    with pytest.raises(NotImplementedError, match=f"{element}.*hyperelastic.*NLGEOM=YES"):
        model_of(element, X, neo_hookean, True)


@pytest.mark.parametrize("element, X", [("CPE4", QUAD), ("CPE8", QUAD8), ("C3D8", HEX), ("C3D8H", HEX)])
def test_hyperelastic_without_nlgeom_is_accepted(element, X):
    model_of(element, X, neo_hookean, False)


@pytest.mark.parametrize("element, X", [("C3D20", HEX20), ("C3D20R", HEX20)])
def test_c3d20_refuses_hyperelastic_without_nlgeom(element, X):
    """NLGEOM=NO 초탄성은 계속 거부."""
    with pytest.raises(NotImplementedError, match=f"{element}.*hyperelastic.*NLGEOM=NO"):
        model_of(element, X, neo_hookean, False)


@pytest.mark.parametrize("element, X", [("C3D20", HEX20), ("C3D20R", HEX20)])
def test_c3d20_accepts_hyperelastic_with_nlgeom(element, X):
    """새 동작: C3D20/C3D20R는 NLGEOM=YES 초탄성을 받는다 (커널 26/27)."""
    model_of(element, X, neo_hookean, True)


def test_c3d10m_refuses_hyperelastic_materials_without_nlgeom():
    with pytest.raises(NotImplementedError, match="C3D10M.*hyperelastic.*NLGEOM=NO"):
        model_of("C3D10M", TET10, neo_hookean, False)


@pytest.mark.parametrize("material", [plastic, lambda m: m.Elastic(E=4000.0, nu=0.3)])
def test_c3d20_accepts_elastic_and_plastic_materials(material):
    model_of("C3D20", HEX20, material, True)


@pytest.mark.parametrize("element, X", [("CPE4IH", QUAD), ("C3D8R", HEX)])
@pytest.mark.parametrize("nlgeom", ["NO", "YES"])
def test_deck_run_takes_nlgeom_from_the_first_step(tmp_path, element, X, nlgeom):
    """The solver is built before any step is solved; it used to assume NLGEOM=YES and refuse NLGEOM=NO decks."""
    from dispsolver.io.abaqus_reader import execute_inp
    dim = X.shape[1]
    nodes = "\n".join(f"{i}, " + ", ".join(map(str, x)) for i, x in enumerate(X, 1))
    stretch = "\n".join(f"{i}, {d + 1}, {d + 1}, {0.001 * x[0] if d == 0 else 0.0}"
                        for i, x in enumerate(X, 1) for d in range(dim))
    deck = tmp_path / "d.inp"
    deck.write_text(f"*NODE\n{nodes}\n*ELEMENT, TYPE={element}, ELSET=E\n1, "
                    + ", ".join(str(i) for i in range(1, len(X) + 1))
                    + f"\n*MATERIAL, NAME=M\n*HYPERELASTIC, NEO HOOKE\n{C10}, {D1}\n"
                    f"*SOLID SECTION, ELSET=E, MATERIAL=M\n1.0\n*STEP, NLGEOM={nlgeom}\n*STATIC\n1.0, 1.0\n"
                    f"*BOUNDARY\n{stretch}\n*END STEP\n")
    if nlgeom == "YES":
        with pytest.raises(NotImplementedError, match=f"{element}.*hyperelastic.*NLGEOM=YES"):
            execute_inp(str(deck), dim=dim, verbose=False)
    else:
        assert execute_inp(str(deck), dim=dim, verbose=False)["converged"]
