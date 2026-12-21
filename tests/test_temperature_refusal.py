"""A temperature that would not reach the solver is refused before solving."""
import pytest

from dispsolver.model import Model

ELASTIC = [(1000.0, 0.0, 20.0), (500.0, 0.0, 100.0)]
PLASTIC = [(2.0, 0.0, 20.0), (1.0, 0.0, 100.0)]


def build(dim, elastic=None, plastic=None, expansion=False, temperature=None):
    m = Model("T", dim=dim)
    p = m.Part("P", dim=dim)
    xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
    nodes = xy if dim == 2 else [(x, y, z) for z in (0, 1) for x, y in xy]
    for i, x in enumerate(nodes, 1):
        p.add_node(i, [float(v) for v in x])
    p.add_element(1, "CPE4" if dim == 2 else "C3D8", list(range(1, len(nodes) + 1)))
    p.create_set("A", elements=[1])
    p.create_set("ALL", nodes=list(range(1, len(nodes) + 1)))
    p.SectionAssignment(region="A", sectionName="S")
    mat = m.Material("M")
    mat.Elastic(table=elastic or [(1000.0, 0.0)])
    if plastic:
        mat.Plastic(table=plastic)
    if expansion:
        mat.Expansion(table=((1e-5,),))
    m.SolidSection("S", material="M")
    m.root_assembly.Instance("I", p)
    m.Step("s", time_period=1.0, nlgeom=False)
    if temperature is not None:
        m.PredefinedField(name="T1", field_type="TEMPERATURE", region="I.ALL", values=temperature)
    return m


ROUTES = {2: ("create_solver", "create_solver2d"), 3: ("create_solver", "create_solver3d")}
CASES = [(2, r) for r in ROUTES[2]] + [(3, r) for r in ROUTES[3]]


@pytest.mark.parametrize("dim, route", CASES)
@pytest.mark.parametrize("kwargs, why", [
    (dict(elastic=ELASTIC, temperature=100.0), "temperature-dependent elasticity"),
    (dict(elastic=[(2000.0, 0.0, -40.0), (500.0, 0.0, 40.0)]), "temperature-dependent elasticity"),
    (dict(plastic=PLASTIC), "temperature-dependent \\*PLASTIC"),
    (dict(expansion=True, temperature=100.0), "EXPANSION"),
], ids=["elastic-field", "elastic-below-zero", "plastic", "expansion"])
def test_refused(dim, route, kwargs, why):
    with pytest.raises(NotImplementedError, match=why):
        getattr(build(dim, **kwargs), route)(step_name="s")


@pytest.mark.parametrize("dim, route", CASES)
@pytest.mark.parametrize("kwargs", [
    dict(temperature=100.0),                                   # nothing depends on temperature
    dict(elastic=ELASTIC),                                     # no field: the first row is the value at 0
    dict(elastic=[(1000.0, 0.0, 20.0)], temperature=100.0),    # one temperature: a constant
    dict(plastic=[(2.0, 0.0, 20.0), (3.0, 0.1, 20.0)]),
], ids=["no-dependence", "elastic-no-field", "one-temperature-elastic", "one-temperature-plastic"])
def test_still_built(dim, route, kwargs):
    getattr(build(dim, **kwargs), route)(step_name="s")


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("d5, refused", [(1.0, True), (0.0, False)])
def test_johnson_cook_damage_temperature_term(dim, d5, refused):
    m = build(dim, plastic=[(2.0, 0.0)], temperature=500.0)
    mat = m.materials["M"]
    mat.DamageInitiation("JOHNSON_COOK", table=((0.1, 0.1, -1.0, 0.0, d5),))
    mat.DamageEvolution(Gf=1.0)
    if refused:
        with pytest.raises(NotImplementedError, match="Johnson-Cook"):
            m.create_solver(step_name="s")
    else:
        m.create_solver(step_name="s")


def test_hyperelastic_temperature_lines_are_refused():
    with pytest.raises(NotImplementedError, match="temperature dependence"):
        Model("T", dim=2).Material("M").Hyperelastic(table=[(1.0, 0.1, 20.0), (0.5, 0.1, 100.0)])
