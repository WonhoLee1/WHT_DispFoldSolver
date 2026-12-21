"""A valid deck with an unsupported construct is reported as a gap, never as an input error."""
import math

import pytest

from dispsolver.io.abaqus_reader import _parse_source

MESH = """*HEADING
t
*NODE, NSET=ALL
1, 0., 0.
2, 1., 0.
3, 1., 1.
4, 0., 1.
"""
SOLID = """*ELEMENT, TYPE=CPE4, ELSET=E
1, 1,2,3,4
*SOLID SECTION, ELSET=E, MATERIAL=M
1.,
*MATERIAL, NAME=M
*ELASTIC
1000., 0.3
"""
STEP = "*STEP\n*STATIC\n1.,1.\n{}*END STEP\n"


def parse(text):
    reader, model = _parse_source(text, dim=2, strict=False, echo=False)
    by = {lv: [d.message for d in reader.diagnostics if d.level == lv] for lv in ("error", "gap")}
    return model, by["error"], by["gap"]


def assert_gap_only(text, expect):
    _, errors, gaps = parse(text)
    assert errors == []
    assert any(expect in g for g in gaps), gaps


def test_reference_to_an_amplitude_that_was_not_built():
    deck = (MESH + SOLID + "*AMPLITUDE, NAME=R, DEFINITION=PERIODIC\n1, 1.0, 0.0, 0.0\n1.0, 0.0\n"
            + STEP.format("*BOUNDARY, AMPLITUDE=R\n1,1,1,0.1\n"))
    assert_gap_only(deck, "'R' is declared in the deck")


def test_section_on_an_element_set_made_by_an_unsupported_keyword():
    deck = (MESH + SOLID + "*ELCOPY, OLD SET=E, ELEMENT SHIFT=10, SHIFT NODES=10, NEW SET=C\n"
            "*SOLID SECTION, ELSET=C, MATERIAL=M\n1.,\n" + STEP.format(""))
    assert_gap_only(deck, "'C' is declared in the deck")


def test_rigid_body_reference_node_without_a_node_line():
    deck = (MESH + SOLID + "*RIGID BODY, REF NODE=999, ELSET=E\n" + STEP.format("*BOUNDARY\n999,1,2\n"))
    assert_gap_only(deck, "REF NODE")


@pytest.mark.parametrize("kind", ["NOWARP", "NOOVAL", "NODEFORM"])
def test_pipe_cross_section_boundary_types(kind):
    assert_gap_only(MESH + SOLID + f"*BOUNDARY\nALL, {kind}\n" + STEP.format(""), kind)


def test_an_undefined_name_is_still_an_error():
    deck = MESH + SOLID + "*ELEMENT, TYPE=S4RS, ELSET=SH\n2, 1,2,3,4\n" + STEP.format("*BOUNDARY, AMPLITUDE=NOPE\n1,1,1,0.1\n")
    _, errors, _ = parse(deck)
    assert any("'NOPE' is not defined" in e for e in errors), errors


def test_decay_amplitude():
    deck = MESH + SOLID + "*AMPLITUDE, NAME=D, DEFINITION=DECAY\n0.5, 2.0, 0.25, 0.4\n" + STEP.format("")
    model, errors, gaps = parse(deck)
    assert errors == [] and gaps == []
    amp = model.amplitudes["D"]
    assert amp.evaluate(0.2) == 0.5
    assert amp.evaluate(0.25) == pytest.approx(2.5)
    assert amp.evaluate(0.65) == pytest.approx(0.5 + 2.0 * math.exp(-1.0))


def test_decay_amplitude_with_a_short_data_line_is_an_error():
    deck = MESH + SOLID + "*AMPLITUDE, NAME=D, DEFINITION=DECAY\n0.5, 2.0\n" + STEP.format("")
    _, errors, _ = parse(deck)
    assert any("DECAY needs one data line" in e for e in errors), errors


def test_decay_amplitude_may_grow():
    deck = MESH + SOLID + "*AMPLITUDE, NAME=D, DEFINITION=DECAY\n-1,1,0,-5\n" + STEP.format("")
    model, errors, gaps = parse(deck)
    assert errors == [] and gaps == []
    assert model.amplitudes["D"].evaluate(5.0) == pytest.approx(-1.0 + math.e)


def test_parameterized_data_is_not_an_input_error():
    deck = MESH + SOLID + "*AMPLITUDE, NAME=D, DEFINITION=DECAY\n<a0>,<a1>,<t0>,<td>\n" + STEP.format("")
    _, errors, gaps = parse(deck)
    assert errors == [] and gaps


def test_rebar_initial_stress_is_a_gap():
    assert_gap_only(MESH + SOLID + "*INITIAL CONDITIONS, TYPE=STRESS, REBAR\nE, XX, 20.E4\n" + STEP.format(""), "REBAR")


def test_temperature_dependent_engineering_constants_are_a_gap():
    mat = ("*ELASTIC, TYPE=ENGINEERING CONSTANTS\n1.,1.,1.,0.,0.,0.,1.,1.\n1., 20.\n"
           "2.,2.,2.,0.,0.,0.,2.,2.\n2., 100.\n")
    assert_gap_only(MESH + SOLID.replace("*ELASTIC\n1000., 0.3\n", mat) + STEP.format(""), "temperature dependence")


def test_set_member_made_by_an_unsupported_keyword():
    deck = (MESH + SOLID + "*ELCOPY, OLD SET=E, ELEMENT SHIFT=10, SHIFT NODES=10, NEW SET=C\n"
            "*ELSET, ELSET=BOTH\nE, C\n" + STEP.format(""))
    assert_gap_only(deck, "'C' is declared in the deck")


def test_node_fill_between_quoted_set_names():
    deck = ('*HEADING\nt\n*NODE, NSET="NODES A"\n1, 0., 0.\n*NODE, NSET="NODES B"\n3, 2., 0.\n'
            '*NFILL\n"NODES A", "NODES B", 2, 1\n')
    model, errors, _ = parse(deck)
    assert errors == []
    part = next(iter(model.parts.values()))
    assert 2 in part.nodes and part.nodes[2][0] == pytest.approx(1.0)


def test_legacy_adapter_refuses_a_decay_amplitude(tmp_path):
    from dispsolver.io import read_abaqus_input
    deck = tmp_path / "d.inp"
    deck.write_text(MESH + SOLID + "*AMPLITUDE, NAME=D, DEFINITION=DECAY\n0.,1.,0.,1.\n" + STEP.format(""))
    with pytest.raises(NotImplementedError, match="DECAY"):
        read_abaqus_input(str(deck))
