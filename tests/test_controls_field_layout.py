"""*CONTROLS, PARAMETERS=FIELD data line in the Keywords Guide order."""
from tests.test_p1_reader_keywords import _parse_source

DECK = """*HEADING
FIELD line
*NODE
1, 0.0, 0.0, 0.0
*STEP, NAME=Step-1
*STATIC
*CONTROLS, PARAMETERS=FIELD
%s
*END STEP
"""


def _read(line):
    reader, model = _parse_source(DECK % line, dim=3)
    warned = [str(d) for d in reader.diagnostics if "PARAMETERS=FIELD" in str(d)]
    return model.steps["Step-1"].control, warned


def test_every_position_is_stored_and_r_p_is_applied():
    ctrl, _ = _read("0.01, 0.02, 10.0, 7.0, 0.04, 1e-4, 2e-3, 1e-7")
    f = ctrl.field
    assert (f.R_n, f.C_n, f.q_0, f.q_u, f.R_p, f.eps_zero, f.C_eps, f.R_l) == (
        0.01, 0.02, 10.0, 7.0, 0.04, 1e-4, 2e-3, 1e-7)
    assert ctrl.get_effective_tolerances()[2] == 0.04


def test_default_line_is_silent():
    assert _read("0.005, 0.01, , , 0.02, 1e-5, 1e-3, 1e-8")[1] == []


def test_unused_value_is_reported_once():
    ctrl, warned = _read(", , , 3.0")
    assert ctrl.field.q_u == 3.0
    assert len(warned) == 1 and "q_u=3" in warned[0]
