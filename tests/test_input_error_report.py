"""run_inp stops on input errors before solving, and says for each one where it is, what the
line says, what is wrong and what the keyword expects."""
import os
import subprocess
import sys

import pytest

from dispsolver.cli.run_inp import run_inp_file
from dispsolver.io.error_report import InputDeckError

HEAD = """*HEADING
t
*PART, NAME=P
*NODE
1, 0., 0.
2, 1., 0.
3, 1., 1.
4, 0., 1.
*ELEMENT, TYPE=CPE4, ELSET=E
1, 1, 2, 3, 4
*SOLID SECTION, ELSET=E, MATERIAL={mat}
1.0,
*END PART
*ASSEMBLY, NAME=A
*INSTANCE, NAME=I, PART=P
*END INSTANCE
*END ASSEMBLY
*MATERIAL, NAME=M
*ELASTIC
1000., 0.3
*STEP, NLGEOM=NO
*STATIC
1., 1.
*BOUNDARY
I.1, 1, 2, 0.
I.4, 1, 1, 0.
"""
BAD = HEAD + """I.LEFT, 1, 1, 0.
I.2, 9x, 2, 0.
*DLOAD
I.NOSET, BY, -1.0
I.E, BY, abc
*END STEP
"""


def _write(tmp_path, text):
    p = tmp_path / "deck.inp"
    p.write_text(text)
    return str(p)


def _line_of(text, line):
    return text.splitlines().index(line) + 1


def _refused(tmp_path, text):
    out = tmp_path / "out"
    with pytest.raises(InputDeckError) as e:
        run_inp_file(_write(tmp_path, text), out_dir=str(out), verbose=False)
    assert not out.exists()          # nothing solved, nothing written
    return str(e.value)


def test_every_error_is_listed_with_its_own_line(tmp_path):
    text = BAD.format(mat="STEEL")
    msg = _refused(tmp_path, text)
    assert "INPUT ERRORS: 5 in deck.inp" in msg
    for line in ("*SOLID SECTION, ELSET=E, MATERIAL=STEEL", "I.LEFT, 1, 1, 0.", "I.2, 9x, 2, 0.",
                 "I.NOSET, BY, -1.0", "I.E, BY, abc"):
        head, shown = f"deck.inp:{_line_of(text, line)} ", f"line     : {line}"
        assert head in msg and shown in msg, line
        assert msg.index(head) < msg.index(shown)


def test_expected_format_comes_from_the_keyword(tmp_path):
    msg = _refused(tmp_path, BAD.format(mat="M"))
    assert "region, first, [last], [value]" in msg
    assert "*DLOAD, [AMPLITUDE, OP]" in msg


def test_error_in_an_included_file_names_that_file(tmp_path):
    (tmp_path / "bc.inc").write_text("*BOUNDARY\nI.2, 9x, 2, 0.\n")
    msg = _refused(tmp_path, HEAD.format(mat="M") + "*INCLUDE, INPUT=bc.inc\n*END STEP\n")
    assert "bc.inc:2 " in msg and "line     : I.2, 9x, 2, 0." in msg


def test_command_exits_with_an_error_code(tmp_path):
    p = _write(tmp_path, BAD.format(mat="M"))
    r = subprocess.run([sys.executable, "-m", "dispsolver.cli.run_inp", p, "--out-dir", str(tmp_path / "o")],
                       capture_output=True, text=True, cwd=os.getcwd())
    assert r.returncode == 1
    assert "nothing was solved" in r.stderr
    assert "Completed Successfully" not in r.stdout


def test_valid_input_the_solver_does_not_represent_still_runs(tmp_path):
    text = HEAD.format(mat="M") + "I.2, 1, 1, 0.01\n*DLOAD\nI.E, HP, 1.0, 1.0, 0.\n*END STEP\n"
    with pytest.warns(UserWarning, match="HP"):
        s = run_inp_file(_write(tmp_path, text), out_dir=str(tmp_path / "o"), verbose=False)
    assert s


def test_correct_deck_runs(tmp_path):
    s = run_inp_file(_write(tmp_path, HEAD.format(mat="M") + "I.2, 1, 1, 0.01\n*END STEP\n"),
                     out_dir=str(tmp_path / "o"), verbose=False)
    assert s
