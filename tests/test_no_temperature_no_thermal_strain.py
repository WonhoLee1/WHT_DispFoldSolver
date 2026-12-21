"""*EXPANSION without any temperature in the model gives no thermal strain (Abaqus: initial temperature 0
everywhere, so the strain from the initial temperature is 0)."""
import contextlib
import io

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor

DECK = {2: """*NODE, NSET=ALL
1, 0., 0.
2, 1., 0.
3, 1., 1.
4, 0., 1.
*ELEMENT, TYPE=CPE4, ELSET=E
1, 1, 2, 3, 4
*NSET, NSET=BOT
1, 2
*NSET, NSET=LEFT
1, 4
*NSET, NSET=TOP
3, 4
""", 3: """*NODE, NSET=ALL
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*ELEMENT, TYPE=C3D8, ELSET=E
1, 1, 2, 3, 4, 5, 6, 7, 8
*NSET, NSET=BOT
1, 2, 5, 6
*NSET, NSET=LEFT
1, 4, 5, 8
*NSET, NSET=TOP
3, 4, 7, 8
"""}
REST = """*SOLID SECTION, ELSET=E, MATERIAL=M
1.,
*MATERIAL, NAME=M
*ELASTIC
1000., 0.
*EXPANSION
1.E-5,
*STEP, NLGEOM=NO
*STATIC
1., 1.
*BOUNDARY
BOT, 2, 2
LEFT, 1, 1
{extra}*END STEP
"""


def _solve(dim, temperature=None):
    extra = "ALL, 3, 3\n" if dim == 3 else ""
    _, model = _parse_source(DECK[dim] + REST.format(extra=extra), dim=dim, strict=True)
    ex = MultiStepExecutor(model, verbose=False, dim=dim)
    with contextlib.redirect_stdout(io.StringIO()):
        ex.initialize_solver()
        if temperature is not None:
            ex.solver.set_temperature(temperature, 0.0)
        assert all(ex.execute_step(step, from_parent_checkpoint=True) for step in model.steps.values())
    return np.asarray(ex.solver.u).reshape(-1, dim)


@pytest.mark.parametrize("dim", [2, 3])
def test_free_body_does_not_move(dim):
    np.testing.assert_allclose(_solve(dim), 0.0, atol=1e-14)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_temperature_that_is_given_still_expands(dim):
    u = _solve(dim, temperature=50.0)
    assert u[:, 1].max() == pytest.approx(50.0e-5, rel=1e-6)
