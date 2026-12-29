"""P5-1a T1 (seam S1): deck temperatures reach the solver as a nodal array, increment by increment.

docs/prd/P5-1a_prescribed_temperature_thermal_strain.md. Observed through
``solver.history_temperature`` (one nodal array per converged increment, beside
``history_t``; the Abaqus NT output) and ``solver.nodal_temperature``.
Expected values are hand values of the Abaqus rules (Keywords Guide *TEMPERATURE,
Analysis Guide "Predefined Fields"):
  * a node with no initial condition starts at 0;
  * without AMPLITUDE the value follows the step's default variation: RAMP from the
    value at the start of the step to the new magnitude in a static step, or
    applied at once with *STEP, AMPLITUDE=STEP;
  * with AMPLITUDE the value is magnitude x amplitude(t);
  * a temperature not redefined keeps its value in the next step;
  * OP=NEW removes the existing temperatures: the nodes left out go back to their
    initial value, following the step's default variation.
No material here has *EXPANSION, so the displacement stays zero.
"""
import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp


def mesh(dim):
    xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
    if dim == 2:
        nodes = "".join(f"{i}, {x}., {y}.\n" for i, (x, y) in enumerate(xy, 1))
        elem, top, n = "CPE4", "3,4", 4
    else:
        nodes = "".join(f"{i + 4 * k}, {x}., {y}., {k}.\n" for k in (0, 1) for i, (x, y) in enumerate(xy, 1))
        elem, top, n = "C3D8", "3,4,7,8", 8
    conn = ",".join(str(i) for i in range(1, n + 1))
    fixed = "ALLN,1,%d\n" % dim
    return (f"*HEADING\nt\n*NODE\n{nodes}*ELEMENT, TYPE={elem}, ELSET=E\n1,{conn}\n"
            f"*NSET, NSET=ALLN, GENERATE\n1,{n},1\n*NSET, NSET=TOP\n{top}\n"
            "*SOLID SECTION, ELSET=E, MATERIAL=M\n1.,\n*MATERIAL, NAME=M\n*ELASTIC\n1000., 0.3\n"
            f"*BOUNDARY\n{fixed}")


def step(name, body, dt=0.25, period=1.0, amplitude=""):
    amp = f", AMPLITUDE={amplitude}" if amplitude else ""
    return f"*STEP, NAME={name}{amp}\n*STATIC, DIRECT\n{dt},{period}\n{body}*END STEP\n"


def run(tmp_path, text):
    path = tmp_path / "d.inp"
    path.write_text(text)
    out = execute_inp(str(path), verbose=False)
    assert out["converged"]
    solver = out["solver"]
    assert np.abs(solver.u).max() == 0.0          # no *EXPANSION: temperature alone moves nothing
    return solver


def by_node(solver, values):
    """Nodal temperature array in node-id order 1..n."""
    row = solver.mesh.node_id_to_index()
    return np.array([values[row[nid]] for nid in sorted(row)])


def history(solver):
    """{step time: temperatures in node-id order} of the last step run."""
    assert len(solver.history_temperature) == len(solver.history_t)
    return {round(t, 9): by_node(solver, T) for t, T in zip(solver.history_t, solver.history_temperature)}


IC = "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nTOP, 30.\n"


def initial(dim):
    """Initial temperatures in node-id order: TOP at 30, the rest at 0 (no initial condition)."""
    top = {3, 4} if dim == 2 else {3, 4, 7, 8}
    return np.array([30.0 if i in top else 0.0 for i in range(1, (4 if dim == 2 else 8) + 1)])


@pytest.mark.parametrize("dim", [2, 3])
def test_initial_condition_and_nodes_without_one(tmp_path, dim):
    solver = run(tmp_path, mesh(dim) + IC + step("S1", ""))
    h = history(solver)
    for T in h.values():
        np.testing.assert_array_equal(T, initial(dim))


@pytest.mark.parametrize("dim", [2, 3])
def test_static_step_ramps_from_the_start_value(tmp_path, dim):
    solver = run(tmp_path, mesh(dim) + IC + step("S1", "*TEMPERATURE\nALLN, 100.\n"))
    h, T_I = history(solver), initial(dim)
    for t in (0.0, 0.25, 0.5, 1.0):
        np.testing.assert_allclose(h[t], T_I + t * (100.0 - T_I), rtol=0, atol=1e-12)
    np.testing.assert_allclose(by_node(solver, solver.nodal_temperature), 100.0, rtol=0, atol=1e-12)


def test_step_amplitude_step_applies_at_once(tmp_path):
    solver = run(tmp_path, mesh(3) + IC + step("S1", "*TEMPERATURE\nALLN, 100.\n", amplitude="STEP"))
    h = history(solver)
    for t in (0.25, 0.5, 1.0):
        np.testing.assert_allclose(h[t], 100.0, rtol=0, atol=1e-12)


def test_amplitude_scales_the_magnitude(tmp_path):
    amp = "*AMPLITUDE, NAME=A\n0., 0., 1., 0.5\n"
    solver = run(tmp_path, mesh(3) + IC + amp + step("S1", "*TEMPERATURE, AMPLITUDE=A\nALLN, 100.\n"))
    h = history(solver)
    for t in (0.25, 0.5, 1.0):
        np.testing.assert_allclose(h[t], 100.0 * 0.5 * t, rtol=0, atol=1e-12)


def test_node_number_on_the_data_line(tmp_path):
    solver = run(tmp_path, mesh(3) + IC + step("S1", "*TEMPERATURE\n1, 50.\n", amplitude="STEP"))
    expected = initial(3)
    expected[0] = 50.0
    np.testing.assert_allclose(by_node(solver, solver.nodal_temperature), expected, rtol=0, atol=1e-12)


def test_temperature_is_kept_in_the_next_step(tmp_path):
    text = mesh(3) + IC + step("S1", "*TEMPERATURE\nALLN, 100.\n") + step("S2", "")
    h = history(run(tmp_path, text))                     # step S2's increments
    for T in h.values():
        np.testing.assert_allclose(T, 100.0, rtol=0, atol=1e-12)


def test_op_new_returns_the_others_to_their_initial_value(tmp_path):
    text = (mesh(3) + IC + step("S1", "*TEMPERATURE\nALLN, 100.\n")
            + step("S2", "*TEMPERATURE, OP=NEW\n1, 60.\n"))
    h, T_I = history(run(tmp_path, text)), initial(3)
    for t in (0.0, 0.5, 1.0):
        expected = 100.0 + t * (T_I - 100.0)             # back to 30 (TOP) or 0, ramped
        expected[0] = 100.0 + t * (60.0 - 100.0)          # node 1 to its new value
        np.testing.assert_allclose(h[t], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dim, element", [(2, "CPE4RH"), (3, "C3D8_FBAR")])
def test_expansion_on_an_element_without_thermal_strain_is_refused(tmp_path, dim, element):
    # T2 subtracts the thermal strain in the C3D8 kernel only; elsewhere it would be dropped silently
    text = mesh(dim).replace("*ELASTIC\n1000., 0.3\n", "*ELASTIC\n1000., 0.3\n*EXPANSION\n1e-5\n") \
        + step("S1", "*TEMPERATURE\nALLN, 100.\n")
    text = text.replace("TYPE=C3D8,", f"TYPE={element},").replace("TYPE=CPE4,", f"TYPE={element},")
    path = tmp_path / "d.inp"
    path.write_text(text)
    with pytest.raises(NotImplementedError, match="EXPANSION"):
        execute_inp(str(path), verbose=False)
