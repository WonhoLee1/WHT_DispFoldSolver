"""*AMPLITUDE, TIME=TOTAL TIME: loads and prescribed displacements of a later step, against hand values.

Unit square (2D) or cube (3D) with nu = 0, NLGEOM=NO, stretched in y: u_top = F L / (E A).
Step 1 lasts 1.0 and step 2 lasts 2.0, so step 2 runs over total time 1..3.
"""
import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp

AMPLITUDE = "*AMPLITUDE, NAME=A{time}\n0.,0.,1.,0.2,3.,1.\n"
TOTAL, STEP_TIME = ", TIME=TOTAL TIME", ""


def mesh(dim):
    xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
    if dim == 2:
        nodes = "".join(f"{i}, {x}., {y}.\n" for i, (x, y) in enumerate(xy, 1))
        elem, top, bottom, left = "CPE4", "3,4", "1,2", "1,4"
    else:
        nodes = "".join(f"{i + 4 * k}, {x}., {y}., {k}.\n" for k in (0, 1) for i, (x, y) in enumerate(xy, 1))
        elem, top, bottom, left = "C3D8", "3,4,7,8", "1,2,5,6", "1,4,5,8"
    conn = ",".join(str(i) for i in range(1, 4 * (dim - 1) + 1))
    z = "*NSET, NSET=BACK\n1,2,3,4\n" if dim == 3 else ""
    return (f"*HEADING\nt\n*NODE\n{nodes}*ELEMENT, TYPE={elem}, ELSET=E\n1,{conn}\n*NSET, NSET=TOP\n{top}\n"
            f"*NSET, NSET=BOTTOM\n{bottom}\n*NSET, NSET=LEFT\n{left}\n{z}*SOLID SECTION, ELSET=E, MATERIAL=M\n1.,\n"
            "*MATERIAL, NAME=M\n*ELASTIC\n1000., 0.\n")


def deck(dim, time, drive, second=""):
    fixed = "BOTTOM,2,2\nLEFT,1,1\n" + ("BACK,3,3\n" if dim == 3 else "")
    per_node = 10.0 / (2 if dim == 2 else 4)            # total force 10
    loads = {"load": f"*CLOAD, AMPLITUDE=A\nTOP,2,{per_node}\n",
             "bc": "*BOUNDARY, AMPLITUDE=A\nTOP,2,2,0.01\n"}
    step = "*STEP, NAME=S{n}\n*STATIC, DIRECT\n{dt},{period}\n{body}*END STEP\n"
    return (mesh(dim) + AMPLITUDE.format(time=time) + f"*BOUNDARY\n{fixed}"
            + step.format(n=1, dt=0.5, period=1.0, body=loads[drive])
            + step.format(n=2, dt=1.0, period=2.0, body=second))


def top_displacement(tmp_path, text, dim, **kwargs):
    path = tmp_path / "d.inp"
    path.write_text(text)
    out = execute_inp(str(path), verbose=False, **kwargs)
    assert out["converged"]
    dofs = len(out["u"]) // (4 if dim == 2 else 8)
    u = np.asarray(out["u"]).reshape(-1, dofs)[[2, 3] if dim == 2 else [2, 3, 6, 7], 1]
    assert np.ptp(u) < 1e-12
    return float(u[0])


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("drive", ["load", "bc"])
def test_step_two_follows_the_total_time_amplitude(tmp_path, dim, drive):
    # total time 3 at the end of step 2: amplitude 1.0, so u = 10 * 1.0 / 1000 (or 0.01 * 1.0)
    assert top_displacement(tmp_path, deck(dim, TOTAL, drive), dim) == pytest.approx(0.01, rel=1e-9)


@pytest.mark.parametrize("drive", ["load", "bc"])
def test_step_one_value(tmp_path, drive):
    text = deck(2, TOTAL, drive)
    one = text[:text.index("*STEP, NAME=S2")]
    assert top_displacement(tmp_path, one, 2) == pytest.approx(0.002, rel=1e-9)


@pytest.mark.parametrize("drive", ["load", "bc"])
def test_step_time_amplitude_is_held_in_the_next_step(tmp_path, drive):
    assert top_displacement(tmp_path, deck(2, STEP_TIME, drive), 2) == pytest.approx(0.002, rel=1e-9)


def test_redefined_load_in_step_two(tmp_path):
    second = "*CLOAD, AMPLITUDE=A\nTOP,2,10.\n"           # 10 per node now: total 20
    assert top_displacement(tmp_path, deck(2, TOTAL, "load", second), 2) == pytest.approx(0.02, rel=1e-9)


def test_restart_in_the_middle_of_step_two(tmp_path):
    base = deck(2, TOTAL, "load")
    write = base.replace("*STATIC, DIRECT\n", "*STATIC, DIRECT\n", 1).replace(
        "*END STEP\n", "*RESTART, WRITE, FREQUENCY=1\n*END STEP\n")
    top_displacement(tmp_path, write, 2, job="old", restart_dir=str(tmp_path))
    read = base.replace("*STEP, NAME=S1", "*RESTART, READ, STEP=2, INC=1\n*STEP, NAME=S1")
    got = top_displacement(tmp_path, read, 2, job="new", restart_dir=str(tmp_path), oldjob="old")
    assert got == pytest.approx(0.01, rel=1e-9)


def test_legacy_reader_refuses_total_time(tmp_path):
    from dispsolver.io import read_abaqus_input
    path = tmp_path / "d.inp"
    path.write_text(deck(2, TOTAL, "bc"))
    with pytest.raises(NotImplementedError, match="TOTAL TIME"):
        read_abaqus_input(str(path))
