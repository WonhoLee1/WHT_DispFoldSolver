"""P1-2 T2 (seam S2): Coulomb friction from the input deck to the converged solution.

A soft unit block (secondary) is pressed on a wide flat rigid block and dragged along it. The main
surface stays flat, so in full slip the tangential reaction is exactly mu times the normal one.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.model.interaction import ContactProperty
from dispsolver.solver.step_executor import MultiStepExecutor
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D

MU, E = 0.3, 1.0e3


def _box(name, lo, hi, n):
    """Hexahedral part with node sets BOT and TOP and surfaces <name>_BOT and <name>_TOP."""
    axes = [np.linspace(a, b, k + 1) for a, b, k in zip(lo, hi, n)]
    nx, ny, nz = (k + 1 for k in n)
    node = lambda i, j, k: 1 + i + nx * (j + ny * k)
    lines = [f"*PART, NAME={name}", "*NODE"]
    lines += [f"{node(i, j, k)}, {axes[0][i]!r}, {axes[1][j]!r}, {axes[2][k]!r}".replace("np.float64(", "").replace(")", "")
              for k in range(nz) for j in range(ny) for i in range(nx)]
    lines += [f"*ELEMENT, TYPE=C3D8, ELSET=E_{name}"]
    layer = {0: [], n[2] - 1: []}
    e = 0
    for k in range(n[2]):
        for j in range(n[1]):
            for i in range(n[0]):
                e += 1
                low = [node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k)]
                lines.append(", ".join(map(str, [e, *low, *(a + nx * ny for a in low)])))
                if k in layer:
                    layer[k].append(e)
    for key, k in (("BOT", 0), ("TOP", nz - 1)):
        lines += [f"*NSET, NSET={key}"] + [str(node(i, j, k)) for j in range(ny) for i in range(nx)]
    for key, k, face in (("BOT", 0, "S1"), ("TOP", n[2] - 1, "S2")):
        lines += [f"*SURFACE, NAME={name}_{key}, TYPE=ELEMENT"] + [f"{el}, {face}" for el in layer[k]]
    lines += [f"*SOLID SECTION, ELSET=E_{name}, MATERIAL=M", "1.0,"]
    return lines


def _deck(tmp_path, *, behavior=("*SURFACE BEHAVIOR, AUGMENTED LAGRANGE",), friction=("*FRICTION", f"{MU}"),
          drag=0.7, increment=0.25):
    base = _box("BASE", (-1.0, -1.0, -1.0), (3.0, 2.0, 0.0), (3, 2, 1))
    base += ["*NODE, NSET=RP", "900, 0.0, 0.0, -1.0"]
    lines = ["*HEADING", "dragged block", *_box("SOFT", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2)), "*END PART",
             *base, "*END PART", "*ASSEMBLY, NAME=A",
             "*INSTANCE, NAME=S1, PART=SOFT", "*END INSTANCE", "*INSTANCE, NAME=B1, PART=BASE", "*END INSTANCE",
             "*SURFACE, NAME=SECONDARY, COMBINE=UNION", "S1.SOFT_BOT",
             "*SURFACE, NAME=MAIN, COMBINE=UNION", "B1.BASE_TOP", "*END ASSEMBLY",
             "*MATERIAL, NAME=M", "*ELASTIC", f"{E}, 0.3", "*RIGID BODY, REF NODE=B1.RP, ELSET=B1.E_BASE",
             "*SURFACE INTERACTION, NAME=INT", *behavior, *friction,
             "*CONTACT PAIR, INTERACTION=INT, TYPE=SURFACE TO SURFACE", "SECONDARY, MAIN",
             "*BOUNDARY", "B1.RP, 1, 6",
             "*STEP, NAME=PRESS, NLGEOM=YES", "*STATIC", "0.5, 1.0, 1e-5, 0.5",
             "*BOUNDARY", "S1.TOP, 1, 2", "S1.TOP, 3, 3, -0.02", "*END STEP",
             "*STEP, NAME=DRAG, NLGEOM=YES, INC=200", "*STATIC", f"{increment}, 1.0, 1e-5, {increment}",
             "*BOUNDARY", f"S1.TOP, 1, 1, {drag}", "S1.TOP, 2, 2", "S1.TOP, 3, 3, -0.02", "*END STEP"]
    path = tmp_path / "drag.inp"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _run(path, **kw):
    _, model = _parse_source(path, dim=3, strict=True)
    executor = MultiStepExecutor(model, verbose=False, dim=3, **kw)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            assert executor.execute_step(step, from_parent_checkpoint=True)
    return executor


def _reaction(executor):
    """Force the block exerts on the base, from the reaction at its reference node."""
    sys = executor.sys
    rp = int(sys.global_nsets["B1.RP"][0])
    return np.array([executor.solver.f_int[sys.dof_map.global_dof(rp, k)] for k in (1, 2, 3)])


@pytest.mark.parametrize("behavior", ["AUGMENTED LAGRANGE", "PRESSURE-OVERCLOSURE=HARD"])
def test_dragged_block_slides_at_mu_times_the_normal_force(tmp_path, behavior):
    executor = _run(_deck(tmp_path, behavior=(f"*SURFACE BEHAVIOR, {behavior}",)))
    contact, = [c for c in executor.solver.constraints if isinstance(c, FiniteSlidingDualMortar3D)]
    assert contact.mu == MU
    assert contact.elastic_slip == pytest.approx(0.005 * 0.5)  # Abaqus default fraction of the facet size
    fx, fy, fz = _reaction(executor)
    assert abs(fz) > 1.0
    assert abs(fx) == pytest.approx(MU * abs(fz), rel=1e-3)
    assert abs(fy) < 1e-3 * abs(fz)


def test_small_drag_sticks_and_gives_the_shear_stiffness_of_the_bonded_block(tmp_path):
    """Below the friction limit the base reaction depends on the elastic slip only through its tolerance."""
    forces = [_reaction(_run(_deck(tmp_path, drag=1e-3, friction=(f"*FRICTION, SLIP TOLERANCE={tol}", "0.9"))))[0]
              for tol in (1e-4, 1e-5)]
    slipping = _reaction(_run(_deck(tmp_path, drag=1e-3, friction=("*FRICTION", "0.0"))))[0]
    assert forces[0] == pytest.approx(forces[1], rel=2e-2)
    assert abs(forces[1]) > 0.1 and abs(slipping) < 1e-6 * abs(forces[1])


def test_result_after_sliding_does_not_depend_on_the_increment(tmp_path):
    coarse, fine = (_reaction(_run(_deck(tmp_path, increment=inc))) for inc in (0.5, 0.05))
    np.testing.assert_allclose(coarse, fine, rtol=1e-3, atol=1e-3 * abs(fine[2]))


@pytest.mark.parametrize("parameter, value, expected", [("ELASTIC SLIP", 1e-4, 1e-4), ("SLIP TOLERANCE", 0.02, 0.01)])
def test_friction_keyword_parameters_reach_the_contact(tmp_path, parameter, value, expected):
    _, model = _parse_source(_deck(tmp_path, friction=(f"*FRICTION, {parameter}={value}", f"{MU}")), dim=3, strict=True)
    solver, _ = model.create_solver(dim=3)
    contact, = [c for c in solver.constraints if isinstance(c, FiniteSlidingDualMortar3D)]
    assert contact.elastic_slip == pytest.approx(expected)


def test_pressure_dependent_friction_is_reported(tmp_path):
    reader, _ = _parse_source(_deck(tmp_path, friction=("*FRICTION", "0.3, , 1.0", "0.2, , 10.0")), dim=3, strict=False)
    assert any("*FRICTION" in d.message for d in reader.diagnostics.of("error"))


def test_unsupported_friction_formulation_is_refused():
    with pytest.raises(NotImplementedError, match="ROUGH"):
        ContactProperty(name="P").TangentialBehavior(formulation="ROUGH")
