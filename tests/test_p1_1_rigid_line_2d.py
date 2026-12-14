"""P1-1 (PRD R3): 2D node-to-surface contact applies what the interaction property asks for.

A unit block (plane strain, nu = 0) is squeezed by DELTA from the top against the line y = 0 or
against an equal block below it.  Its two bottom nodes are the slaves, so
F = DELTA / (n / E + 1 / (2 k)) with n blocks and nodal contact stiffness k.
"""
from __future__ import annotations

import numpy as np
import pytest

from dispsolver.model.interaction import AnalyticalRigidSurface, ContactControl
from dispsolver.model.model import Model
from dispsolver.solver.step_executor import MultiStepExecutor

E, DELTA = 1.0e3, 1.0e-3


def _run(*, master="LINE", enforcement="PENALTY", friction=None, control=None, **normal):
    m = Model(name="Line", dim=2)
    p = m.Part("P", dim=2)
    for nid, xy in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], start=1):
        p.add_node(nid, list(xy))
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    mat = m.Material(name="M", mat_type="ELASTIC")
    mat.E, mat.nu = E, 0.0
    m.SolidSection(name="Sec", material="M")
    p.SectionAssignment(region=p.Set(name="ALL", elements=[1]), sectionName="Sec")
    p.Set(name="BOT", nodes=[1, 2])
    p.Set(name="TOP", nodes=[3, 4])
    m.root_assembly.Instance(name="I", part=p)
    low = m.Part("LOW", dim=2)
    for nid, xy in enumerate([(0.0, -1.0), (1.0, -1.0), (1.0, 0.0), (0.0, 0.0)], start=1):
        low.add_node(nid, list(xy))
    low.add_element(1, "CPE4", [1, 2, 3, 4])
    low.SectionAssignment(region=low.Set(name="ALL", elements=[1]), sectionName="Sec")
    low.Set(name="BASE", nodes=[1, 2])
    if master == "RIGID":
        low.add_node(9, [0.5, -1.0])
        low.Set(name="RP", nodes=[9])
    if master != "LINE":
        m.root_assembly.Instance(name="J", part=low)
    if master == "RIGID":
        m.RigidBody(name="R", refPoint="J.RP", elset="J.ALL")
    line = AnalyticalRigidSurface(name="FLOOR", point=[0.0, 0.0, 0.0], normal=[0.0, 1.0, 0.0])
    prop = m.ContactProperty(name="INT")
    prop.NormalBehavior(**(normal or {"pressureOverclosure": "HARD"}))
    if friction:
        prop.TangentialBehavior(formulation="PENALTY", table=((friction,),))
    st = m.StaticStep(name="S", time_period=1.0, nlgeom=False, dt_init=0.5, dt_max=0.5)
    st.parent_model = m
    m.ContactPair(name="C", createStepName="S", main=line if master == "LINE" else [(8, 7)], secondary="I.BOT", interactionProperty=prop,
                  constraint_enforcement=enforcement, contact_controls=control)
    # the rigid block does the squeezing itself, so the slaves face nodes that move by elimination only
    m.DisplacementBC(name="Top", createStepName="S", region="I.TOP", u1=0.0, u2=0.0 if master == "RIGID" else -DELTA)
    if master == "RIGID":
        m.DisplacementBC(name="Rp", createStepName="S", region="J.RP", u1=0.0, u2=DELTA, ur3=0.0)
    if master == "BLOCK":
        m.DisplacementBC(name="Base", createStepName="S", region="J.BASE", u1=0.0, u2=0.0)
    ex = MultiStepExecutor(m, verbose=False, dim=2)
    assert ex.execute_step(st, from_parent_checkpoint=True)
    _, f_int = ex.solver.assemble_system(ex.solver.u, dt=1.0)
    return -sum(f_int[ex.solver.dof_map.transl_dofs[i, 1]] for i in ex.sys.global_nsets["I.TOP"])


@pytest.mark.parametrize("master, blocks", [("LINE", 1), ("BLOCK", 2), ("RIGID", 1)])
def test_augmented_lagrange_removes_the_penalty_compliance(master, blocks):
    control = ContactControl(name="TIGHT", absolute_penetration_tolerance=1e-10)
    force = _run(master=master, enforcement="AUGMENTED_LAGRANGE", control=control)
    assert force == pytest.approx(E * DELTA / blocks, rel=1e-6)


@pytest.mark.parametrize("master, blocks", [("LINE", 1), ("BLOCK", 2)])
def test_soft_linear_slope_is_the_contact_stiffness(master, blocks):
    k = 2.0e3
    force = _run(master=master, pressureOverclosure="LINEAR", table=((k,),))
    assert force == pytest.approx(DELTA / (blocks / E + 1.0 / (2.0 * k)), rel=1e-3)


@pytest.mark.parametrize("master", ["LINE", "BLOCK"])
def test_flat_part_of_a_tabular_law_still_carries_its_force(master):
    """Table: 0 at touch, 0.2 from an overclosure of 1e-5 on: zero stiffness, constant force on both nodes."""
    force = _run(master=master, pressureOverclosure="TABULAR", table=((0.0, 0.0), (0.2, 1e-5), (0.2, 1.0)))
    assert force == pytest.approx(0.4, rel=1e-6)


def test_friction_is_refused():
    with pytest.raises(NotImplementedError, match="friction"):
        _run(friction=0.3)
