"""RED for task1: auto contact stiffness must give thickness-independent pressure.

Thickness multiplies the unit-width result: at identical enforced displacement,
penetration, CPRESS and total_normal_force/thickness must be equal for
t = 0.5, 1.0, 2.0. Covers every auto stiffness (no explicit law table/stiffness):

- HARD penalty auto (k_default_hard = 10*k_ref), rigid line + deformable NTS
- soft LINEAR auto (softness_scale default, no table -> K_target from auto area)
- augmented Lagrangian auto (no explicit penalty_stiffness)
- characterization (already invariant): mortar finite/small-dual auto

User-given penalty_stiffness is untouched by the fix and is not tested here
(explicit paths are pinned by test_a6_2d_contact_thickness.py).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dispsolver.model import Model, Part
from dispsolver.model.set import Surface

L_TOTAL = 1.0
DEPTH = 0.01
EXPECTED_SEG_LENGTHS = np.array([0.15, 0.5, 0.35], dtype=np.float64)


def _build_auto_case(thickness, master_kind, auto_mode, *, pass_sys=True):
    """2D contact with an AUTO stiffness (no explicit law table or stiffness).

    auto_mode: 'hard' (HARD, auto k), 'soft' (SOFT_LINEAR, no table),
    'al' (HARD + AUGMENTED_LAGRANGE, auto k).
    """
    model = Model("A6AUTO", dim=2)
    mat = model.Material("M")
    mat.Elastic(table=((1000.0, 0.0),))

    p = Part("BLK", dim=2)
    model.add_part(p)
    p.Node(1, 0.0, 0.0)
    p.Node(2, 0.3, 0.0)
    p.Node(3, 1.0, 0.0)
    p.Node(4, 0.0, 1.0)
    p.Node(5, 0.3, 1.0)
    p.Node(6, 1.0, 1.0)
    p.Element(1, "CPE4", [1, 2, 5, 4])
    p.Element(2, "CPE4", [2, 3, 6, 5])
    p.Set("ALL_E", elements=[1, 2])
    sec_kw = {} if thickness is None else {"thickness": thickness}
    model.HomogeneousSolidSection("SEC_S", material="M", **sec_kw)
    p.SectionAssignment("ALL_E", "SEC_S")
    s_bot = Surface(name="S_BOT")
    s_bot.add_face(1, 1)
    s_bot.add_face(2, 1)
    p.surfaces["S_BOT"] = s_bot
    model.root_assembly.Instance("BLK-1", p)

    if master_kind == "rigid":
        from dispsolver.model.interaction import AnalyticalRigidSurface
        master_ref = AnalyticalRigidSurface("FLOOR", point=(0.0, 0.0), normal=(0.0, 1.0))
    else:
        pm = Part("MBLK", dim=2)
        model.add_part(pm)
        pm.Node(1, -1.0, -1.0)
        pm.Node(2, 2.0, -1.0)
        pm.Node(3, 2.0, 0.0)
        pm.Node(4, -1.0, 0.0)
        pm.Element(1, "CPE4", [1, 2, 3, 4])
        pm.Set("M_E", elements=[1])
        model.HomogeneousSolidSection("SEC_M", material="M", **sec_kw)
        pm.SectionAssignment("M_E", "SEC_M")
        s_top = Surface(name="M_TOP")
        s_top.add_face(1, 3)
        pm.surfaces["M_TOP"] = s_top
        model.root_assembly.Instance("MBLK-1", pm)
        master_ref = "M_TOP"

    prop = model.ContactProperty(f"PROP_AUTO_{auto_mode.upper()}")
    if auto_mode == "hard":
        prop.NormalBehavior(pressureOverclosure="HARD")
        enforcement, discretization = "PENALTY", "NODE_TO_SURFACE"
    elif auto_mode == "soft":
        prop.NormalBehavior(pressureOverclosure="LINEAR")
        enforcement, discretization = "PENALTY", "NODE_TO_SURFACE"
    elif auto_mode == "al":
        prop.NormalBehavior(pressureOverclosure="HARD")
        enforcement, discretization = "AUGMENTED_LAGRANGE", "NODE_TO_SURFACE"
    else:
        raise ValueError(auto_mode)

    cp = model.ContactPair(
        "CP",
        createStepName="Initial",
        main=master_ref,
        secondary="S_BOT",
        interactionProperty=prop,
        sliding="FINITE",
        constraint_enforcement=enforcement,
        discretization=discretization,
        adjust=False,
    )
    sys2 = model.build_solver_system(solver_dim=2)
    mesh2 = sys2.to_mesh2d()
    build_kw = {"materials": sys2.materials_by_pid}
    if pass_sys:
        build_kw["sys"] = sys2
    constraint = cp.build_runtime_constraint(mesh2, sys2.nid_to_idx, sys2.coords, model=model, **build_kw)

    slave_indices = [0, 1, 2]
    slave_y_dofs = np.array([2 * idx + 1 for idx in slave_indices], dtype=np.int64)
    u = np.zeros(len(sys2.coords) * 2, dtype=np.float64)
    u[slave_y_dofs] = -DEPTH
    return constraint, u, slave_indices, slave_y_dofs


def _assemble(constraint, u: np.ndarray):
    if hasattr(constraint, "reproject_deformed"):
        constraint.reproject_deformed(u)
    res = constraint.assemble(u)
    if len(res[0].shape) == 2:
        return res
    f_c, (rows, cols, data), stats = res
    return csr_matrix((data, (rows, cols)), shape=(len(u), len(u))), f_c, stats


@pytest.mark.parametrize("path", ["rigid_line", "deformable_nts"])
@pytest.mark.parametrize("auto_mode", ["hard", "soft", "al"])
def test_auto_stiffness_thickness_invariant(path, auto_mode):
    """Auto stiffness: same displacement -> same penetration, CPRESS, total/t for t in {0.5, 1, 2}."""
    mkind = "rigid" if path == "rigid_line" else "deformable"
    results = {}
    for thickness in (0.5, 1.0, 2.0):
        constraint, u, slave_indices, slave_y_dofs = _build_auto_case(thickness, mkind, auto_mode)
        _, f_c, stats = _assemble(constraint, u)
        out = constraint.nodal_output(u)
        results[thickness] = {
            "pen": np.array([out.opening[i] for i in range(len(out.node_ids))]),
            "cpress": np.asarray(out.pressure, dtype=float),
            "total": float(stats["total_normal_force"]),
            "total_per_t": float(stats["total_normal_force"]) / thickness,
            "per_node": float(-f_c[slave_y_dofs].sum()) / thickness,
        }
    ref = results[1.0]
    for thickness in (0.5, 2.0):
        got = results[thickness]
        np.testing.assert_allclose(got["pen"], ref["pen"], rtol=1e-12, atol=0.0,
                                   err_msg=f"{path}/{auto_mode} t={thickness}: penetration")
        np.testing.assert_allclose(got["cpress"], ref["cpress"], rtol=1e-9,
                                   err_msg=f"{path}/{auto_mode} t={thickness}: CPRESS")
        assert got["total_per_t"] == pytest.approx(ref["total_per_t"], rel=1e-9)
        assert got["per_node"] == pytest.approx(ref["per_node"], rel=1e-9)


def _build_mortar_auto(thickness, mortar_kind, enforcement):
    """2D mortar with auto stiffness (HARD, E/h based, no explicit stiffness)."""
    model = Model("A6AUTOM", dim=2)
    mat = model.Material("M")
    mat.Elastic(table=((1000.0, 0.0),))
    p = Part("BLK", dim=2)
    model.add_part(p)
    y_gap = 0.005 if mortar_kind == "small_dual" else 0.0
    p.Node(1, 0.0, y_gap)
    p.Node(2, 0.3, y_gap)
    p.Node(3, 1.0, y_gap)
    p.Node(4, 0.0, y_gap + 1.0)
    p.Node(5, 0.3, y_gap + 1.0)
    p.Node(6, 1.0, y_gap + 1.0)
    p.Element(1, "CPE4", [1, 2, 5, 4])
    p.Element(2, "CPE4", [2, 3, 6, 5])
    p.Set("ALL_E", elements=[1, 2])
    model.HomogeneousSolidSection("SEC_S", material="M", thickness=thickness)
    p.SectionAssignment("ALL_E", "SEC_S")
    s_bot = Surface(name="S_BOT")
    s_bot.add_face(1, 1)
    s_bot.add_face(2, 1)
    p.surfaces["S_BOT"] = s_bot
    pm = Part("MBLK", dim=2)
    model.add_part(pm)
    pm.Node(1, -1.0, -1.0)
    pm.Node(2, 2.0, -1.0)
    pm.Node(3, 2.0, 0.0)
    pm.Node(4, -1.0, 0.0)
    pm.Element(1, "CPE4", [1, 2, 3, 4])
    pm.Set("M_E", elements=[1])
    model.HomogeneousSolidSection("SEC_M", material="M", thickness=thickness)
    pm.SectionAssignment("M_E", "SEC_M")
    s_top = Surface(name="M_TOP")
    s_top.add_face(1, 3)
    pm.surfaces["M_TOP"] = s_top
    model.root_assembly.Instance("BLK-1", p)
    model.root_assembly.Instance("MBLK-1", pm)
    prop = model.ContactProperty("PROP_M")
    prop.NormalBehavior(pressureOverclosure="HARD")
    sliding = "FINITE" if mortar_kind == "finite_dual" else "SMALL"
    discretization = "SURFACE_TO_SURFACE" if mortar_kind == "finite_dual" else "NODE_TO_SURFACE"
    cp = model.ContactPair(
        "CP", createStepName="Initial", main="M_TOP", secondary="S_BOT",
        interactionProperty=prop, sliding=sliding,
        constraint_enforcement=enforcement,
        discretization=discretization, adjust=False,
    )
    sys2 = model.build_solver_system(solver_dim=2)
    mesh2 = sys2.to_mesh2d()
    c = cp.build_runtime_constraint(mesh2, sys2.nid_to_idx, sys2.coords, model=model,
                                    materials=sys2.materials_by_pid, sys=sys2)
    u = np.zeros(len(sys2.coords) * 2, dtype=np.float64)
    u[np.array([2 * idx + 1 for idx in (0, 1, 2)])] = -(y_gap + DEPTH)
    return c, u


@pytest.mark.parametrize("mortar_kind,enforcement", [
    ("finite_dual", "PENALTY"),
    ("finite_dual", "AUGMENTED_LAGRANGE"),
    ("small_dual", "PENALTY"),
])
def test_mortar_auto_stiffness_thickness_invariant(mortar_kind, enforcement):
    """Characterization: mortar auto stiffness (E/h) is already thickness-independent."""
    results = {}
    for thickness in (0.5, 1.0, 2.0):
        c, u = _build_mortar_auto(thickness, mortar_kind, enforcement)
        _, f_c, stats = _assemble(c, u)
        out = c.nodal_output(u)
        slave_mask = np.isin(out.node_ids, [1, 2, 3])
        results[thickness] = (np.asarray(out.pressure)[slave_mask],
                              float(stats["total_normal_force"]) / thickness)
    ref_p, ref_t = results[1.0]
    for thickness in (0.5, 2.0):
        got_p, got_t = results[thickness]
        np.testing.assert_allclose(got_p, ref_p, rtol=1e-9)
        assert got_t == pytest.approx(ref_t, rel=1e-9)
