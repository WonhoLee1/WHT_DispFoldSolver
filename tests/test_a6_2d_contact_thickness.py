"""RED tests for A6: 2D contact must scale area/tractions by *SOLID SECTION out-of-plane
thickness across rigid line, deformable NTS, and mortar paths, while keeping CPRESS
thickness-independent.

Analytical targets for block width L = 1.0, penetration h = 0.01 (or 0.05):
- Softened laws: total normal force = p(h) * L * thickness; CPRESS = p(h) (invariant).
- Mortar (finite dual, small dual, small Nitsche): total normal force = p(h) * L * thickness; CPRESS = p(h).
- Hard penalty NTS with explicit nodal spring K: nodal force is f_mag = K * h (thickness-independent),
  while CPRESS = f_mag / (L_i * thickness) divides by the thickness-scaled tributary area.
- Default / thickness = 1.0 must produce bit-identical behavior to omitted thickness.
"""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dispsolver.constraint3d.pressure_overclosure import ExponentialSoftLaw, LinearSoftLaw, TabularSoftLaw
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.model import Model, Part
from dispsolver.model.dof_map import DofMap
from dispsolver.model.interaction import AnalyticalRigidSurface
from dispsolver.model.set import Surface
from dispsolver.output.contact_fields import recover_contact_fields

L_TOTAL = 1.0
DEPTH = 0.01
EXPECTED_SEG_LENGTHS = np.array([0.15, 0.5, 0.35], dtype=np.float64)


def _soft_prop_and_law(model: Model, law_kind: str):
    prop = model.ContactProperty(f"PROP_{law_kind.upper()}")
    if law_kind == "linear":
        k_slope = 500.0
        prop.NormalBehavior(pressureOverclosure="LINEAR", table=((k_slope, 0.0),))
        return prop, LinearSoftLaw(k=k_slope, c0=0.0)
    if law_kind == "exponential":
        c0, p0 = 0.02, 3.0
        prop.NormalBehavior(pressureOverclosure="EXPONENTIAL", table=((c0, p0),))
        return prop, ExponentialSoftLaw(c0=c0, p0=p0)
    if law_kind == "tabular":
        pts = ((0.0, -0.02), (1.0, 0.0), (6.0, 0.05), (21.0, 0.2))
        prop.NormalBehavior(pressureOverclosure="TABULAR", table=pts)
        return prop, TabularSoftLaw(h_pts=[-0.02, 0.0, 0.05, 0.2], p_pts=[0.0, 1.0, 6.0, 21.0])
    raise ValueError(law_kind)


def _build_2d_model_case(
    thickness: float | None,
    master_kind: str,
    law_kind: str,
    *,
    sliding: str = "FINITE",
    enforcement: str = "PENALTY",
    discretization: str = "NODE_TO_SURFACE",
    y_gap: float = 0.0,
    mu: float = 0.0,
    pass_sys: bool = True,
):
    model = Model("A6_2D", dim=2)
    mat = model.Material("M")
    mat.Elastic(table=((1000.0, 0.0),))

    p = Part("BLK", dim=2)
    model.add_part(p)
    p.Node(1, 0.0, y_gap)
    p.Node(2, 0.3, y_gap)
    p.Node(3, 1.0, y_gap)
    p.Node(4, 0.0, y_gap + 1.0)
    p.Node(5, 0.3, y_gap + 1.0)
    p.Node(6, 1.0, y_gap + 1.0)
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
        master_ref = AnalyticalRigidSurface("FLOOR", point=(0.0, 0.0), normal=(0.0, 1.0))
    elif pass_sys:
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
    else:
        # Single-part setup so local element/node IDs match global IDs when sys is omitted
        p.Node(7, -1.0, -1.0)
        p.Node(8, 2.0, -1.0)
        p.Node(9, 2.0, 0.0)
        p.Node(10, -1.0, 0.0)
        p.Element(3, "CPE4", [7, 8, 9, 10])
        p.Set("M_E", elements=[3])
        model.HomogeneousSolidSection("SEC_M", material="M", **sec_kw)
        p.SectionAssignment("M_E", "SEC_M")
        s_top = Surface(name="M_TOP")
        s_top.add_face(3, 3)
        p.surfaces["M_TOP"] = s_top
        master_ref = "M_TOP"

    if law_kind == "hard":
        prop = model.ContactProperty("PROP_HARD")
        prop.NormalBehavior(pressureOverclosure="HARD")
        ref_law = LinearSoftLaw(k=500.0, c0=0.0)
        explicit_k = 500.0
    else:
        prop, ref_law = _soft_prop_and_law(model, law_kind)
        explicit_k = None

    if mu > 0.0:
        prop.TangentialBehavior(table=((mu,),))

    cp = model.ContactPair(
        "CP",
        createStepName="Initial",
        main=master_ref,
        secondary="S_BOT",
        interactionProperty=prop,
        sliding=sliding,
        constraint_enforcement=enforcement,
        discretization=discretization,
        adjust=False,
    )
    sys2 = model.build_solver_system(solver_dim=2)
    mesh2 = sys2.to_mesh2d()
    build_kw = {"materials": sys2.materials_by_pid}
    if explicit_k is not None:
        build_kw["penalty_stiffness"] = explicit_k
    if pass_sys:
        build_kw["sys"] = sys2
    constraint = cp.build_runtime_constraint(mesh2, sys2.nid_to_idx, sys2.coords, model=model, **build_kw)

    slave_indices = [0, 1, 2]
    slave_y_dofs = np.array([2 * idx + 1 for idx in slave_indices], dtype=np.int64)
    u = np.zeros(len(sys2.coords) * 2, dtype=np.float64)
    u[slave_y_dofs] = -(y_gap + DEPTH)
    return constraint, u, slave_indices, slave_y_dofs, ref_law, sys2, mesh2


def _recover_cpress(constraint, mesh2, u: np.ndarray) -> np.ndarray:
    solver_stub = SimpleNamespace(
        mesh=mesh2,
        dof_map=DofMap.uniform(mesh2.num_nodes, 2),
        u=u,
        constraints=[constraint],
    )
    return recover_contact_fields(solver_stub, ["CPRESS"], dim=2)["CPRESS"].data[:3]


def _assemble(constraint, u: np.ndarray):
    if hasattr(constraint, "reproject_deformed"):
        constraint.reproject_deformed(u)
    res = constraint.assemble(u)
    if len(res[0].shape) == 2:
        return res
    f_c, (rows, cols, data), stats = res
    return csr_matrix((data, (rows, cols)), shape=(len(u), len(u))), f_c, stats


@pytest.mark.parametrize("path", ["rigid_line", "deformable_nts"])
@pytest.mark.parametrize("law_kind", ["linear", "exponential", "tabular"])
@pytest.mark.parametrize("thickness", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("pass_sys", [True, False])
def test_2d_soft_laws_force_scales_with_thickness_and_cpress_invariant(path, law_kind, thickness, pass_sys):
    """Softened 2D laws scale nodal force by length*thickness while CPRESS == p(h) remains invariant."""
    mkind = "rigid" if path == "rigid_line" else "deformable"
    constraint, u, slave_indices, slave_y_dofs, ref_law, _, mesh2 = _build_2d_model_case(
        thickness, mkind, law_kind, pass_sys=pass_sys
    )
    assert constraint.slave_area is not None
    np.testing.assert_allclose(constraint.slave_area(u)[slave_indices], EXPECTED_SEG_LENGTHS * thickness, rtol=1e-12)

    p_expected, _ = ref_law.evaluate(DEPTH)
    f_total_expected = p_expected * L_TOTAL * thickness

    _, f_c, stats = _assemble(constraint, u)
    assert float(-f_c[slave_y_dofs].sum()) == pytest.approx(f_total_expected, rel=1e-9)
    assert float(stats["total_normal_force"]) == pytest.approx(f_total_expected, rel=1e-9)

    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, p_expected, rtol=1e-9)

    np.testing.assert_allclose(_recover_cpress(constraint, mesh2, u), p_expected, rtol=1e-9)


@pytest.mark.parametrize(
    "mortar_kind,sliding,enforcement,discretization,law_kind",
    [
        ("finite_dual", "FINITE", "DUAL_MORTAR", "SURFACE_TO_SURFACE", "linear"),
        ("finite_dual", "FINITE", "DUAL_MORTAR", "SURFACE_TO_SURFACE", "hard"),
        ("small_dual", "SMALL", "DUAL_MORTAR", "NODE_TO_SURFACE", "linear"),
        ("small_dual", "SMALL", "DUAL_MORTAR", "NODE_TO_SURFACE", "hard"),
        # Nitsche in ContactPair ignores SOFT_LINEAR linear_stiffness unless explicit penalty_stiffness is set
        ("small_nitsche", "SMALL", "NITSCHE", "NODE_TO_SURFACE", "hard"),
    ],
)
@pytest.mark.parametrize("thickness", [0.5, 1.0, 2.0])
def test_2d_mortar_force_scales_with_thickness_and_cpress_invariant(
    mortar_kind, sliding, enforcement, discretization, law_kind, thickness
):
    """2D mortar (FiniteSlidingMortar2D, DualMortarContactConstraint2D) scales total force by thickness; CPRESS invariant."""
    y_gap = 0.005 if sliding == "SMALL" else 0.0
    constraint, u, slave_indices, slave_y_dofs, ref_law, _, mesh2 = _build_2d_model_case(
        thickness,
        "deformable",
        law_kind,
        sliding=sliding,
        enforcement=enforcement,
        discretization=discretization,
        y_gap=y_gap,
    )
    p_expected, _ = ref_law.evaluate(DEPTH)
    f_total_expected = p_expected * L_TOTAL * thickness

    _, f_c, stats = _assemble(constraint, u)
    assert float(-f_c[slave_y_dofs].sum()) == pytest.approx(f_total_expected, rel=1e-9)
    assert float(stats["total_normal_force"]) == pytest.approx(f_total_expected, rel=1e-9)

    out = constraint.nodal_output(u)
    slave_mask = np.isin(out.node_ids, [1, 2, 3])
    np.testing.assert_allclose(out.pressure[slave_mask], p_expected, rtol=1e-9)

    np.testing.assert_allclose(_recover_cpress(constraint, mesh2, u), p_expected, rtol=1e-9)


@pytest.mark.parametrize(
    "path,sliding,enforcement,discretization,law_kind",
    [
        ("rigid_line", "FINITE", "PENALTY", "NODE_TO_SURFACE", "linear"),
        ("deformable_nts", "FINITE", "PENALTY", "NODE_TO_SURFACE", "linear"),
        ("finite_dual", "FINITE", "DUAL_MORTAR", "SURFACE_TO_SURFACE", "linear"),
        ("small_dual", "SMALL", "DUAL_MORTAR", "NODE_TO_SURFACE", "linear"),
        ("small_nitsche", "SMALL", "NITSCHE", "NODE_TO_SURFACE", "hard"),
    ],
)
@pytest.mark.parametrize("thickness", [0.5, 1.0, 2.0])
def test_2d_thickness_fd_tangent(path, sliding, enforcement, discretization, law_kind, thickness):
    """Consistent tangent K_c matches central FD at all thicknesses (including FINITE area gradient)."""
    mkind = "rigid" if path == "rigid_line" else "deformable"
    y_gap = 0.005 if sliding == "SMALL" else 0.0
    constraint, u, slave_indices, _, _, _, _ = _build_2d_model_case(
        thickness,
        mkind,
        law_kind,
        sliding=sliding,
        enforcement=enforcement,
        discretization=discretization,
        y_gap=y_gap,
    )
    u_arr = u.reshape(-1, 2).copy()
    if sliding == "FINITE":
        # Non-uniform tangential stretch so A_i(u) and dA/du vary with u
        u_arr[slave_indices, 0] += [0.02, 0.07, 0.14]
    u_test = u_arr.ravel()

    K_c, _, _ = _assemble(constraint, u_test)
    eps = 1e-7
    K_fd = np.zeros((len(u_test), len(u_test)), dtype=np.float64)
    for j in range(len(u_test)):
        up, um = u_test.copy(), u_test.copy()
        up[j] += eps
        um[j] -= eps
        _, fp, _ = _assemble(constraint, up)
        _, fm, _ = _assemble(constraint, um)
        K_fd[:, j] = (fp - fm) / (2.0 * eps)

    if path == "deformable_nts":
        # 2D deformable NTS omits master-normal/xi derivatives on master rows by design; slave DOFs match FD
        s_dofs = [2 * idx + d for idx in slave_indices for d in range(2)]
        K_num = K_c.toarray()[np.ix_(s_dofs, s_dofs)]
        K_ref = K_fd[np.ix_(s_dofs, s_dofs)]
        rel_err = float(np.linalg.norm(K_num - K_ref) / max(np.linalg.norm(K_ref), 1e-30))
    else:
        rel_err = float(np.linalg.norm(K_c.toarray() - K_fd) / max(np.linalg.norm(K_fd), 1e-30))
    assert rel_err < 1e-6


@pytest.mark.parametrize("thickness", [0.5, 2.0])
def test_2d_inp_solid_section_thickness_flows_to_contact(tmp_path, thickness):
    """*SOLID SECTION data line thickness in a 2D .inp deck propagates to 2D contact via create_solver2d."""
    k_slope = 500.0
    lines = [
        "*HEADING",
        "2D thickness contact test",
        "*PART, NAME=BLK",
        "*NODE, NSET=ALL",
        "1, 0.0, 0.0",
        "2, 0.3, 0.0",
        "3, 1.0, 0.0",
        "4, 0.0, 1.0",
        "5, 0.3, 1.0",
        "6, 1.0, 1.0",
        "*ELEMENT, TYPE=CPE4, ELSET=E_BLK",
        "1, 1, 2, 5, 4",
        "2, 2, 3, 6, 5",
        "*SURFACE, NAME=S_BOT, TYPE=ELEMENT",
        "1, S1",
        "2, S1",
        "*SOLID SECTION, ELSET=E_BLK, MATERIAL=M",
        f"{thickness},",
        "*END PART",
        "*PART, NAME=MBLK",
        "*NODE, NSET=MALL",
        "1, -1.0, -1.0",
        "2, 2.0, -1.0",
        "3, 2.0, 0.0",
        "4, -1.0, 0.0",
        "*ELEMENT, TYPE=CPE4, ELSET=E_MBLK",
        "1, 1, 2, 3, 4",
        "*SURFACE, NAME=M_TOP, TYPE=ELEMENT",
        "1, S3",
        "*SOLID SECTION, ELSET=E_MBLK, MATERIAL=M",
        f"{thickness},",
        "*END PART",
        "*ASSEMBLY, NAME=A",
        "*INSTANCE, NAME=B1, PART=BLK",
        "*END INSTANCE",
        "*INSTANCE, NAME=M1, PART=MBLK",
        "*END INSTANCE",
        "*SURFACE, NAME=SEC_S, COMBINE=UNION",
        "B1.S_BOT",
        "*SURFACE, NAME=MAIN_M, COMBINE=UNION",
        "M1.M_TOP",
        "*END ASSEMBLY",
        "*MATERIAL, NAME=M",
        "*ELASTIC",
        "1000.0, 0.0",
        "*SURFACE INTERACTION, NAME=INT",
        "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR",
        f"{k_slope}, 0.0",
        "*CONTACT PAIR, INTERACTION=INT",
        "SEC_S, MAIN_M",
        "*STEP, NAME=S1, NLGEOM=YES",
        "*STATIC",
        "1.0, 1.0",
        "*BOUNDARY",
        "M1.MALL, 1, 2",
        "*END STEP",
    ]
    inp_path = tmp_path / "thick2d.inp"
    inp_path.write_text("\n".join(lines) + "\n")

    _, model = _parse_source(str(inp_path), dim=2, strict=True)
    solver, sys2 = model.create_solver2d(step_name="S1")
    assert len(solver.constraints) == 1
    constraint = solver.constraints[0]

    u = np.zeros(solver.num_dofs, dtype=np.float64)
    s_nids = [sys2.node_local_to_global[("B1", nid)] for nid in (1, 2, 3)]
    s_indices = [sys2.nid_to_idx[gid] for gid in s_nids]
    s_y_dofs = [2 * idx + 1 for idx in s_indices]
    u[s_y_dofs] = -DEPTH

    _, f_c, stats = _assemble(constraint, u)
    p_expected = k_slope * DEPTH
    f_expected = p_expected * L_TOTAL * thickness
    assert float(-f_c[s_y_dofs].sum()) == pytest.approx(f_expected, rel=1e-9)
    assert float(stats["total_normal_force"]) == pytest.approx(f_expected, rel=1e-9)

    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, p_expected, rtol=1e-9)


@pytest.mark.parametrize("path", ["rigid_line", "deformable_nts"])
@pytest.mark.parametrize("thickness", [0.5, 1.0, 2.0])
def test_2d_hard_penalty_nts_force_is_nodal_and_cpress_divides_by_area(path, thickness):
    """With explicit HardLaw(k_contact), nodal force = k*h (unit spring), CPRESS = f / (L_i * thickness)."""
    mkind = "rigid" if path == "rigid_line" else "deformable"
    constraint, u, slave_indices, slave_y_dofs, _, _, _ = _build_2d_model_case(thickness, mkind, "hard")
    _, f_c, stats = _assemble(constraint, u)
    nodal_fn = -f_c[slave_y_dofs]
    np.testing.assert_allclose(nodal_fn, 500.0 * DEPTH, rtol=1e-12)
    assert float(stats["total_normal_force"]) == pytest.approx(3 * 500.0 * DEPTH, rel=1e-12)

    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, (500.0 * DEPTH) / (EXPECTED_SEG_LENGTHS * thickness), rtol=1e-9)


def test_2d_thickness_1_0_unchanged_and_soft_friction_scales():
    """Thickness=1.0 is bit-identical to omitted thickness; soft-law Coulomb friction scales by thickness."""
    c_none, u, _, s_dofs, ref_law, _, _ = _build_2d_model_case(None, "deformable", "linear")
    c_one, _, _, _, _, _, _ = _build_2d_model_case(1.0, "deformable", "linear")
    K_none, f_none, st_none = _assemble(c_none, u)
    K_one, f_one, st_one = _assemble(c_one, u)
    np.testing.assert_array_equal(f_none, f_one)
    np.testing.assert_array_equal(K_none.toarray(), K_one.toarray())
    assert st_none == st_one

    # Soft-law + Coulomb friction on deformable NTS at thickness = 2.0
    mu = 0.3
    c_fric, u_f, s_idx, _, _, _, _ = _build_2d_model_case(2.0, "deformable", "linear", mu=mu)
    _assemble(c_fric, u_f)
    c_fric.commit_friction_state(u_f)
    u_slide = u_f.reshape(-1, 2).copy()
    u_slide[s_idx, 0] += 0.25
    _, f_slide, _ = _assemble(c_fric, u_slide.ravel())
    p_expected, _ = ref_law.evaluate(DEPTH)
    fn_expected = p_expected * L_TOTAL * 2.0
    ft_expected = mu * fn_expected
    assert float(-f_slide.reshape(-1, 2)[s_idx, 0].sum()) == pytest.approx(-ft_expected, rel=1e-7)
    out = c_fric.nodal_output(u_slide.ravel())
    np.testing.assert_allclose(out.pressure, p_expected, rtol=1e-9)
    np.testing.assert_allclose(np.abs(out.shear[:, 0]), mu * p_expected, rtol=1e-7)
