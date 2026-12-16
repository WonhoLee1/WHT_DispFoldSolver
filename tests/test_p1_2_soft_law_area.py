"""RED tests for PRD P1-2 sec 8 issue (1): nodal-force contact classes must
scale pressure-overclosure laws by tributary slave area (or 1.0 for TYPE=NODE).

Expected right now (before fixing issue 1):
- All 16 element-based surface tests FAIL because the 4 nodal-force classes
  (SurfaceContactConstraint2D, DeformableSurfaceContactConstraint2D,
  SurfaceContactConstraint3D, DeformableSurfaceContactConstraint3D) use
  `p(h)` directly as nodal force instead of `A_i * p(h)` and stiffness
  `dp/dh` instead of `A_i * dp/dh`.
- All 4 node-based surface (`TYPE=NODE`) control tests PASS because Abaqus
  defines unit area 1.0 when no tributary area is defined.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
from dispsolver.constraint.surface_contact2d_deformable import DeformableSurfaceContactConstraint2D
from dispsolver.constraint3d.pressure_overclosure import (
    ExponentialSoftLaw,
    LinearSoftLaw,
    TabularSoftLaw,
)
from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
from dispsolver.constraint3d.surface_contact3d_deformable import DeformableSurfaceContactConstraint3D
from dispsolver.contact.nodal_output import SlaveArea
from dispsolver.mesh.mesh import Mesh
from dispsolver.mesh3d.mesh3d import Mesh3D
from dispsolver.model.interaction import AnalyticalRigidSurface, ContactPair, ContactProperty
from dispsolver.model.model import Model
from dispsolver.model.part import Part
from dispsolver.model.set import Surface

# Explicit *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR parameters.
K_SLOPE = 100.0  # [MPa / mm]
PENETRATION = 0.05  # [mm] uniform over all slave nodes
A_TOTAL = 1.0  # [mm^2] (2D: length 1.0 * unit plane-strain thickness 1.0)

# Independent hand-calculated targets (Abaqus pressure-overclosure convention):
P_EXPECTED = K_SLOPE * PENETRATION  # 5.0 MPa
F_TOTAL_EXPECTED = P_EXPECTED * A_TOTAL  # 5.0 N (mesh-refinement invariant)
K_TOTAL_EXPECTED = K_SLOPE * A_TOTAL  # 100.0 N/mm (mesh-refinement invariant)


def _add_node(part: Part, mesh: Mesh | Mesh3D, nid: int, coords: tuple[float, ...]) -> None:
    part.add_node(nid, coords)
    if len(coords) == 2:
        mesh.add_node(nid, coords[0], coords[1])
    else:
        mesh.add_node(nid, coords[0], coords[1], coords[2])


def _add_elem(part: Part, mesh: Mesh | Mesh3D, eid: int, etype: str, conn: list[int]) -> None:
    part.add_element(eid, etype, conn)
    mesh.add_element(eid, conn, etype, pid=0)


def _soft_linear_property() -> ContactProperty:
    prop = ContactProperty(name="SOFT_LIN")
    prop.NormalBehavior(pressureOverclosure="LINEAR", contactStiffness=K_SLOPE)
    return prop


def _build_2d_case(master_kind: str, n_sub: int, slave_surface_type: str):
    model = Model(name="M2D", dim=2)
    part = Part("BODY", dim=2)
    model.parts["BODY"] = part
    mesh = Mesh()

    xs = [0.0, 1.0] if n_sub == 1 else [0.0, 0.3, 1.0]
    ys = [0.0, 1.0]

    grid = {}
    nid = 1
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            _add_node(part, mesh, nid, (x, y))
            grid[(i, j)] = nid
            nid += 1

    slave_eids = []
    for i in range(n_sub):
        eid = i + 1
        conn = [grid[(i, 0)], grid[(i + 1, 0)], grid[(i + 1, 1)], grid[(i, 1)]]
        _add_elem(part, mesh, eid, "CPE4", conn)
        slave_eids.append(eid)

    slave_nids = [grid[(i, 0)] for i in range(len(xs))]
    if n_sub == 1:
        expected_areas = np.array([0.5, 0.5], dtype=np.float64)
    else:
        expected_areas = np.array([0.15, 0.5, 0.35], dtype=np.float64)

    part.surfaces["SLAVE_ELEM"] = Surface(name="SLAVE_ELEM")
    for eid in slave_eids:
        # Local edge 0 = (0, 1) -> 1-based fid=1 (bottom edge on y=0).
        part.surfaces["SLAVE_ELEM"].add_face(eid, 1)
    part.surfaces["SLAVE_NODE"] = Surface(name="SLAVE_NODE", node_ids=set(slave_nids))

    if master_kind == "rigid":
        master = AnalyticalRigidSurface(name="RIGID_2D", point=(0.0, 0.0), normal=(0.0, 1.0))
    else:
        m_nids = []
        for x, y in ((-0.5, -1.0), (1.5, -1.0), (1.5, 0.0), (-0.5, 0.0)):
            _add_node(part, mesh, nid, (x, y))
            m_nids.append(nid)
            nid += 1
        _add_elem(part, mesh, 100, "CPE4", m_nids)
        part.surfaces["MASTER_ELEM"] = Surface(name="MASTER_ELEM")
        # Local edge 2 = (2, 3) -> 1-based fid=3 (top edge on y=0).
        part.surfaces["MASTER_ELEM"].add_face(100, 3)
        master = "MASTER_ELEM"

    slave_name = "SLAVE_ELEM" if slave_surface_type == "element" else "SLAVE_NODE"
    pair = ContactPair(
        name="P2D",
        master=master,
        slave=slave_name,
        interaction_property=_soft_linear_property(),
        sliding="FINITE",
        constraint_enforcement="PENALTY",
        adjust=False,
    )

    nid_to_idx = mesh.node_id_to_index()
    coords = mesh.nodes_array()
    constraint = pair.build_runtime_constraint(mesh, nid_to_idx, coords, model=model, nlgeom=True)

    u = np.zeros((len(coords), 2), dtype=np.float64)
    slave_indices = [nid_to_idx[n] for n in slave_nids]
    u[slave_indices, 1] = -PENETRATION
    slave_n_dofs = np.array([2 * idx + 1 for idx in slave_indices], dtype=np.int64)
    return constraint, u.ravel(), slave_indices, slave_n_dofs, expected_areas


def _build_3d_case(master_kind: str, n_sub: int, slave_surface_type: str, sliding: str = "SMALL"):
    model = Model(name="M3D", dim=3)
    part = Part("BODY", dim=3)
    model.parts["BODY"] = part
    mesh = Mesh3D()

    xs = [0.0, 1.0] if n_sub == 1 else [0.0, 0.4, 1.0]
    ys = [0.0, 1.0] if n_sub == 1 else [0.0, 0.3, 1.0]
    zs = [0.0, 1.0]

    grid = {}
    nid = 1
    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                _add_node(part, mesh, nid, (x, y, z))
                grid[(i, j, k)] = nid
                nid += 1

    slave_eids = []
    eid = 1
    for j in range(n_sub):
        for i in range(n_sub):
            conn = [
                grid[(i, j, 0)],
                grid[(i + 1, j, 0)],
                grid[(i + 1, j + 1, 0)],
                grid[(i, j + 1, 0)],
                grid[(i, j, 1)],
                grid[(i + 1, j, 1)],
                grid[(i + 1, j + 1, 1)],
                grid[(i, j + 1, 1)],
            ]
            _add_elem(part, mesh, eid, "C3D8", conn)
            slave_eids.append(eid)
            eid += 1

    slave_nids = [grid[(i, j, 0)] for j in range(len(ys)) for i in range(len(xs))]
    if n_sub == 1:
        expected_areas = np.full(4, 0.25, dtype=np.float64)
    else:
        wx = [0.2, 0.5, 0.3]
        wy = [0.15, 0.5, 0.35]
        expected_areas = np.outer(wy, wx).ravel()

    part.surfaces["SLAVE_ELEM"] = Surface(name="SLAVE_ELEM")
    for e in slave_eids:
        # Local face 0 = (0, 3, 2, 1) -> 1-based fid=1 (bottom face on z=0).
        part.surfaces["SLAVE_ELEM"].add_face(e, 1)
    part.surfaces["SLAVE_NODE"] = Surface(name="SLAVE_NODE", node_ids=set(slave_nids))

    if master_kind == "rigid":
        master = AnalyticalRigidSurface(name="RIGID_3D", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    else:
        m_pts = [
            (-0.5, -0.5, -1.0),
            (1.5, -0.5, -1.0),
            (1.5, 1.5, -1.0),
            (-0.5, 1.5, -1.0),
            (-0.5, -0.5, 0.0),
            (1.5, -0.5, 0.0),
            (1.5, 1.5, 0.0),
            (-0.5, 1.5, 0.0),
        ]
        m_nids = []
        for pt in m_pts:
            _add_node(part, mesh, nid, pt)
            m_nids.append(nid)
            nid += 1
        _add_elem(part, mesh, 100, "C3D8", m_nids)
        part.surfaces["MASTER_ELEM"] = Surface(name="MASTER_ELEM")
        # Local face 1 = (4, 5, 6, 7) -> 1-based fid=2 (top face on z=0).
        part.surfaces["MASTER_ELEM"].add_face(100, 2)
        master = "MASTER_ELEM"

    slave_name = "SLAVE_ELEM" if slave_surface_type == "element" else "SLAVE_NODE"
    pair = ContactPair(
        name="P3D",
        master=master,
        slave=slave_name,
        interaction_property=_soft_linear_property(),
        sliding=sliding,
        constraint_enforcement="PENALTY",
        adjust=False,
    )

    nid_to_idx = mesh.node_id_to_index()
    coords = mesh.nodes_array()
    constraint = pair.build_runtime_constraint(mesh, nid_to_idx, coords, model=model, nlgeom=True)

    u = np.zeros((len(coords), 3), dtype=np.float64)
    slave_indices = [nid_to_idx[n] for n in slave_nids]
    u[slave_indices, 2] = -PENETRATION
    slave_n_dofs = np.array([3 * idx + 2 for idx in slave_indices], dtype=np.int64)
    return constraint, u.ravel(), slave_indices, slave_n_dofs, expected_areas


def _build_case(case: str, n_sub: int, slave_surface_type: str):
    if case == "2d_rigid":
        return _build_2d_case("rigid", n_sub, slave_surface_type), SurfaceContactConstraint2D
    if case == "2d_deformable":
        return _build_2d_case("deformable", n_sub, slave_surface_type), DeformableSurfaceContactConstraint2D
    if case == "3d_rigid":
        return _build_3d_case("rigid", n_sub, slave_surface_type), SurfaceContactConstraint3D
    if case == "3d_deformable":
        return _build_3d_case("deformable", n_sub, slave_surface_type), DeformableSurfaceContactConstraint3D
    raise ValueError(case)


def _assemble_kf(constraint, u: np.ndarray):
    res = constraint.assemble(u)
    if isinstance(constraint, DeformableSurfaceContactConstraint2D):
        K_c, f_c, stats = res
        return K_c.tocsr(), f_c, stats
    f_c, (rows, cols, data), stats = res
    K_c = csr_matrix((data, (rows, cols)), shape=(len(u), len(u)))
    return K_c, f_c, stats


CASES = ["2d_rigid", "2d_deformable", "3d_rigid", "3d_deformable"]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("n_sub", [1, 2])
def test_element_surface_soft_linear_force_and_cpress(case, n_sub):
    """Element-based surface with LINEAR p(h) = k*h: total normal force = p(h)*A_total and CPRESS = p(h)."""
    (constraint, u, slave_indices, slave_n_dofs, expected_areas), expected_cls = _build_case(
        case, n_sub, "element"
    )
    assert type(constraint) is expected_cls
    assert constraint.slave_area is not None
    np.testing.assert_allclose(constraint.slave_area(u)[slave_indices], expected_areas, rtol=1e-12)

    _, f_c, _ = _assemble_kf(constraint, u)
    # f_int uses sign convention f_int = -F_phys, so physical push along +n is -f_c[slave_n_dofs].
    total_fn = float(-f_c[slave_n_dofs].sum())
    assert total_fn == pytest.approx(F_TOTAL_EXPECTED, rel=1e-9)

    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, P_EXPECTED, rtol=1e-9)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("n_sub", [1, 2])
def test_element_surface_soft_linear_stiffness_matches_force_derivative(case, n_sub):
    """Normal tangent stiffness must match dF_node/dh = A_i * dp/dh and sum to K_SLOPE * A_total."""
    (constraint, u, slave_indices, slave_n_dofs, expected_areas), expected_cls = _build_case(
        case, n_sub, "element"
    )
    assert type(constraint) is expected_cls
    np.testing.assert_allclose(constraint.slave_area(u)[slave_indices], expected_areas, rtol=1e-12)

    K_c, _, _ = _assemble_kf(constraint, u)
    # Moving slave nodes by +eps along -n increases penetration by +eps.
    e_pen = np.zeros_like(u)
    e_pen[slave_n_dofs] = -1.0
    # Because f_int = -F_phys and increasing penetration along -n corresponds to du = -eps on normal DOF:
    # -df_c/d(-u_n) = K_c @ (-e_pen) = dF_phys/dh along +n, i.e. (K_c @ (+1 on normal DOFs))[slave_n_dofs].
    eps = 1e-6
    _, f_plus, _ = _assemble_kf(constraint, u + eps * e_pen)
    _, f_minus, _ = _assemble_kf(constraint, u - eps * e_pen)
    dFphys_dh_fd = (-(f_plus[slave_n_dofs] - f_minus[slave_n_dofs])) / (2.0 * eps)

    dFphys_dh_tan = (-K_c @ e_pen)[slave_n_dofs]
    np.testing.assert_allclose(dFphys_dh_tan, dFphys_dh_fd, rtol=1e-6)
    assert float(dFphys_dh_tan.sum()) == pytest.approx(K_TOTAL_EXPECTED, rel=1e-9)
    np.testing.assert_allclose(dFphys_dh_tan, expected_areas * K_SLOPE, rtol=1e-9)


@pytest.mark.parametrize("case", CASES)
def test_node_based_surface_soft_linear_uses_unit_area(case):
    """Control (TYPE=NODE): Abaqus assigns unit area 1.0 per node, so force == p(h) and stiffness == dp/dh."""
    (constraint, u, _slave_indices, slave_n_dofs, _expected_areas), expected_cls = _build_case(
        case, 2, "node"
    )
    assert type(constraint) is expected_cls
    assert getattr(constraint, "slave_area", None) is None

    K_c, f_c, _ = _assemble_kf(constraint, u)
    nodal_fn = -f_c[slave_n_dofs]
    np.testing.assert_allclose(nodal_fn, P_EXPECTED, rtol=1e-9)
    assert float(nodal_fn.sum()) == pytest.approx(len(slave_n_dofs) * P_EXPECTED, rel=1e-9)

    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, P_EXPECTED, rtol=1e-9)

    e_pen = np.zeros_like(u)
    e_pen[slave_n_dofs] = -1.0
    eps = 1e-6
    _, f_plus, _ = _assemble_kf(constraint, u + eps * e_pen)
    _, f_minus, _ = _assemble_kf(constraint, u - eps * e_pen)
    dFphys_dh_fd = (-(f_plus[slave_n_dofs] - f_minus[slave_n_dofs])) / (2.0 * eps)
    dFphys_dh_tan = (-K_c @ e_pen)[slave_n_dofs]
    np.testing.assert_allclose(dFphys_dh_tan, dFphys_dh_fd, rtol=1e-6)
    np.testing.assert_allclose(dFphys_dh_tan, K_SLOPE, rtol=1e-9)


def _soft_property(law_kind: str) -> tuple[ContactProperty, object]:
    prop = ContactProperty(name=f"SOFT_{law_kind.upper()}")
    if law_kind == "exponential":
        prop.NormalBehavior(pressureOverclosure="EXPONENTIAL", table=((0.02, 3.0),))
        return prop, ExponentialSoftLaw(c0=0.02, p0=3.0)
    if law_kind == "tabular":
        pts = ((0.0, -0.02), (1.0, 0.0), (6.0, 0.05), (21.0, 0.2))
        prop.NormalBehavior(pressureOverclosure="TABULAR", table=pts)
        return prop, TabularSoftLaw(h_pts=[-0.02, 0.0, 0.05, 0.2], p_pts=[0.0, 1.0, 6.0, 21.0])
    raise ValueError(law_kind)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("n_sub", [1, 2])
@pytest.mark.parametrize("law_kind", ["exponential", "tabular"])
def test_element_surface_exponential_and_tabular_soft_laws_force_and_cpress(case, n_sub, law_kind):
    """ExponentialSoftLaw & TabularSoftLaw scale by tributary area for total force & CPRESS == p(h)."""
    (constraint, u, slave_indices, slave_n_dofs, expected_areas), expected_cls = _build_case(
        case, n_sub, "element"
    )
    prop, ref_law = _soft_property(law_kind)
    constraint.law = ref_law
    p_exp, dp_exp = ref_law.evaluate(PENETRATION)

    K_c, f_c, _ = _assemble_kf(constraint, u)
    assert float(-f_c[slave_n_dofs].sum()) == pytest.approx(p_exp * A_TOTAL, rel=1e-9)
    out = constraint.nodal_output(u)
    np.testing.assert_allclose(out.pressure, p_exp, rtol=1e-9)

    e_pen = np.zeros_like(u)
    e_pen[slave_n_dofs] = -1.0
    eps = 1e-6
    _, f_plus, _ = _assemble_kf(constraint, u + eps * e_pen)
    _, f_minus, _ = _assemble_kf(constraint, u - eps * e_pen)
    dFphys_dh_fd = (-(f_plus[slave_n_dofs] - f_minus[slave_n_dofs])) / (2.0 * eps)
    dFphys_dh_tan = (-K_c @ e_pen)[slave_n_dofs]
    np.testing.assert_allclose(dFphys_dh_tan, dFphys_dh_fd, rtol=1e-6)
    np.testing.assert_allclose(dFphys_dh_tan, expected_areas * dp_exp, rtol=1e-9)


def test_auto_derived_soft_stiffness_unit_consistency():
    """Auto-derived SOFT_LINEAR divides k_default_hard by mean tributary area on element surfaces, not TYPE=NODE."""
    model = Model(name="AutoSoft3D", dim=3)
    part = Part("BODY", dim=3)
    model.parts["BODY"] = part
    mesh = Mesh3D()
    nid = 1
    grid = {}
    for k, z in enumerate((0.0, 1.0)):
        for j, y in enumerate((0.0, 1.0)):
            for i, x in enumerate((0.0, 1.0)):
                _add_node(part, mesh, nid, (x, y, z))
                grid[(i, j, k)] = nid
                nid += 1
    conn = [
        grid[(0, 0, 0)], grid[(1, 0, 0)], grid[(1, 1, 0)], grid[(0, 1, 0)],
        grid[(0, 0, 1)], grid[(1, 0, 1)], grid[(1, 1, 1)], grid[(0, 1, 1)],
    ]
    _add_elem(part, mesh, 1, "C3D8", conn)
    part.surfaces["S_ELEM"] = Surface(name="S_ELEM")
    part.surfaces["S_ELEM"].add_face(1, 1)
    slave_nids = [grid[(i, j, 0)] for j in range(2) for i in range(2)]
    part.surfaces["S_NODE"] = Surface(name="S_NODE", node_ids=set(slave_nids))

    prop_auto = ContactProperty(name="AUTO_LIN")
    prop_auto.NormalBehavior(pressureOverclosure="LINEAR")
    master = AnalyticalRigidSurface(name="FLOOR", point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))

    nid_to_idx = mesh.node_id_to_index()
    coords = mesh.nodes_array()
    mats = {0: {"E": 1000.0, "nu": 0.0}}

    c_elem = ContactPair(name="PE", master=master, slave="S_ELEM", interaction_property=prop_auto).build_runtime_constraint(
        mesh, nid_to_idx, coords, model=model, materials=mats
    )
    c_node = ContactPair(name="PN", master=master, slave="S_NODE", interaction_property=prop_auto).build_runtime_constraint(
        mesh, nid_to_idx, coords, model=model, materials=mats
    )
    assert isinstance(c_elem.law, LinearSoftLaw)
    assert isinstance(c_node.law, LinearSoftLaw)
    # 1x1x1 cube has mean nodal tributary area 0.25 -> element pressure slope is 4x nodal stiffness.
    assert c_elem.law.k == pytest.approx(4.0 * c_node.law.k, rel=1e-12)
    u = np.zeros((len(coords), 3), dtype=np.float64)
    u[[nid_to_idx[n] for n in slave_nids], 2] = -PENETRATION
    _, f_elem, _ = _assemble_kf(c_elem, u.ravel())
    _, f_node, _ = _assemble_kf(c_node, u.ravel())
    assert -f_elem.reshape(-1, 3)[[nid_to_idx[n] for n in slave_nids], 2].sum() == pytest.approx(
        -f_node.reshape(-1, 3)[[nid_to_idx[n] for n in slave_nids], 2].sum(), rel=1e-12
    )


@pytest.mark.parametrize("shape", ["seg2", "tri3", "quad4"])
def test_slave_area_gradients_match_central_fd(shape):
    """SlaveArea.area_gradients(u) matches central finite differences for 2D segments, 3D triangles, and 3D quads."""
    rng = np.random.default_rng(11)
    if shape == "seg2":
        coords = np.array([[0.0, 0.0], [0.4, 0.05], [1.0, 0.0]], dtype=np.float64)
        faces = [(1, 2), (2, 3)]
        u = 0.08 * rng.standard_normal(coords.shape)
    elif shape == "tri3":
        coords = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [1.0, 0.8, 0.05], [0.2, 0.9, -0.02]], dtype=np.float64)
        faces = [(1, 2, 3), (1, 3, 4)]
        u = 0.07 * rng.standard_normal(coords.shape)
    else:
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.02],
                [1.0, 0.0, 0.0],
                [0.0, 0.8, 0.0],
                [0.55, 0.85, -0.03],
                [1.1, 0.9, 0.02],
            ],
            dtype=np.float64,
        )
        faces = [(1, 2, 5, 4), (2, 3, 6, 5)]
        u = 0.06 * rng.standard_normal(coords.shape)

    nid_to_idx = {i + 1: i for i in range(len(coords))}
    sa = SlaveArea(faces, nid_to_idx, coords, current=True)
    u_flat = u.ravel()
    grads = sa.area_gradients(u_flat)
    dim = coords.shape[1]
    eps = 1e-7
    for dof in range(u_flat.size):
        up, um = u_flat.copy(), u_flat.copy()
        up[dof] += eps
        um[dof] -= eps
        dA = (sa(up) - sa(um)) / (2.0 * eps)
        v_idx, comp = divmod(dof, dim)
        for s_idx in range(len(coords)):
            g_ana = grads.get(s_idx, {}).get(v_idx)
            ana_val = float(g_ana[comp]) if g_ana is not None else 0.0
            np.testing.assert_allclose(ana_val, dA[s_idx], rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize(
    "case,mu,consistent_fric",
    [
        ("2d_rigid", 0.0, False),
        ("2d_deformable", 0.0, False),
        ("3d_rigid", 0.0, False),
        ("3d_deformable", 0.0, False),
        ("3d_deformable", 0.3, True),
    ],
)
def test_finite_sliding_stretched_slave_jacobian_matches_fd(case, mu, consistent_fric):
    """FINITE sliding with stretched slave surface includes dA/du in tangent: full K_c matches central FD."""
    n_sub = 2
    if case.startswith("2d"):
        constraint, u, slave_indices, _, _ = _build_2d_case(case.split("_")[1], n_sub, "element")
        dim = 2
    else:
        constraint, u, slave_indices, _, _ = _build_3d_case(
            case.split("_")[1], n_sub, "element", sliding="FINITE"
        )
        dim = 3

    # Force current-area mode & non-uniform tangential stretch on slave surface so A_i(u) varies strongly with u.
    constraint.slave_area._current = True
    u_arr = u.reshape(-1, dim).copy()
    for k_i, idx in enumerate(slave_indices):
        u_arr[idx, 0] += 0.15 * (k_i + 1) / max(len(slave_indices), 1)
    if dim == 3:
        for k_i, idx in enumerate(slave_indices):
            u_arr[idx, 1] += 0.08 * ((k_i % 3) - 1)
    if mu > 0.0:
        constraint.mu = mu
        constraint.k_t = 100.0
        constraint.consistent_friction_tangent = consistent_fric
        # Commit once at penetration before stretching so anchors exist in slip branch with consistent tangent.
        u_pre = u.reshape(-1, dim).copy()
        constraint.commit_friction_state(u_pre.ravel())
        if hasattr(constraint, "reproject_deformed"):
            constraint.reproject_deformed(u_arr.ravel())
    u_test = u_arr.ravel()

    K_c, _, _ = _assemble_kf(constraint, u_test)
    eps = 1e-7
    K_fd = np.zeros((len(u_test), len(u_test)), dtype=np.float64)
    for j in range(len(u_test)):
        up, um = u_test.copy(), u_test.copy()
        up[j] += eps
        um[j] -= eps
        _, fp, _ = _assemble_kf(constraint, up)
        _, fm, _ = _assemble_kf(constraint, um)
        K_fd[:, j] = (fp - fm) / (2.0 * eps)

    if case == "2d_deformable":
        # 2D deformable omits master-normal/xi derivatives on master rows by design;
        # on slave DOFs (where dA/du acts directly), the tangent matches FD to machine precision.
        s_dofs = [2 * idx + d for idx in slave_indices for d in range(2)]
        K_num = K_c.toarray()[np.ix_(s_dofs, s_dofs)]
        K_ref = K_fd[np.ix_(s_dofs, s_dofs)]
        rel_err = float(np.linalg.norm(K_num - K_ref) / max(np.linalg.norm(K_ref), 1e-30))
    else:
        rel_err = float(np.linalg.norm(K_c.toarray() - K_fd) / max(np.linalg.norm(K_fd), 1e-30))
    assert rel_err < 1e-6


@pytest.mark.parametrize("case", ["2d_deformable", "3d_rigid", "3d_deformable"])
@pytest.mark.parametrize("n_sub", [1, 2])
def test_soft_law_coulomb_friction_uses_area_scaled_normal_force(case, n_sub):
    """With pressure soft law + Coulomb friction, slip limit is mu * p(h) * A_total and CSHEAR == mu * CPRESS."""
    (constraint, u, slave_indices, _, _), _ = _build_case(case, n_sub, "element")
    dim = 2 if case.startswith("2d") else 3
    mu = 0.3
    constraint.mu = mu
    constraint.k_t = 100.0
    expected_ft = mu * F_TOTAL_EXPECTED
    if dim == 2:
        # Step 1: commit initial indentation with zero tangential motion.
        _assemble_kf(constraint, u)
        constraint.commit_friction_state(u)
        u_slid = u.reshape(-1, 2).copy()
        u_slid[slave_indices, 0] += 0.25
        u_test = u_slid.ravel()
        _, f_c, _ = _assemble_kf(constraint, u_test)
        # Physical tangential force -f_c opposes +x sliding -> equals -mu * Fn.
        assert float(-f_c.reshape(-1, 2)[slave_indices, 0].sum()) == pytest.approx(-expected_ft, rel=1e-7)
    else:
        constraint.commit_friction_state(u)
        u_slid = u.reshape(-1, 3).copy()
        u_slid[slave_indices, 0] += 0.25
        u_test = u_slid.ravel()
        _, f_c, _ = _assemble_kf(constraint, u_test)
        if case == "3d_rigid":
            # Rigid plane uses tie-like +f_t_3d in f_contact (see surface_contact3d.py L585).
            ft_total = float(abs(f_c.reshape(-1, 3)[slave_indices, 0].sum()))
        else:
            ft_total = float(abs(-f_c.reshape(-1, 3)[slave_indices, 0].sum()))
        assert ft_total == pytest.approx(expected_ft, rel=1e-7)
    out = constraint.nodal_output(u_test)
    np.testing.assert_allclose(out.pressure, P_EXPECTED, rtol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(out.shear, axis=1), mu * P_EXPECTED, rtol=1e-7)
    assert out.sliding.all()


@pytest.mark.parametrize("case", CASES)
def test_dynamic_slave_area_attachment_and_removal(case):
    """Attaching SlaveArea dynamically after construction switches between unit-area (TYPE=NODE) and tributary area."""
    (constraint, u, slave_indices, slave_n_dofs, expected_areas), _ = _build_case(case, 2, "element")
    sa = constraint.slave_area
    assert sa is not None

    _, f_elem, _ = _assemble_kf(constraint, u)
    assert float(-f_elem[slave_n_dofs].sum()) == pytest.approx(F_TOTAL_EXPECTED, rel=1e-9)

    constraint.slave_area = None
    _, f_unit, _ = _assemble_kf(constraint, u)
    assert float(-f_unit[slave_n_dofs].sum()) == pytest.approx(len(slave_indices) * P_EXPECTED, rel=1e-9)

    constraint.slave_area = sa
    _, f_reattached, _ = _assemble_kf(constraint, u)
    assert float(-f_reattached[slave_n_dofs].sum()) == pytest.approx(F_TOTAL_EXPECTED, rel=1e-9)


@pytest.mark.parametrize("sliding", ["SMALL", "FINITE"])
@pytest.mark.parametrize("master_kind", ["rigid", "deformable"])
def test_areas_are_computed_once_per_call_not_once_per_node(master_kind, sliding, monkeypatch):
    """The cost of one call grows with the surface, not with its square; SMALL keeps its constant areas."""
    import dispsolver.contact.nodal_output as nodal_output

    constraint, u, slave_indices, _, _ = _build_3d_case(master_kind, 2, "element", sliding=sliding)
    assert len(slave_indices) == 9
    constraint.mu, constraint.k_t = 0.3, 100.0
    evaluate, calls = nodal_output.facet_node_areas, []
    monkeypatch.setattr(nodal_output, "facet_node_areas", lambda *args: calls.append(1) or evaluate(*args))
    for method, most in ((constraint.commit_friction_state, 1), (constraint.get_friction_state, 1),
                         (constraint.nodal_output, 2)):
        calls.clear()
        method(u)
        assert len(calls) <= most, method.__name__
    if sliding == "SMALL":
        assert not calls  # the reference areas are kept
        with pytest.raises(ValueError):
            constraint.slave_area(u)[0] = 0.0  # and nobody can change them
