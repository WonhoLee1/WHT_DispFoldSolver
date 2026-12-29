"""P5-1a T3 (seams S2, S5, S7): thermal strain on the other 3D and 2D linear elastic elements.

Deck-driven like tests/test_p5_1a_thermal_strain_c3d8.py.  Unit cube / unit square,
E = 200000, nu = 0.3, alpha = 1.5e-5, initial 20, step to 120 (dT = 100,
eps_th = alpha dT = 1.5e-3, E alpha dT = 300).
Closed-form expected values (Materials Guide, Thermal Expansion; plane strain):
  * 3D free: all S = 0; NLGEOM=NO also u = eps_th X;
  * 3D x held at both faces, y and z free: S11 = -300, others 0;
  * 2D plane strain free: S11 = S22 = S12 = 0, S33 = -E eps_th = -300;
  * 2D plane strain x held, y free: S11 = S33 = -E eps_th/(1-nu), S22 = S12 = 0;
  * CAX free: all S = 0, u_r = eps_th r (NLGEOM=NO);
  * first-order element uses the element-average nodal temperature.
"""
import numpy as np
import pytest

from dispsolver.io.abaqus_reader import execute_inp
from dispsolver.output.recovery2d import recover_2d_fields
from dispsolver.output.recovery3d import recover_3d_fields

E, NU, ALPHA, DT = 200000.0, 0.3, 1.5e-5, 100.0
ETH = ALPHA * DT
TOL = 1e-8 * E * ETH

_CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_WEDGE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]


def _mid(a, b):
    return tuple((np.array(a) + np.array(b)) / 2.0)


_TET10 = _TET + [_mid(_TET[a], _TET[b]) for a, b in
                 [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]]
_HEX20 = _CUBE + [_mid(_CUBE[a], _CUBE[b]) for a, b in
                  [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                   (0, 4), (1, 5), (2, 6), (3, 7)]]

_QUAD = [(0, 0), (1, 0), (1, 1), (0, 1)]
_TRI = [(0, 0), (1, 0), (0, 1)]
_QUAD8 = _QUAD + [_mid(_QUAD[a], _QUAD[b]) for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]]
_TRI6 = _TRI + [_mid(_TRI[a], _TRI[b]) for a, b in [(0, 1), (1, 2), (2, 0)]]

SHAPES_3D = {
    "C3D8R": _CUBE, "C3D8H": _CUBE, "C3D8I": _CUBE, "C3D8IH": _CUBE,
    "C3D8_FBAR": _CUBE, "C3D4": _TET, "C3D6": _WEDGE,
    "C3D10": _TET10, "C3D10M": _TET10, "C3D20": _HEX20, "C3D20R": _HEX20,
}
SHAPES_2D = {
    "CPE3": _TRI, "CPE4": _QUAD, "CPE4R": _QUAD, "CPE4H": _QUAD,
    "CPE4I": _QUAD, "CPE4IH": _QUAD, "CPE6": _TRI6, "CPE6M": _TRI6,
    "CPE8": _QUAD8, "CPE8R": _QUAD8,
}
SHAPES_CAX = {"CAX4": _QUAD, "CAX8": _QUAD8, "CAX8R": _QUAD8}


def _hex20_block_2x2x2():
    """Smallest full-rank C3D20R mesh on the unit cube: single C3D20R elements have 6 hourglass modes."""
    pts = {}
    for gz in range(5):
        for gy in range(5):
            for gx in range(5):
                if (gx % 2) + (gy % 2) + (gz % 2) > 1:
                    continue
                pts[(gx, gy, gz)] = np.array([gx / 4.0, gy / 4.0, gz / 4.0])
    order = [k for k in sorted(pts, key=lambda t: (t[2], t[1], t[0]))]
    nid_of = {k: i for i, k in enumerate(order, 1)}
    nodes = [tuple(pts[k]) for k in order]
    offsets = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0),
               (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2),
               (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0),
               (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
               (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)]
    elements = []
    for iz in range(2):
        for iy in range(2):
            for ix in range(2):
                elements.append([nid_of[(2 * ix + ox, 2 * iy + oy, 2 * iz + oz)]
                                 for ox, oy, oz in offsets])
    return nodes, elements


def _mesh_3d(elem_type):
    if elem_type == "C3D20R":
        return _hex20_block_2x2x2()
    return SHAPES_3D[elem_type], None

# Kernels that cannot satisfy the closed form through the initial-stress channel stay refused.
_REFUSED = {
    ("C3D8_FBAR", False): "kernel 3",
    ("C3D8_FBAR", True): "kernel 3",
    ("CPE4R", True): "kernel 13",
    # NLGEOM=YES on the generic co-rotational wrapper (cr_generic_3d) is refused 2026-12-28:
    # its Kabsch frame is not the polar rotation of the mean deformation gradient for these shapes.
    ("C3D4", True): r"C3D4.*NLGEOM=YES.*cr_generic_3d\.py",
    ("C3D6", True): r"C3D6.*NLGEOM=YES.*cr_generic_3d\.py",
    ("C3D10", True): r"C3D10.*NLGEOM=YES.*cr_generic_3d\.py",
    ("C3D10M", True): r"C3D10M.*NLGEOM=YES.*cr_generic_3d\.py",
}


def _nid(nodes, x, y, z=None, tol=1e-12):
    for i, p in enumerate(nodes, 1):
        if z is None:
            if abs(p[0] - x) < tol and abs(p[1] - y) < tol:
                return i
        elif abs(p[0] - x) < tol and abs(p[1] - y) < tol and abs(p[2] - z) < tol:
            return i
    raise AssertionError((x, y, z))


def _bc_free_3d(nodes):
    return [f"{_nid(nodes, 0, 0, 0)},1,3",
            f"{_nid(nodes, 1, 0, 0)},2,3",
            f"{_nid(nodes, 0, 1, 0)},3,3"]


def _bc_xheld_3d(nodes):
    # single-element x-held state: all nodes held in x (uniform uniaxial mechanical strain)
    out = [f"{i},1,1" for i in range(1, len(nodes) + 1)]
    out += [f"{_nid(nodes, 0, 0, 0)},2,3", f"{_nid(nodes, 0, 1, 0)},3,3"]
    return out


def _bc_free_2d(nodes):
    return [f"{_nid(nodes, 0, 0)},1,2", f"{_nid(nodes, 1, 0)},2,2"]


def _bc_xheld_2d(nodes):
    out = [f"{i},1,1" for i in range(1, len(nodes) + 1)]
    out.append(f"{_nid(nodes, 0, 0)},2,2")
    return out


def _bc_cax_free(nodes):
    out = [f"{i},1,1" for i, p in enumerate(nodes, 1) if abs(p[0]) < 1e-12]
    out.append(f"{_nid(nodes, 0, 0)},2,2")
    return out


def _deck(nodes, elem_type, bcs, nlgeom, dim=3, temp_lines=None, init_lines=None, elements=None):
    n = len(nodes)
    if dim == 3:
        node_lines = "".join(
            f"{i}, {float(p[0])!r}, {float(p[1])!r}, {float(p[2])!r}\n"
            for i, p in enumerate(nodes, 1))
    else:
        node_lines = "".join(
            f"{i}, {float(p[0])!r}, {float(p[1])!r}\n"
            for i, p in enumerate(nodes, 1))
    if temp_lines is None:
        temp_lines = [f"ALLN, {20.0 + DT}"]
    if init_lines is None:
        init_lines = [f"ALLN, 20."]
    if elements is None:
        elements = [list(range(1, n + 1))]
    elem_block = f"*ELEMENT, TYPE={elem_type}, ELSET=E\n" + "".join(
        f"{eid},{', '.join(str(v) for v in conn)}\n" for eid, conn in enumerate(elements, 1))
    return (f"*HEADING\nt\n*NODE\n{node_lines}"
            + elem_block +
            f"*NSET, NSET=ALLN, GENERATE\n1,{n},1\n"
            "*SOLID SECTION, ELSET=E, MATERIAL=M\n1.,\n"
            f"*MATERIAL, NAME=M\n*ELASTIC\n{E}, {NU}\n*EXPANSION\n{ALPHA}\n"
            "*INITIAL CONDITIONS, TYPE=TEMPERATURE\n" + "\n".join(init_lines) + "\n"
            "*BOUNDARY\n" + "\n".join(bcs) + "\n"
            f"*STEP, NAME=S1, NLGEOM={'YES' if nlgeom else 'NO'}\n*STATIC\n0.5, 1.0\n"
            "*TEMPERATURE\n" + "\n".join(temp_lines) + "\n*END STEP\n")


def _solve(tmp_path, nodes, elem_type, bcs, nlgeom, dim=3, temp_lines=None, init_lines=None, elements=None):
    path = tmp_path / "d.inp"
    path.write_text(_deck(nodes, elem_type, bcs, nlgeom, dim, temp_lines, init_lines, elements))
    out = execute_inp(str(path), verbose=False)
    assert out["converged"]
    solver = out["solver"]
    if dim == 3:
        S = np.asarray(recover_3d_fields(solver, ["S"])["S"].data)
    else:
        S = np.asarray(recover_2d_fields(solver, ["S"])["S"].data)
    return solver, S


def _u_nodes(solver, dim=3):
    row = solver.mesh.node_id_to_index()
    return solver.dof_map.gather_translational(solver.u).reshape(-1, dim), row


@pytest.mark.parametrize("nlgeom", [False, True], ids=["nlgeom_off", "nlgeom_on"])
@pytest.mark.parametrize("elem_type", list(SHAPES_3D))
def test_3d_free_expansion(tmp_path, elem_type, nlgeom):
    if (elem_type, nlgeom) in _REFUSED:
        nodes, elements = _mesh_3d(elem_type)
        with pytest.raises(NotImplementedError, match=_REFUSED[(elem_type, nlgeom)]):
            _solve(tmp_path, nodes, elem_type, _bc_free_3d(nodes), nlgeom, 3, elements=elements)
        return
    nodes, elements = _mesh_3d(elem_type)
    solver, S = _solve(tmp_path, nodes, elem_type, _bc_free_3d(nodes), nlgeom, 3, elements=elements)
    np.testing.assert_allclose(S, 0.0, atol=TOL)
    if not nlgeom:
        U, row = _u_nodes(solver, 3)
        for i, p in enumerate(nodes, 1):
            np.testing.assert_allclose(U[row[i]], ETH * np.array(p, float), rtol=0, atol=1e-10)


@pytest.mark.parametrize("nlgeom", [False, True], ids=["nlgeom_off", "nlgeom_on"])
@pytest.mark.parametrize("elem_type", list(SHAPES_3D))
def test_3d_x_held(tmp_path, elem_type, nlgeom):
    if (elem_type, nlgeom) in _REFUSED:
        nodes, elements = _mesh_3d(elem_type)
        with pytest.raises(NotImplementedError, match=_REFUSED[(elem_type, nlgeom)]):
            _solve(tmp_path, nodes, elem_type, _bc_xheld_3d(nodes), nlgeom, 3, elements=elements)
        return
    nodes, elements = _mesh_3d(elem_type)
    _, S = _solve(tmp_path, nodes, elem_type, _bc_xheld_3d(nodes), nlgeom, 3, elements=elements)
    np.testing.assert_allclose(S[:, 0], -E * ETH, rtol=0, atol=TOL)
    np.testing.assert_allclose(S[:, 1:], 0.0, atol=TOL)


@pytest.mark.parametrize("nlgeom", [False, True], ids=["nlgeom_off", "nlgeom_on"])
@pytest.mark.parametrize("elem_type", list(SHAPES_2D))
def test_2d_plane_strain_free(tmp_path, elem_type, nlgeom):
    if (elem_type, nlgeom) in _REFUSED:
        with pytest.raises(NotImplementedError, match=_REFUSED[(elem_type, nlgeom)]):
            _solve(tmp_path, SHAPES_2D[elem_type], elem_type,
                   _bc_free_2d(SHAPES_2D[elem_type]), nlgeom, 2)
        return
    nodes = SHAPES_2D[elem_type]
    _, S = _solve(tmp_path, nodes, elem_type, _bc_free_2d(nodes), nlgeom, 2)
    np.testing.assert_allclose(S[:, [0, 1, 3]], 0.0, atol=TOL)
    np.testing.assert_allclose(S[:, 2], -E * ETH, rtol=0, atol=TOL)


@pytest.mark.parametrize("nlgeom", [False, True], ids=["nlgeom_off", "nlgeom_on"])
@pytest.mark.parametrize("elem_type", list(SHAPES_2D))
def test_2d_plane_strain_x_held(tmp_path, elem_type, nlgeom):
    if (elem_type, nlgeom) in _REFUSED:
        with pytest.raises(NotImplementedError, match=_REFUSED[(elem_type, nlgeom)]):
            _solve(tmp_path, SHAPES_2D[elem_type], elem_type,
                   _bc_xheld_2d(SHAPES_2D[elem_type]), nlgeom, 2)
        return
    nodes = SHAPES_2D[elem_type]
    _, S = _solve(tmp_path, nodes, elem_type, _bc_xheld_2d(nodes), nlgeom, 2)
    want = -E * ETH / (1.0 - NU)
    np.testing.assert_allclose(S[:, 0], want, rtol=0, atol=TOL)
    np.testing.assert_allclose(S[:, 2], want, rtol=0, atol=TOL)
    np.testing.assert_allclose(S[:, [1, 3]], 0.0, atol=TOL)


@pytest.mark.parametrize("elem_type", list(SHAPES_CAX))
def test_cax_free_expansion(tmp_path, elem_type):
    nodes = SHAPES_CAX[elem_type]
    solver, S = _solve(tmp_path, nodes, elem_type, _bc_cax_free(nodes), False, 2)
    np.testing.assert_allclose(S, 0.0, atol=TOL)
    U, row = _u_nodes(solver, 2)
    for i, p in enumerate(nodes, 1):
        np.testing.assert_allclose(U[row[i], 0], ETH * p[0], rtol=0, atol=1e-10)


def test_rotation_check_3d_c3d20(tmp_path):
    # C3D20 (cr_wrap kernel 15, symmetric node layout) stays supported under NLGEOM=YES; C3D10 is refused.
    nodes = _HEX20
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bcs = []
    for i, p in enumerate(nodes, 1):
        u = (1.0 + ETH) * (R @ np.array(p, float)) - np.array(p, float)
        for d in range(3):
            bcs.append(f"{i},{d + 1},{d + 1},{u[d]:.17g}")
    _, S = _solve(tmp_path, nodes, "C3D20", bcs, True, 3)
    np.testing.assert_allclose(S, 0.0, atol=1e-7)


def test_rotation_check_2d_cpe4(tmp_path):
    nodes = _QUAD
    s = 1.0 + (1.0 + NU) * ETH
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    bcs = []
    for i, p in enumerate(nodes, 1):
        u = s * (R @ np.array(p, float)) - np.array(p, float)
        for d in range(2):
            bcs.append(f"{i},{d + 1},{d + 1},{u[d]:.17g}")
    _, S = _solve(tmp_path, nodes, "CPE4", bcs, True, 2)
    np.testing.assert_allclose(S[:, [0, 1, 3]], 0.0, atol=1e-7)
    np.testing.assert_allclose(S[:, 2], -E * ETH, rtol=0, atol=TOL)


def test_first_order_element_uses_the_element_average_temperature(tmp_path):
    nodes = _CUBE
    vals = [20.0, 20.0, 20.0, 20.0, 220.0, 220.0, 220.0, 220.0]
    temp_lines = [f"{i}, {v}" for i, v in enumerate(vals, 1)]
    solver, S = _solve(tmp_path, nodes, "C3D8R", _bc_free_3d(nodes), False, 3,
                       temp_lines=temp_lines, init_lines=["ALLN, 20."])
    np.testing.assert_allclose(S, 0.0, atol=TOL)
    U, row = _u_nodes(solver, 3)
    for i, p in enumerate(nodes, 1):
        np.testing.assert_allclose(U[row[i]], ALPHA * 100.0 * np.array(p, float), rtol=0, atol=1e-10)


def _nonuniform_deck(nodes, elem_type, dim, nlgeom):
    if dim == 3:
        temp_lines = [f"{i}, {220.0 if i == 1 else 120.0}" for i in range(1, len(nodes) + 1)]
        bcs = _bc_free_3d(nodes)
    else:
        temp_lines = [f"{i}, {220.0 if i == 1 else 120.0}" for i in range(1, len(nodes) + 1)]
        bcs = _bc_free_2d(nodes)
    return _deck(nodes, elem_type, bcs, nlgeom, dim, temp_lines=temp_lines)


@pytest.mark.parametrize("elem_type,dim", [("CPE4I", 2), ("C3D10", 3)])
def test_nonuniform_temperature_on_incompatible_or_second_order_element_is_refused(tmp_path, elem_type, dim):
    nodes = SHAPES_2D[elem_type] if dim == 2 else SHAPES_3D[elem_type]
    path = tmp_path / "d.inp"
    path.write_text(_nonuniform_deck(nodes, elem_type, dim, False))
    with pytest.raises(NotImplementedError, match="non-uniform"):
        execute_inp(str(path), verbose=False)


@pytest.mark.parametrize("elem_type", ["C3D4", "C3D6", "C3D10", "C3D10M"])
def test_python_api_solver_refuses_nlgeom_thermal_strain(elem_type):
    # The direct solver path has no Model to run _refuse_unrepresented_thermal_strain: its own check
    # must refuse the same NLGEOM=YES thermal strain for these kernels.
    from dispsolver.mesh3d import Mesh3D
    from dispsolver.solver3d.dynamic3d import DynamicSolver3D
    nodes = SHAPES_3D[elem_type]
    mesh = Mesh3D()
    for i, p in enumerate(nodes, 1):
        mesh.add_node(i, float(p[0]), float(p[1]), float(p[2]))
    mesh.add_element(1, list(range(1, len(nodes) + 1)), elem_type, pid=0)
    mat = {"E": E, "nu": NU, "expansion": {"type": "ISO", "table": [(ALPHA, 0.0)], "zero": 0.0}}
    solver = DynamicSolver3D(mesh, materials={0: mat}, nlgeom=True)
    solver.set_initial_temperature(np.full(len(nodes), 20.0))
    solver.nodal_temperature[:] = 20.0 + DT
    with pytest.raises(NotImplementedError, match=rf"{elem_type}.*NLGEOM=YES.*cr_generic_3d\.py"):
        solver.assemble_system(np.zeros(solver.num_dofs))


def _stiffness_gap(tmp_path, elem_type, dim):
    nodes = SHAPES_3D[elem_type] if dim == 3 else SHAPES_2D[elem_type]
    bcs = _bc_free_3d(nodes) if dim == 3 else _bc_free_2d(nodes)
    solver, _ = _solve(tmp_path, nodes, elem_type, bcs, False, dim)
    n = solver.num_dofs
    rng = np.random.default_rng(0)
    u = 1e-4 * rng.standard_normal(n)
    old = np.array(solver._trial_temperature, copy=True)
    try:
        solver._trial_temperature = old.copy()
        K_hot = solver.assemble_system(u)[0]
        solver._trial_temperature = solver.initial_temperature.copy()
        K_cold = solver.assemble_system(u)[0]
    finally:
        solver._trial_temperature = old
    A = K_hot.toarray() if hasattr(K_hot, "toarray") else np.asarray(K_hot)
    B = K_cold.toarray() if hasattr(K_cold, "toarray") else np.asarray(K_cold)
    return np.linalg.norm(A - B) / np.linalg.norm(B)


@pytest.mark.parametrize("elem_type,dim", [("C3D10", 3), ("C3D8H", 3)])
def test_thermal_strain_does_not_change_the_tangent(tmp_path, elem_type, dim):
    assert _stiffness_gap(tmp_path, elem_type, dim) < 1e-12


@pytest.mark.parametrize("nlgeom", [False, True], ids=["nlgeom_off", "nlgeom_on"])
def test_c3d8r_linear_elastic_output_is_the_small_strain_kernel_stress(tmp_path, nlgeom):
    # The C3D8R kernels 8/13 assemble C @ eps (small strain), not a PK1 stress; the recovered
    # stress must be the same C @ eps even when F0 != I.  A PK1 push with F0 would divide the
    # lateral stress by 1 + eps_x (= 1.01 here), a 1% error.
    eps = 0.01
    nodes = _CUBE
    bcs = []
    for i, p in enumerate(nodes, 1):
        bcs.append(f"{i},1,1,{eps * p[0]:.17g}")
        bcs.append(f"{i},2,2,0.0")
        bcs.append(f"{i},3,3,0.0")
    deck = _deck(nodes, "C3D8R", bcs, nlgeom, 3)
    deck = deck.replace(f"*EXPANSION\n{ALPHA}\n", "")
    deck = deck.replace("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, 20.\n", "")
    deck = deck.replace(f"*TEMPERATURE\nALLN, {20.0 + DT}\n", "")
    path = tmp_path / "d.inp"
    path.write_text(deck)
    out = execute_inp(str(path), verbose=False)
    assert out["converged"]
    S = np.asarray(recover_3d_fields(out["solver"], ["S"])["S"].data)
    lam = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
    mu = E / (2.0 * (1.0 + NU))
    want = np.array([(lam + 2.0 * mu) * eps, lam * eps, lam * eps, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(S[0], want, rtol=0, atol=1e-10 * abs(want[0]))


@pytest.mark.parametrize("elem_type,dim", [("C3D10", 3), ("CPE4", 2)])
def test_recovery_thermal_stress_follows_an_in_place_temperature_change(tmp_path, elem_type, dim):
    # Recovery must not cache sigma_th by the identity of solver.nodal_temperature: changing the
    # temperature in place (same array object) must change the reported thermal stress.
    nodes = _mesh_3d(elem_type)[0] if dim == 3 else SHAPES_2D[elem_type]
    bcs = _bc_xheld_3d(nodes) if dim == 3 else _bc_xheld_2d(nodes)
    solver, S0 = _solve(tmp_path, nodes, elem_type, bcs, False, dim)
    solver.nodal_temperature[:] = 20.0 + 2.0 * DT          # dT doubled: 100 -> 200
    recover = recover_3d_fields if dim == 3 else recover_2d_fields
    S1 = np.asarray(recover(solver, ["S"])["S"].data)
    # u is unchanged, so the mechanical stress is unchanged and the recovered stress gains only
    # the extra thermal initial stress delta(sigma_th) = -E/(1-2nu) delta(eps_th) on xx,yy,zz.
    delta = np.zeros_like(S0)
    delta[:, :3] = -E * ETH / (1.0 - 2.0 * NU)
    np.testing.assert_allclose(S1, S0 + delta, rtol=0, atol=TOL)
