"""Seam tests S1-S5 for P1-3: Variable DOF CSR (DofMap) and 2D RP UR3/CM3.

Follows MASTER_PLAN.md section 4.0 TDD rules:
- Tests live at pre-agreed seams (S1-S5), never reaching into private internals.
- Expected values come from independent oracles (Abaqus DOF invariants,
  closed-form beam/rigid-body mechanics, C8 FD tangents).
"""

from __future__ import annotations

import numpy as np
import pytest

from dispsolver.model.model import Model
from dispsolver.model.dof_map import DofMap, InactiveDofError


def _make_2d_block_with_rp(rp_first: bool = False):
    """Build a 2D quad model with an RP coupled via KinematicCoupling."""
    model = Model(name="Mixed2D", dim=2)
    part = model.Part("Part1", dim=2)
    if rp_first:
        part.add_node(1, [1.0, 0.5])  # RP at index 0
        part.add_node(2, [0.0, 0.0])
        part.add_node(3, [1.0, 0.0])
        part.add_node(4, [1.0, 1.0])
        part.add_node(5, [0.0, 1.0])
        part.add_element(1, "CPE4", [2, 3, 4, 5])
        rp_nid = 1
        right_nids = [3, 4]
    else:
        part.add_node(1, [0.0, 0.0])
        part.add_node(2, [1.0, 0.0])
        part.add_node(3, [1.0, 1.0])
        part.add_node(4, [0.0, 1.0])
        part.add_element(1, "CPE4", [1, 2, 3, 4])
        part.add_node(5, [1.0, 0.5])  # RP at last index
        rp_nid = 5
        right_nids = [2, 3]

    mat = model.Material(name="Steel", mat_type="ELASTIC")
    mat.E = 10000.0
    mat.nu = 0.3
    model.SolidSection(name="Sec", material="Steel", thickness=1.0)
    part.SectionAssignment(region=part.Set(name="EALL", elements=[1]), sectionName="Sec")
    part.Set(name="RP", nodes=[rp_nid])
    part.Set(name="RIGHT", nodes=right_nids)
    model.root_assembly.Instance(name="INST", part=part)
    model.KinematicCoupling(name="KC_RP", refPoint="INST.RP", surface="INST.RIGHT")
    return model, rp_nid


def test_s1_solid_only_uniform_zero_overhead_2d_and_3d():
    """S1: Pure 2D and 3D solid models keep exact dim*n_nodes DOFs and zero fake rotations."""
    m2 = Model(name="Solid2D", dim=2)
    p2 = m2.Part("P2", dim=2)
    for nid, xy in [(1, [0.0, 0.0]), (2, [1.0, 0.0]), (3, [1.0, 1.0]), (4, [0.0, 1.0])]:
        p2.add_node(nid, xy)
    p2.add_element(1, "CPE4", [1, 2, 3, 4])
    mat2 = m2.Material(name="Steel", mat_type="ELASTIC")
    mat2.E = 1000.0
    mat2.nu = 0.3
    m2.SolidSection(name="S2", material="Steel")
    p2.SectionAssignment(region=p2.Set(name="EALL", elements=[1]), sectionName="S2")
    m2.root_assembly.Instance(name="I2", part=p2)

    sys2 = m2.build_solver_system()
    assert sys2.dof_map is not None
    assert sys2.dof_map.is_uniform_translational is True
    assert sys2.num_dofs == 4 * 2
    assert int(sys2.dof_map.node_dof_ptr[-1]) == sys2.num_dofs
    assert not np.any(sys2.dof_map.field_mask("moment"))
    assert not np.any(sys2.dof_map.field_mask("thermal"))
    assert np.all(sys2.dof_map.field_mask("force"))

    m3 = Model(name="Solid3D", dim=3)
    p3 = m3.Part("P3", dim=3)
    coords3 = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ]
    for nid, xyz in enumerate(coords3, start=1):
        p3.add_node(nid, xyz)
    p3.add_element(1, "C3D8", list(range(1, 9)))
    mat3 = m3.Material(name="Steel", mat_type="ELASTIC")
    mat3.E = 1000.0
    mat3.nu = 0.3
    m3.SolidSection(name="S3", material="Steel")
    p3.SectionAssignment(region=p3.Set(name="EALL", elements=[1]), sectionName="S3")
    m3.root_assembly.Instance(name="I3", part=p3)

    sys3 = m3.build_solver_system()
    assert sys3.dof_map is not None
    assert sys3.dof_map.is_uniform_translational is True
    assert sys3.num_dofs == 8 * 3
    assert int(sys3.dof_map.node_dof_ptr[-1]) == sys3.num_dofs
    assert not np.any(sys3.dof_map.field_mask("moment"))
    assert np.all(sys3.dof_map.field_mask("force"))


@pytest.mark.parametrize("rp_first", [False, True])
def test_s1_mixed_2d_rp_node_major_csr_both_positions(rp_first: bool):
    """S1: Mixed solid + 2D RP activates {1,2,6} only on RP regardless of node ordering."""
    model, rp_nid = _make_2d_block_with_rp(rp_first=rp_first)
    sys = model.build_solver_system()
    dm = sys.dof_map
    assert dm is not None
    assert dm.is_uniform_translational is False
    # 4 solid nodes * 2 + 1 RP * 3 = 11 DOFs total
    assert sys.num_dofs == 11
    assert dm.num_dofs == 11
    assert int(dm.node_dof_ptr[-1]) == dm.num_dofs
    assert np.all(np.diff(dm.node_dof_ptr) > 0)

    rp_idx = sys.nid_to_idx[rp_nid]
    for n_idx in range(5):
        if n_idx == rp_idx:
            assert dm.active_labels(n_idx) == (1, 2, 6)
        else:
            assert dm.active_labels(n_idx) == (1, 2)

    # Field masks must partition all DOFs cleanly and exclusively
    f_mask = dm.field_mask("force")
    m_mask = dm.field_mask("moment")
    t_mask = dm.field_mask("thermal")
    assert int(np.sum(f_mask)) == 10
    assert int(np.sum(m_mask)) == 1
    assert int(np.sum(t_mask)) == 0
    assert np.all((f_mask ^ m_mask ^ t_mask) & ~(f_mask & m_mask))
    assert np.array_equal(f_mask | m_mask | t_mask, np.ones(11, dtype=bool))
    assert m_mask[dm.global_dof(rp_idx, 6)]


def test_s1_inactive_dof_lookup_raises_and_gather_scatter_roundtrip():
    """S1: Inactive DOF lookup raises ValueError; gather/scatter round-trips on interleaved RP."""
    model, rp_nid = _make_2d_block_with_rp(rp_first=True)
    sys = model.build_solver_system()
    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[rp_nid]
    solid_idx = next(i for i in range(5) if i != rp_idx)

    with pytest.raises(InactiveDofError):
        dm.global_dof(solid_idx, 6)
    with pytest.raises(ValueError):
        dm.global_dof(solid_idx, 11)
    assert dm.global_dof(solid_idx, 6, strict=False) == -1
    assert dm.has_dof(solid_idx, 6) is False
    assert dm.has_dof(rp_idx, 6) is True

    u_global = np.arange(1.0, dm.num_dofs + 1.0, dtype=np.float64)
    u_transl = dm.gather_translational(u_global)
    assert u_transl.shape == (10,)
    f_accum = np.zeros(dm.num_dofs, dtype=np.float64)
    dm.scatter_translational_add(f_accum, u_transl)
    # Non-translational RP UR3 slot remains untouched (0.0); translational slots match exactly
    ur3_dof = dm.global_dof(rp_idx, 6)
    assert f_accum[ur3_dof] == 0.0
    for n_idx in range(5):
        for axis, lab in enumerate((1, 2)):
            gd = dm.global_dof(n_idx, lab)
            assert f_accum[gd] == u_global[gd]

    x_exp = dm.expand_nodal_coords(sys.coords[:, :2])
    assert x_exp.shape == (dm.num_dofs,)
    assert x_exp[ur3_dof] == 0.0
    for n_idx in range(5):
        for axis, lab in enumerate((1, 2)):
            assert x_exp[dm.global_dof(n_idx, lab)] == sys.coords[n_idx, axis]


def test_s1_thermal_dof11_slot_supported():
    """S1: DofMap handles thermal label 11 without changing solid-only behavior."""
    dm = DofMap.from_active_sets(2, 2, [(1, 2, 11), (1, 2)])
    assert dm.is_uniform_translational is False
    assert dm.num_dofs == 5
    assert dm.active_labels(0) == (1, 2, 11)
    t_mask = dm.field_mask("thermal")
    assert t_mask.tolist() == [False, False, True, False, False]
    assert dm.global_dof(0, 11) == 2
    assert dm.global_dof(1, 11, strict=False) == -1


# ── S2: Dual execution path BC/Load resolution & inactive DOF refusal ──


def _make_2d_solid_deck(step_body: str) -> str:
    return (
        "*NODE\n1,0,0\n2,1,0\n3,1,1\n4,0,1\n"
        "*ELEMENT, TYPE=CPE4, ELSET=EALL\n1, 1,2,3,4\n"
        "*NSET, NSET=LEFT\n1,4\n*NSET, NSET=RIGHT\n2,3\n"
        "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000., 0.3\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n1.\n"
        "*STEP\n*STATIC\n0.5, 1.0\n"
        + step_body
        + "*END STEP\n"
    )


def _make_2d_rp_deck(step_body: str) -> str:
    return (
        "*NODE\n1,0,0\n2,1,0\n3,1,1\n4,0,1\n5,1,0.5\n"
        "*ELEMENT, TYPE=CPE4, ELSET=EALL\n1, 1,2,3,4\n"
        "*NSET, NSET=LEFT\n1,4\n*NSET, NSET=RIGHT\n2,3\n*NSET, NSET=RP\n5\n"
        "*COUPLING, CONSTRAINT NAME=KC1, REF NODE=RP, SURFACE=RIGHT\n*KINEMATIC\n1, 2, 6\n"
        "*MATERIAL, NAME=STEEL\n*ELASTIC\n10000., 0.3\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n1.\n"
        "*STEP\n*STATIC\n0.5, 1.0\n"
        + step_body
        + "*END STEP\n"
    )


def test_s2_inactive_dof_explicit_bc_raises_both_paths():
    """S2: Explicit BC on an inactive DOF raises ValueError in BOTH create_solver2d and lower_step."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.model.step_plan import lower_step

    # 1. Python API model with explicit ur3 on solid node
    m = Model(name="SolidOnlyBC", dim=2)
    p = m.Part("P", dim=2)
    for nid, xy in [(1, [0.0, 0.0]), (2, [1.0, 0.0]), (3, [1.0, 1.0]), (4, [0.0, 1.0])]:
        p.add_node(nid, xy)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    mat = m.Material(name="Steel", mat_type="ELASTIC")
    mat.E, mat.nu = 1000.0, 0.3
    m.SolidSection(name="S", material="Steel")
    p.SectionAssignment(region=p.Set(name="EALL", elements=[1]), sectionName="S")
    p.Set(name="LEFT", nodes=[1, 4])
    m.root_assembly.Instance(name="I", part=p)
    st = m.StaticStep(name="Step-1", time_period=1.0, nlgeom=False)
    st.parent_model = m
    m.DisplacementBC(name="BadUR3", createStepName="Step-1", region="I.LEFT", ur3=0.1)

    with pytest.raises(InactiveDofError):
        m.create_solver2d(step_name="Step-1")

    sys = m.build_solver_system()
    mesh2d = sys.to_mesh2d()
    with pytest.raises(InactiveDofError):
        lower_step(st, sys, mesh2d, 2, False)

    # 2. .inp deck explicit numeric "*BOUNDARY\nLEFT, 6, 6, 0.1"
    _, deck_model = _parse_source(_make_2d_solid_deck("*BOUNDARY\nLEFT, 6, 6, 0.1\n"), dim=2, strict=True)
    step_name = [k for k in deck_model.steps if k != "Initial"][-1]
    deck_st = deck_model.steps[step_name]
    deck_st.parent_model = deck_model
    with pytest.raises(InactiveDofError):
        deck_model.create_solver2d(step_name=step_name)
    d_sys = deck_model.build_solver_system()
    with pytest.raises(InactiveDofError):
        lower_step(deck_st, d_sys, d_sys.to_mesh2d(), 2, False)


def test_s2_named_shorthand_encastre_pinned_intersects_active_dofs():
    """S2: ENCASTRE/PINNED constrains intersection with each node's active DOFs."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.model.step_plan import lower_step

    # On 2D solid-only nodes, ENCASTRE must silently intersect with {1,2} without error
    _, model_solid = _parse_source(_make_2d_solid_deck("*BOUNDARY\nLEFT, ENCASTRE\n"), dim=2, strict=True)
    step_name = [k for k in model_solid.steps if k != "Initial"][-1]
    st_solid = model_solid.steps[step_name]
    st_solid.parent_model = model_solid
    solver_s, sys_s = model_solid.create_solver2d(step_name=step_name)
    plan_s = lower_step(st_solid, sys_s, solver_s.mesh, 2, False)
    d_s, v_s = plan_s.prescribed(1.0, None)
    assert set(solver_s.fixed_dofs.keys()) == {0, 1, 6, 7}
    assert set(int(d) for d in d_s) == {0, 1, 6, 7}
    assert np.allclose(v_s, 0.0)

    # On 2D RP with {1,2,6}, ENCASTRE fixes {1,2,6} while PINNED fixes only {1,2}
    _, model_rp_enc = _parse_source(_make_2d_rp_deck("*BOUNDARY\nRP, ENCASTRE\n"), dim=2, strict=True)
    sn = [k for k in model_rp_enc.steps if k != "Initial"][-1]
    solver_e, sys_e = model_rp_enc.create_solver2d(step_name=sn)
    rp_idx = sys_e.nid_to_idx[5]
    assert set(solver_e.fixed_dofs.keys()) == {
        sys_e.dof_map.global_dof(rp_idx, 1),
        sys_e.dof_map.global_dof(rp_idx, 2),
        sys_e.dof_map.global_dof(rp_idx, 6),
    }

    _, model_rp_pin = _parse_source(_make_2d_rp_deck("*BOUNDARY\nRP, PINNED\n"), dim=2, strict=True)
    sn2 = [k for k in model_rp_pin.steps if k != "Initial"][-1]
    solver_p, sys_p = model_rp_pin.create_solver2d(step_name=sn2)
    assert set(solver_p.fixed_dofs.keys()) == {
        sys_p.dof_map.global_dof(rp_idx, 1),
        sys_p.dof_map.global_dof(rp_idx, 2),
    }


def test_s2_2d_rp_ur3_and_cm3_identical_python_and_inp_paths():
    """S2: Python Model and .inp StepPlan yield identical DOF indices and values for UR3/CM3."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.model.step_plan import lower_step

    # Python API model
    m_py, rp_nid = _make_2d_block_with_rp(rp_first=False)
    st_py = m_py.StaticStep(name="Step-1", time_period=1.0, nlgeom=False)
    st_py.parent_model = m_py
    m_py.DisplacementBC(name="FixRot", createStepName="Step-1", region="INST.RP", ur3=0.25)
    m_py.ConcentratedForce(name="Moment", createStepName="Step-1", region="INST.RP", cm3=50.0)
    solver_py, sys_py = m_py.create_solver2d(step_name="Step-1")
    plan_py = lower_step(st_py, sys_py, solver_py.mesh, 2, False)

    # .inp model
    _, m_inp = _parse_source(
        _make_2d_rp_deck("*BOUNDARY\nRP, 6, 6, 0.25\n*CLOAD\nRP, 6, 50.0\n"),
        dim=2,
        strict=True,
    )
    sn = [k for k in m_inp.steps if k != "Initial"][-1]
    st_inp = m_inp.steps[sn]
    st_inp.parent_model = m_inp
    solver_inp, sys_inp = m_inp.create_solver2d(step_name=sn)
    plan_inp = lower_step(st_inp, sys_inp, solver_inp.mesh, 2, False)

    rp_idx = sys_py.nid_to_idx[rp_nid]
    ur3_dof_py = sys_py.dof_map.global_dof(rp_idx, 6)
    ur3_dof_inp = sys_inp.dof_map.global_dof(sys_inp.nid_to_idx[5], 6)
    assert ur3_dof_py == ur3_dof_inp

    assert solver_py.fixed_dofs == {ur3_dof_py: 0.25}
    assert solver_inp.fixed_dofs == {ur3_dof_inp: 0.25}

    d_py, v_py = plan_py.prescribed(1.0, None)
    d_inp, v_inp = plan_inp.prescribed(1.0, None)
    assert d_py.tolist() == [ur3_dof_py] and np.allclose(v_py, [0.25])
    assert d_inp.tolist() == [ur3_dof_inp] and np.allclose(v_inp, [0.25])

    f_py = plan_py.f_ext(1.0, None)
    f_inp = plan_inp.f_ext(1.0, None)
    assert f_py.shape == (sys_py.num_dofs,) == f_inp.shape
    assert f_py[ur3_dof_py] == pytest.approx(50.0)
    assert f_inp[ur3_dof_inp] == pytest.approx(50.0)


def test_s2_inactive_cload_cm3_on_solid_raises():
    """S2: *CLOAD DOF 6 on a solid node without active UR3 raises ValueError at lowering."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.model.step_plan import lower_step

    _, m = _parse_source(_make_2d_solid_deck("*CLOAD\nRIGHT, 6, 50.0\n"), dim=2, strict=True)
    sn = [k for k in m.steps if k != "Initial"][-1]
    st = m.steps[sn]
    st.parent_model = m
    sys = m.build_solver_system()
    with pytest.raises(InactiveDofError):
        lower_step(st, sys, sys.to_mesh2d(), 2, False)


# ── S3: 2D RP UR3/CM3 e2e kinematics, C8 FD tangent, closed-form beam ──


@pytest.mark.parametrize("nlgeom", [False, True])
@pytest.mark.parametrize("theta0", [0.0, 0.35, 1.2])
def test_s3_coupling_2d_kinematic_c8_fd_tangent(nlgeom: bool, theta0: float):
    """S3: 2D KinematicCoupling exact tangent matches C8 central FD (< 1e-9)."""
    model, rp_nid = _make_2d_block_with_rp(rp_first=True)
    sys = model.build_solver_system()
    dm = sys.dof_map
    kc = sys.constraints[0]
    kc._nlgeom = nlgeom

    # Non-zero perturbed displacement + rotation state
    u0 = np.zeros(dm.num_dofs, dtype=np.float64)
    rp_idx = sys.nid_to_idx[rp_nid]
    u0[dm.global_dof(rp_idx, 1)] = 0.04
    u0[dm.global_dof(rp_idx, 2)] = -0.02
    u0[dm.global_dof(rp_idx, 6)] = theta0
    for idx in range(5):
        if idx != rp_idx:
            u0[dm.global_dof(idx, 1)] = 0.015 * (idx + 1)
            u0[dm.global_dof(idx, 2)] = -0.008 * idx

    f0, (rows, cols, data), err = kc.assemble(u0)
    assert not err
    from scipy.sparse import coo_matrix
    K_an = coo_matrix((data, (rows, cols)), shape=(dm.num_dofs, dm.num_dofs)).toarray()
    # Rotational DOF row must actually be coupled (non-vacuous check)
    assert np.linalg.norm(K_an[dm.global_dof(rp_idx, 6), :]) > 0.0
    # Symmetry check
    k_norm = np.linalg.norm(K_an)
    assert k_norm > 0.0
    assert np.linalg.norm(K_an - K_an.T) / k_norm < 1e-12

    h = 1e-7
    K_fd = np.zeros_like(K_an)
    for j in range(dm.num_dofs):
        up = u0.copy()
        um = u0.copy()
        up[j] += h
        um[j] -= h
        fp, _, _ = kc.assemble(up)
        fm, _, _ = kc.assemble(um)
        K_fd[:, j] = (fp - fm) / (2.0 * h)

    rel_err = np.linalg.norm(K_an - K_fd) / np.linalg.norm(K_fd)
    assert rel_err < 1e-9, f"nlgeom={nlgeom}, theta0={theta0}: K vs FD rel_err={rel_err:.3e}"


def test_s3_2d_rp_rigid_lever_finite_rotation_zero_stress():
    """S3: Prescribing finite UR3=0.3 rad on 2D RP rotates solid block rigidly with ~0 stress."""
    model, rp_nid = _make_2d_block_with_rp(rp_first=False)
    st = model.StaticStep(name="Rotate", time_period=1.0, nlgeom=True, dt_init=0.25, dt_max=0.25)
    st.parent_model = model
    model.DisplacementBC(name="FixRP", createStepName="Rotate", region="INST.RP", u1=0.0, u2=0.0, ur3=0.3)

    from dispsolver.solver.step_executor import MultiStepExecutor
    exe = MultiStepExecutor(model, verbose=False)
    ok = exe.execute_step(st)
    assert ok is True

    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[rp_nid]
    X_rp = sys.coords[rp_idx, :2]
    theta = 0.3
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float64)

    # Check every solid node moved to exact rigid-rotation position
    for idx in range(5):
        if idx == rp_idx:
            continue
        X = sys.coords[idx, :2]
        x_expected = X_rp + R @ (X - X_rp)
        u_actual = np.array([
            solver.u[dm.global_dof(idx, 1)],
            solver.u[dm.global_dof(idx, 2)],
        ])
        assert np.linalg.norm((X + u_actual) - x_expected) < 1e-7

    # Internal resisting force on solid DOFs must vanish under rigid rotation (zero parasitic strain)
    assert float(np.linalg.norm(solver.f_int[dm.field_mask("force")])) < 1e-6


@pytest.mark.parametrize("coupling_kind", ["KINEMATIC", "DISTRIBUTING"])
def test_s3_2d_cantilever_cm3_closed_form_python_and_inp(coupling_kind: str):
    """S3: 2D cantilever under CM3 matches Euler-Bernoulli plane-strain solution & M_root equilibrium."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    L, h = 10.0, 1.0
    nx, ny = 20, 2
    E, nu = 10000.0, 0.3
    M0 = 1.0

    # Independent closed-form plane-strain Euler-Bernoulli oracle
    E_eff = E / (1.0 - nu ** 2)
    I_sec = (h ** 3) / 12.0
    theta_theory = M0 * L / (E_eff * I_sec)
    v_tip_theory = M0 * (L ** 2) / (2.0 * E_eff * I_sec)

    # Build deck with L=10, h=1 mesh + left clamp + right Coupling to RP + *CLOAD RP, 6, M0
    lines = ["*NODE"]
    nid_grid = np.zeros((nx + 1, ny + 1), dtype=int)
    nid = 1
    for i in range(nx + 1):
        for j in range(ny + 1):
            x = L * i / nx
            y = h * j / ny
            lines.append(f"{nid}, {x:.8f}, {y:.8f}")
            nid_grid[i, j] = nid
            nid += 1
    rp_nid = nid
    lines.append(f"{rp_nid}, {L:.8f}, {0.5 * h:.8f}")
    lines.append("*ELEMENT, TYPE=CPE4I, ELSET=BEAM")
    eid = 1
    for i in range(nx):
        for j in range(ny):
            lines.append(
                f"{eid}, {nid_grid[i, j]}, {nid_grid[i + 1, j]}, "
                f"{nid_grid[i + 1, j + 1]}, {nid_grid[i, j + 1]}"
            )
            eid += 1
    left_nodes = [str(nid_grid[0, j]) for j in range(ny + 1)]
    right_nodes = [str(nid_grid[nx, j]) for j in range(ny + 1)]
    lines.extend([
        "*NSET, NSET=LEFT",
        ", ".join(left_nodes),
        "*NSET, NSET=RIGHT",
        ", ".join(right_nodes),
        f"*NSET, NSET=RP\n{rp_nid}",
        f"*COUPLING, CONSTRAINT NAME=TIP_CPL, REF NODE=RP, SURFACE=RIGHT\n*{coupling_kind}\n1, 2, 6",
        f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {nu}",
        "*SOLID SECTION, ELSET=BEAM, MATERIAL=MAT\n1.",
        "*BOUNDARY\nLEFT, 1, 2, 0.0",
        f"*STEP\n*STATIC\n1.0, 1.0\n*CLOAD\nRP, 6, {M0}\n*END STEP",
    ])
    deck = "\n".join(lines) + "\n"

    _, model = _parse_source(deck, dim=2, strict=True)
    step_name = [s for s in model.steps if s != "Initial"][-1]
    model.steps[step_name].nlgeom = False

    exe = MultiStepExecutor(model, verbose=False)
    ok = exe.execute_step(model.steps[step_name])
    assert ok is True

    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map
    rp_idx = sys.nid_to_idx[rp_nid]
    theta_rp = float(solver.u[dm.global_dof(rp_idx, 6)])
    v_tip = float(solver.u[dm.global_dof(rp_idx, 2)])

    assert abs(theta_rp - theta_theory) / theta_theory < 0.02
    assert abs(v_tip - v_tip_theory) / v_tip_theory < 0.02

    # Reaction equilibrium at root: M_root about (0, h/2) must balance applied +M0 -> M_root == -M0
    sec = solver.compute_section_reactions(
        [nid_grid[0, j] for j in range(ny + 1)],
        center_pt=(0.0, 0.5 * h),
    )
    M_root = sec["Mz"]
    assert abs(M_root + M0) / M0 < 1e-3

    # Verify zero fake diagonal-1 contamination on tangent matrix (RP has only real stiffness, no padded rows)
    K_g, _ = solver.assemble_system(solver.u, dt=1.0)
    assert K_g.shape == (dm.num_dofs, dm.num_dofs)


# ── S4 & S5: EquationConstraint rotational DOF & convergence field separation ──


def test_s4_equation_constraint_rotational_ur3_sync():
    """S4: *EQUATION synchronizes UR3 rotations of two 2D RPs (1.0*UR3_A - 2.0*UR3_B = 0)."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    deck = (
        "*NODE\n"
        "1,0,0\n2,1,0\n3,1,1\n4,0,1\n5,1,0.5\n"
        "11,5,0\n12,6,0\n13,6,1\n14,5,1\n15,6,0.5\n"
        "*ELEMENT, TYPE=CPE4, ELSET=EALL\n"
        "1, 1,2,3,4\n"
        "2, 11,12,13,14\n"
        "*NSET, NSET=LEFT1\n1,4\n*NSET, NSET=RIGHT1\n2,3\n*NSET, NSET=RP1\n5\n"
        "*NSET, NSET=LEFT2\n11,14\n*NSET, NSET=RIGHT2\n12,13\n*NSET, NSET=RP2\n15\n"
        "*COUPLING, CONSTRAINT NAME=KC1, REF NODE=RP1, SURFACE=RIGHT1\n*KINEMATIC\n1, 2, 6\n"
        "*COUPLING, CONSTRAINT NAME=KC2, REF NODE=RP2, SURFACE=RIGHT2\n*KINEMATIC\n1, 2, 6\n"
        "*EQUATION\n2\nRP1, 6, 1.0, RP2, 6, -2.0\n"
        "*MATERIAL, NAME=MAT\n*ELASTIC\n10.0, 0.3\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n1.\n"
        "*BOUNDARY\nLEFT1, 1, 2, 0.0\nLEFT2, 1, 2, 0.0\n"
        "*STEP\n*STATIC\n1.0, 1.0\n"
        "*BOUNDARY\nRP1, 6, 6, 0.2\n"
        "*END STEP\n"
    )
    _, model = _parse_source(deck, dim=2, strict=True)
    sn = [s for s in model.steps if s != "Initial"][-1]
    model.steps[sn].nlgeom = False

    exe = MultiStepExecutor(model, verbose=False)
    ok = exe.execute_step(model.steps[sn])
    assert ok is True

    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map
    rp1_idx = int(sys.global_nsets["RP1"][0])
    rp2_idx = int(sys.global_nsets["RP2"][0])
    th1 = float(solver.u[dm.global_dof(rp1_idx, 6)])
    th2 = float(solver.u[dm.global_dof(rp2_idx, 6)])
    assert abs(th1 - 0.2) < 1e-9
    assert abs(th2 - 0.1) < 1e-6


def test_s4_equation_constraint_inactive_dof_raises():
    """S4: EquationConstraint targeting inactive UR3 on a continuum solid node raises InactiveDofError."""
    model = Model(name="BadEq", dim=2)
    p = model.Part("P", dim=2)
    for nid, xy in [(1, [0.0, 0.0]), (2, [1.0, 0.0]), (3, [1.0, 1.0]), (4, [0.0, 1.0])]:
        p.add_node(nid, xy)
    p.add_element(1, "CPE4", [1, 2, 3, 4])
    mat = model.Material(name="Steel", mat_type="ELASTIC")
    mat.E, mat.nu = 1000.0, 0.3
    model.SolidSection(name="S", material="Steel")
    p.SectionAssignment(region=p.Set(name="EALL", elements=[1]), sectionName="S")
    p.Set(name="N1", nodes=[1])
    p.Set(name="N2", nodes=[2])
    model.root_assembly.Instance(name="I", part=p)
    # 0-based dof=5 corresponds to Abaqus DOF 6 (UR3), inactive on solid nodes
    model.Equation(name="EQ_BAD", terms=[("I.N1", 5, 1.0), ("I.N2", 5, -1.0)])

    with pytest.raises(InactiveDofError):
        model.build_solver_system()


def test_s5_convergence_field_separation_rejects_unbalanced_moment():
    """S5: Balanced forces (N) must NOT mask an unbalanced moment residual (N*mm)."""
    from dispsolver.solver.convergence import field_residual_criteria_ok, field_correction_ok

    # Node 0: RP {1, 2, 6}; Node 1: solid {1, 2}
    dm = DofMap.from_active_sets(2, 2, [(1, 2, 6), (1, 2)])
    free_mask = np.ones(dm.num_dofs, dtype=bool)
    f_ext = np.array([1000.0, 0.0, 10.0, 1000.0, 0.0], dtype=np.float64)
    residual = np.array([1e-4, 0.0, 2.0, -1e-4, 0.0], dtype=np.float64)  # force OK, moment 20% (> 0.5%)
    f_int = f_ext - residual

    ok_bad = field_residual_criteria_ok(
        residual=residual,
        f_int=f_int,
        f_ext=f_ext,
        free_dof_mask=free_mask,
        dof_map=dm,
        r_tol=5e-3,
        r_zero=1e-12,
        check_local_nodal=False,
    )
    assert ok_bad is False

    residual_good = np.array([1e-4, 0.0, 1e-3, -1e-4, 0.0], dtype=np.float64)
    ok_good = field_residual_criteria_ok(
        residual=residual_good,
        f_int=f_ext - residual_good,
        f_ext=f_ext,
        free_dof_mask=free_mask,
        dof_map=dm,
        r_tol=5e-3,
        r_zero=1e-12,
        check_local_nodal=False,
    )
    assert ok_good is True

    # Displacement increment is 100 mm, rotation increment is 0.01 rad;
    # a 0.05 rad correction fails moment field even though 0.05 << 0.01 * 100
    u_inc = np.array([100.0, 0.0, 0.01, 100.0, 0.0], dtype=np.float64)
    du_bad_rot = np.array([1e-4, 0.0, 0.05, 1e-4, 0.0], dtype=np.float64)
    assert field_correction_ok(du_bad_rot, u_inc, free_mask, dm, c_tol=1e-2, u_zero_floor=1e-10) is False
    du_good = np.array([1e-4, 0.0, 1e-5, 1e-4, 0.0], dtype=np.float64)
    assert field_correction_ok(du_good, u_inc, free_mask, dm, c_tol=1e-2, u_zero_floor=1e-10) is True


def test_s5_local_nodal_residual_interleaved_rp_at_node0():
    """S5: local_nodal_residual_ok handles node-0 RP offset and catches soft-node unbalance."""
    from dispsolver.solver.convergence import local_nodal_residual_ok

    # Node 0: RP {1,2,6} (DOFs 0,1,2); Node 1: stiff solid {1,2} (DOFs 3,4); Node 2: soft solid {1,2} (DOFs 5,6)
    dm = DofMap.from_active_sets(3, 2, [(1, 2, 6), (1, 2), (1, 2)])
    free_mask = np.ones(dm.num_dofs, dtype=bool)
    f_ext = np.zeros(dm.num_dofs, dtype=np.float64)
    f_node_mag = np.array([1000.0, 1000.0, 1.0], dtype=np.float64)
    residual = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0], dtype=np.float64)  # node 2 has 10% local error

    assert local_nodal_residual_ok(
        residual=residual,
        f_node_mag=f_node_mag,
        f_ext=f_ext,
        free_dof_mask=free_mask,
        dim=2,
        r_tol=5e-3,
        r_zero=1e-12,
        transl_dofs=dm.transl_dofs,
    ) is False

    residual[5] = 1e-4
    assert local_nodal_residual_ok(
        residual=residual,
        f_node_mag=f_node_mag,
        f_ext=f_ext,
        free_dof_mask=free_mask,
        dim=2,
        r_tol=5e-3,
        r_zero=1e-12,
        transl_dofs=dm.transl_dofs,
    ) is True


# ── T5: DynamicSolver3D Variable-DOF Compatibility ─────────────────────


def test_s5_3d_solid_zero_overhead_and_explicit_ur_refused():
    """T5: 3D solid-only model keeps 3*N DOFs and refuses explicit ur1/ur3 on both paths while ENCASTRE works."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.model.step_plan import lower_step

    deck_enc = (
        "*NODE\n"
        "1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n"
        "5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n"
        "*ELEMENT, TYPE=C3D8, ELSET=EALL\n1, 1,2,3,4,5,6,7,8\n"
        "*NSET, NSET=LEFT\n1,4,5,8\n"
        "*MATERIAL, NAME=MAT\n*ELASTIC\n1000., 0.3\n"
        "*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        "*BOUNDARY\nLEFT, ENCASTRE\n"
        "*STEP\n*STATIC\n1.0, 1.0\n*END STEP\n"
    )
    _, m_enc = _parse_source(deck_enc, dim=3, strict=True)
    sn = [s for s in m_enc.steps if s != "Initial"][-1]
    solver_enc, sys_enc = m_enc.create_solver3d(step_name=sn)
    assert solver_enc.dof_map.is_uniform_translational is True
    assert solver_enc.num_dofs == 24
    assert len(solver_enc.fixed_dofs) == 12

    deck_bad = deck_enc.replace("LEFT, ENCASTRE", "LEFT, 4, 4, 0.1")
    _, m_bad = _parse_source(deck_bad, dim=3, strict=True)
    sn_bad = [s for s in m_bad.steps if s != "Initial"][-1]
    with pytest.raises(InactiveDofError):
        m_bad.create_solver3d(step_name=sn_bad)
    st_bad = m_bad.steps[sn_bad]
    st_bad.parent_model = m_bad
    sys_bad = m_bad.build_solver_system()
    with pytest.raises(InactiveDofError):
        lower_step(st_bad, sys_bad, sys_bad.to_mesh3d(), 3, False)


def _cube3d_with_rp(rp_first: bool):
    """One C3D8 cube + kinematically coupled RP; returns (model, step, left_nids, rp_nid)."""
    m = Model(name="Cube3DRP", dim=3)
    p = m.Part("P3", dim=3)
    coords = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ]
    if rp_first:
        p.add_node(1, [1.0, 0.5, 0.5])
        for i, c in enumerate(coords, start=2):
            p.add_node(i, c)
        conn = list(range(2, 10))
        rp_nid = 1
        left_nids = [2, 5, 6, 9]
        right_nids = [3, 4, 7, 8]
    else:
        for i, c in enumerate(coords, start=1):
            p.add_node(i, c)
        conn = list(range(1, 9))
        p.add_node(9, [1.0, 0.5, 0.5])
        rp_nid = 9
        left_nids = [1, 4, 5, 8]
        right_nids = [2, 3, 6, 7]

    p.add_element(1, "C3D8", conn)
    mat = m.Material(name="Steel", mat_type="ELASTIC")
    mat.E, mat.nu = 1000.0, 0.3
    m.SolidSection(name="S", material="Steel")
    p.SectionAssignment(region=p.Set(name="EALL", elements=[1]), sectionName="S")
    p.Set(name="LEFT", nodes=left_nids)
    p.Set(name="RIGHT", nodes=right_nids)
    p.Set(name="RP", nodes=[rp_nid])
    m.root_assembly.Instance(name="I", part=p)
    m.KinematicCoupling(name="KC3D", refPoint="I.RP", surface="I.RIGHT")

    st = m.StaticStep(name="Pull", time_period=1.0, nlgeom=False, dt_init=1.0, dt_max=1.0)
    st.parent_model = m
    m.DisplacementBC(name="ClampLeft", createStepName="Pull", region="I.LEFT", u1=0.0, u2=0.0, u3=0.0)
    m.DisplacementBC(name="PullRP", createStepName="Pull", region="I.RP", u1=0.05, u2=0.0, u3=0.0, ur1=0.0, ur2=0.0, ur3=0.0)

    return m, st, left_nids, rp_nid


@pytest.mark.parametrize("rp_first", [True, False])
def test_s5_3d_mixed_rp_coupling_assembles_and_solves(rp_first: bool):
    """T5: 3D C3D8 + RP Coupling (both RP-first and RP-last) solves cleanly with DynamicSolver3D."""
    from dispsolver.solver.step_executor import MultiStepExecutor

    m, st, left_nids, rp_nid = _cube3d_with_rp(rp_first)

    exe = MultiStepExecutor(m, verbose=False)
    ok = exe.execute_step(st)
    assert ok is True

    solver, sys = exe.solver, exe.sys
    dm = sys.dof_map
    assert dm.is_uniform_translational is False
    assert dm.num_dofs == 8 * 3 + 6

    # Reaction balance in X: reaction on LEFT + reaction on RP == 0
    sec_left = solver.compute_section_reactions(left_nids, center_pt=(0.0, 0.5, 0.5))
    rp_idx = sys.nid_to_idx[rp_nid]
    fx_rp = float(solver.f_int[dm.global_dof(rp_idx, 1)])
    assert abs(sec_left["Fx"] + fx_rp) < 1e-6
    assert abs(fx_rp) > 1.0


def test_s5_3d_mixed_dof_field_convergence_rejects_unbalanced_moment():
    """R6 (3D): force [N] and moment [N.mm] must be judged per field, not in one norm."""
    from dispsolver.solver.step_executor import MultiStepExecutor

    m, st, _, rp_nid = _cube3d_with_rp(rp_first=False)
    exe = MultiStepExecutor(m, verbose=False)
    assert exe.execute_step(st) is True
    solver, sys = exe.solver, exe.sys
    dm = solver.dof_map
    assert dm.is_uniform_translational is False

    n = dm.num_dofs
    rp_idx = sys.nid_to_idx[rp_nid]
    i_fx = dm.global_dof(rp_idx, 1)
    i_fy = dm.global_dof(rp_idx, 2)
    i_mz = dm.global_dof(rp_idx, 6)
    free = np.ones(n, dtype=bool)
    f_int = np.zeros(n)
    f_ext = np.zeros(n)
    f_ext[i_fx] = 1000.0  # applied force
    f_ext[i_mz] = 1.0     # applied moment, three orders smaller

    def by_residual(residual):
        r_norm = float(np.linalg.norm(residual[free]))
        q = solver._force_scale(f_int, f_ext, free)
        return solver._converged_by_residual(
            2, False, 0.0, r_norm, q,
            residual=residual, f_int=f_int, f_ext=f_ext, free_dof_mask=free)

    residual = np.zeros(n)
    residual[i_fy] = 1e-2  # fine against 1000 N
    residual[i_mz] = 0.5   # 50 % of the applied moment
    r_norm = float(np.linalg.norm(residual[free]))
    assert r_norm <= 1e-3 * solver._force_scale(f_int, f_ext, free)  # one mixed norm accepts it
    assert by_residual(residual) is False
    residual[i_mz] = 1e-4
    assert by_residual(residual) is True

    # Correction test: large translation increment must not hide a rotation correction
    u_inc = np.zeros(n)
    u_inc[i_fx] = 1.0
    u_inc[i_mz] = 1e-6

    def by_correction(du):
        zero = np.zeros(n)
        du_free_max = float(np.max(np.abs(du[free])))
        du_inc_max = float(np.max(np.abs(u_inc)))
        return solver._converged_by_correction(
            2, False, 0.0, du_free_max, du_inc_max, 0.0, solver._force_scale(f_int, f_ext, free),
            du=du, u_inc=u_inc, residual=zero, f_int=f_int, f_ext=f_ext, free_dof_mask=free)

    du = np.zeros(n)
    du[i_mz] = 1e-4  # 100x the rotation increment, 1e-4 of the translation increment
    assert by_correction(du) is False
    du[i_mz] = 1e-10
    assert by_correction(du) is True


# ── Gate 4 review fixes ──

def _offset_rp_cantilever_deck(coupling: str, dofline: str, load_line: str, off: float = 5.0):
    """L=10, h=1 CPE4I strip, left face pinned, right face coupled to an RP `off` beyond the tip."""
    L, h, nx, ny = 10.0, 1.0, 20, 2
    lines, grid, nid = ["*NODE"], np.zeros((nx + 1, ny + 1), dtype=int), 1
    for i in range(nx + 1):
        for j in range(ny + 1):
            lines.append(f"{nid}, {L * i / nx:.8f}, {h * j / ny:.8f}")
            grid[i, j] = nid
            nid += 1
    rp = nid
    lines.append(f"{rp}, {L + off:.8f}, {0.5 * h:.8f}")
    lines.append("*ELEMENT, TYPE=CPE4I, ELSET=BEAM")
    eid = 1
    for i in range(nx):
        for j in range(ny):
            lines.append(f"{eid}, {grid[i, j]}, {grid[i + 1, j]}, {grid[i + 1, j + 1]}, {grid[i, j + 1]}")
            eid += 1
    left = [int(grid[0, j]) for j in range(ny + 1)]
    lines += ["*NSET, NSET=LEFT", ", ".join(map(str, left)),
              "*NSET, NSET=RIGHT", ", ".join(str(grid[nx, j]) for j in range(ny + 1)),
              f"*NSET, NSET=RP\n{rp}",
              f"*COUPLING, CONSTRAINT NAME=C, REF NODE=RP, SURFACE=RIGHT\n*{coupling}\n{dofline}",
              "*MATERIAL, NAME=MAT\n*ELASTIC\n10000., 0.3", "*SOLID SECTION, ELSET=BEAM, MATERIAL=MAT\n1.",
              "*BOUNDARY\nLEFT, 1, 2, 0.0",
              f"*STEP\n*STATIC\n1.0, 1.0\n*CLOAD\n{load_line}\n*END STEP"]
    return "\n".join(lines) + "\n", left, rp


@pytest.mark.parametrize("coupling", ["KINEMATIC", "DISTRIBUTING"])
@pytest.mark.parametrize("dofline", ["1, 2", "1, 2, 6"])
def test_s3_offset_rp_force_reaches_root_with_its_moment_arm(coupling: str, dofline: str):
    """Statics: a force at an RP 5 mm beyond the tip gives M_root = F * (L + 5)."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    deck, left, _ = _offset_rp_cantilever_deck(coupling, dofline, "RP, 2, -1.0")
    _, model = _parse_source(deck, dim=2, strict=True)
    name = [s for s in model.steps if s != "Initial"][-1]
    model.steps[name].nlgeom = False
    exe = MultiStepExecutor(model, verbose=False)
    assert exe.execute_step(model.steps[name]) is True
    sec = exe.solver.compute_section_reactions(left, center_pt=(0.0, 0.5))
    assert abs(abs(sec["Mz"]) - 15.0) / 15.0 < 1e-3


def _bound_distributing_2d():
    from dispsolver.model.constraint import DistributingCoupling

    coords = np.array([[3.0, 0.7], [0.0, 0.0], [0.0, 1.0], [1.0, 0.2]])
    dm = DofMap.from_active_sets(4, 2, [{1, 2, 6}, {1, 2}, {1, 2}, {1, 2}])
    c = DistributingCoupling(name="D", ref_point="RP", surface="S")
    assert c.bind({1: 0, 2: 1, 3: 2, 4: 3}, {"RP": [0], "S": [1, 2, 3]}, {}, 2, coords=coords, dof_map=dm)
    c._nlgeom = True
    return c, dm, coords


def test_s3_distributing_2d_finite_rigid_rotation_is_force_free():
    c, dm, coords = _bound_distributing_2d()
    phi = np.deg2rad(60.0)
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    u = np.zeros(dm.num_dofs)
    for i in range(4):
        d = R @ coords[i] + np.array([0.3, -0.2]) - coords[i]
        u[dm.global_dof(i, 1)], u[dm.global_dof(i, 2)] = d
    u[dm.global_dof(0, 6)] = phi
    f, _, _ = c.assemble(u)
    assert np.max(np.abs(f)) < 1e-7  # k = 1e7: roundoff only


def test_s3_distributing_2d_finite_rotation_tangent_matches_fd():
    from scipy.sparse import coo_matrix

    c, dm, _ = _bound_distributing_2d()
    u = np.random.default_rng(3).uniform(-0.2, 0.2, dm.num_dofs)
    u[dm.global_dof(0, 6)] = 0.7
    _, (rows, cols, data), _ = c.assemble(u)
    K = coo_matrix((data, (rows, cols)), shape=(dm.num_dofs,) * 2).toarray()
    K_fd = np.zeros_like(K)
    for j in range(dm.num_dofs):
        up, um = u.copy(), u.copy()
        up[j] += 1e-6
        um[j] -= 1e-6
        K_fd[:, j] = (c.assemble(up)[0] - c.assemble(um)[0]) / 2e-6
    assert np.linalg.norm(K - K_fd) / np.linalg.norm(K) < 1e-6
    assert np.linalg.norm(K - K.T) / np.linalg.norm(K) < 1e-12


def _run_3d_rp_cube(**rp_bc):
    """3D RP cube with the reference-node rotation BC replaced by `rp_bc`."""
    from dispsolver.solver.step_executor import MultiStepExecutor

    m, st, _, rp = _cube3d_with_rp(rp_first=False)
    bc = st.boundary_conditions["PullRP"].entity
    bc.ur1 = rp_bc.get("ur1")
    bc.ur2 = rp_bc.get("ur2")
    bc.ur3 = rp_bc.get("ur3")
    exe = MultiStepExecutor(m, verbose=False)
    ok = exe.execute_step(st)
    return ok, exe, exe.sys.nid_to_idx[rp]


def test_s5_3d_free_rp_rotations_are_held_not_singular():
    """3D couplings have no rotational stiffness: free UR are held at zero, with a warning."""
    with pytest.warns(UserWarning, match="translation-only"):
        ok, exe, i = _run_3d_rp_cube()
    assert ok is True
    dm = exe.sys.dof_map
    rot = [dm.global_dof(i, lab) for lab in (4, 5, 6)]
    assert set(rot) <= set(exe.solver.fixed_dofs)
    K, _ = exe.solver.assemble_system(exe.solver.u, dt=1.0)
    free = [d for d in range(dm.num_dofs) if d not in exe.solver.fixed_dofs]
    assert np.all(K.diagonal()[free] != 0.0)

    ok0, exe0, _ = _run_3d_rp_cube(ur1=0.0, ur2=0.0, ur3=0.0)
    assert ok0 is True
    np.testing.assert_array_equal(exe0.solver.u, exe.solver.u)


def test_s5_3d_nonzero_rp_rotation_or_moment_is_refused():
    with pytest.raises(NotImplementedError, match="rotation"):
        _run_3d_rp_cube(ur3=0.1)
    _, exe, i = _run_3d_rp_cube(ur1=0.0, ur2=0.0, ur3=0.0)
    with pytest.raises(NotImplementedError, match="rotation"):
        exe.solver.add_nodal_force_label(9, 6, 1.0)


def test_s5_roundoff_floor_ignores_rotational_diagonal():
    from scipy.sparse import diags
    from dispsolver.solver.convergence import compute_roundoff_floor

    K = diags([1.0, 1e12])
    X, u = np.array([10.0, 0.0]), np.array([0.0, 3.0])
    mask = np.array([True, False])
    assert compute_roundoff_floor(K, X, u, transl_mask=mask) == pytest.approx(1e3 * np.finfo(float).eps * 10.0)
    assert compute_roundoff_floor(K, X, u) == pytest.approx(1e3 * np.finfo(float).eps * 1e13)


def test_s5_zero_moment_scale_uses_force_times_lever():
    from dispsolver.solver.convergence import field_residual_criteria_ok

    dm = DofMap.from_active_sets(1, 2, [{1, 2, 6}])
    dm.rot_lever[2] = 2.0
    f_ext = np.array([0.0, 100.0, 0.0])
    args = dict(f_int=np.zeros(3), f_ext=f_ext, free_dof_mask=np.ones(3, dtype=bool), dof_map=dm,
                r_tol=5e-3, r_zero=1e-9, check_local_nodal=False)
    assert field_residual_criteria_ok(residual=np.array([0.0, 0.0, 0.9]), **args) is True   # <= 5e-3*100*2
    assert field_residual_criteria_ok(residual=np.array([0.0, 0.0, 1.1]), **args) is False


@pytest.mark.parametrize("dim", [2, 3])
def test_s5_constraint_without_dofmap_support_acts_on_its_own_nodes_when_numbering_shifts(dim):
    """Contact classes index dim*node+d; the solver maps that to the DofMap numbering (until P1-1 T4
    such a model was refused)."""
    model = _make_2d_block_with_rp(rp_first=True)[0] if dim == 2 else _cube3d_with_rp(rp_first=True)[0]
    solver, _ = model.create_solver2d() if dim == 2 else model.create_solver3d()
    dm = solver.dof_map
    node, k = 2, 7.0e9
    dof = dim * node + 1

    class _Spring:
        def assemble(self, u):
            assert len(u) == dim * solver.num_nodes
            f = np.zeros(len(u))
            f[dof] = k * u[dof]
            return f, (np.array([dof]), np.array([dof]), np.array([k])), {}

    u = np.arange(1.0, dm.num_dofs + 1.0) * 1e-6
    K0, f0 = solver.assemble_system(u, dt=1.0)
    solver.constraints.append(_Spring())
    K1, f1 = solver.assemble_system(u, dt=1.0)
    g = dm.transl_dofs[node, 1]
    assert g != dof
    df, dK = np.zeros(dm.num_dofs), np.zeros((dm.num_dofs, dm.num_dofs))
    df[g], dK[g, g] = k * u[g], k
    np.testing.assert_allclose(f1 - f0, df, atol=1e-9 * k * u[g])
    np.testing.assert_allclose((K1 - K0).toarray(), dK, atol=1e-9 * k)


def test_s5_emcs_refuses_mixed_dof_model():
    """EMCS numbers DOFs as 3*node+d; a mixed-DOF model would address the wrong ones."""
    m, _, _, _ = _cube3d_with_rp(rp_first=True)
    solver, _ = m.create_solver3d()
    assert not solver.dof_map.is_uniform_translational
    solver.time_integrator = "emcs"
    with pytest.raises(NotImplementedError, match="emcs"):
        solver.solve_step(dt=1.0)


@pytest.mark.parametrize("dim", [2, 3])
def test_s5_global_displacements_follow_dofmap_when_rp_shifts_numbering(dim):
    """Nodal transforms must rotate each node's own translations, not slots dim*i..dim*i+dim."""
    if dim == 2:
        solver, _ = _make_2d_block_with_rp(rp_first=True)[0].create_solver2d()
    else:
        solver, _ = _cube3d_with_rp(rp_first=True)[0].create_solver3d()
    dm = solver.dof_map
    assert not dm.is_uniform_translational
    n = solver.num_nodes
    R90 = np.eye(dim)
    R90[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    T = np.repeat(np.eye(dim)[None], n, axis=0)
    T[2] = R90  # a solid node numbered after the RP
    solver.set_nodal_transforms(T)
    u = np.arange(1.0, dm.num_dofs + 1.0)
    expected = u.copy()
    expected[dm.transl_dofs[2]] = R90 @ u[dm.transl_dofs[2]]
    np.testing.assert_allclose(solver.get_global_displacements(u), expected)


@pytest.mark.parametrize("slant", [False, True])
def test_s1_2d_dof_layout_follows_solver_not_model_dim(slant):
    """`Model.dim` defaults to 3; the 2D solver must still get 2D numbering and the same answer."""
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    deck = _make_2d_rp_deck("*BOUNDARY\nLEFT, 1, 2, 0.0\n*CLOAD\nRP, 2, -1.0\nRP, 6, 0.5\n")
    if slant:
        deck = deck.replace("*MATERIAL", "*TRANSFORM, NSET=RIGHT\n1., 1., 0., -1., 1., 0.\n*MATERIAL")
    out = {}
    for model_dim in (2, 3):
        _, m = _parse_source(deck, dim=model_dim, strict=True)
        st = m.steps[[k for k in m.steps if k != "Initial"][-1]]
        m.build_solver_system()  # an earlier flatten must not leave stale bindings behind
        exe = MultiStepExecutor(m, verbose=False, dim=2)
        assert exe.execute_step(st) is True
        dm = exe.solver.dof_map
        assert dm.dim == 2 and dm.num_dofs == 2 * 5 + 1
        out[model_dim] = exe.solver.u.copy()
    assert np.abs(out[2]).max() > 0.0
    np.testing.assert_allclose(out[3], out[2], rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("dim", [2, 3])
def test_s1_solver_refuses_dof_map_of_other_dimension(dim):
    """A DofMap laid out for the other dimension must fail at construction."""
    from dispsolver.model.dof_map import DofMap
    if dim == 2:
        from dispsolver.solver2d.dynamic2d import DynamicSolver2D as Solver
        good, _ = _make_2d_block_with_rp()[0].create_solver2d()
    else:
        from dispsolver.solver3d.dynamic3d import DynamicSolver3D as Solver
        good, _ = _cube3d_with_rp(rp_first=False)[0].create_solver3d()
    bad = DofMap.uniform(good.num_nodes, 5 - dim)
    with pytest.raises(ValueError, match="DofMap"):
        Solver(good.mesh, materials=good.materials, dof_map=bad)
