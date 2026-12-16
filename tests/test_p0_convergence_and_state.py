"""Verification tests for P0-1 (2D/3D convergence criteria & hybrid warnings)
and P0-2 (ContactCatalog 9-class capture_state/restore_state contract).
"""

from __future__ import annotations

import pickle
import warnings
import numpy as np
from scipy.sparse import issparse

from dispsolver.mesh2d.mesh2d import Mesh2D
from dispsolver.model.contact_catalog import catalog_class_paths, verify_state_contract
from dispsolver.model.control import SolutionControl
from dispsolver.model.element_catalog import ElementCatalog
from dispsolver.solver.convergence import local_nodal_residual_ok
from dispsolver.solver2d.dynamic2d import DynamicSolver2D


def _assert_state_equal(a, b) -> None:
    """Recursively compare captured state dicts/arrays bit-for-bit."""
    assert type(a) is type(b), f"Type mismatch: {type(a)} vs {type(b)}"
    if isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif issparse(a):
        assert a.shape == b.shape
        for part in ("data", "indices", "indptr"):
            assert np.array_equal(getattr(a, part), getattr(b, part))
    elif isinstance(a, dict):
        assert set(a.keys()) == set(b.keys())
        for k in a:
            _assert_state_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for va, vb in zip(a, b):
            _assert_state_equal(va, vb)
    else:
        assert a == b


def test_element_catalog_hybrid_no_spurious_warning():
    """Hybrid elements (CPE4H/CPE4IH/C3D8H/C3D8IH) must not emit non-hybrid warnings at nu > 0.48."""
    for et, dim in [("CPE4H", 2), ("CPE4IH", 2), ("C3D8H", 3), ("C3D8IH", 3)]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ElementCatalog.resolve(et, dim, nlgeom=True, nu=0.499)
        non_hybrid_msgs = [str(w.message) for w in caught if "non-hybrid" in str(w.message)]
        assert not non_hybrid_msgs, f"{et} emitted spurious warning: {non_hybrid_msgs}"

    for et, dim in [("CPE4R", 2), ("C3D8R", 3)]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ElementCatalog.resolve(et, dim, nlgeom=True, nu=0.499)
        non_hybrid_msgs = [str(w.message) for w in caught if "non-hybrid" in str(w.message)]
        assert len(non_hybrid_msgs) == 1, f"Expected non-hybrid warning for {et}, got {non_hybrid_msgs}"


def test_local_nodal_scaling_stiffness_contrast_and_frame_invariance():
    """Local nodal Euclidean scaling catches soft-layer residuals and is frame-invariant."""
    # 2 nodes in 2D: node 0 stiff (4000 N), node 1 soft (0.04 N -> 1e5 stiffness contrast)
    f_node_mag = np.array([4000.0, 0.04], dtype=np.float64)
    f_ext = np.zeros(4, dtype=np.float64)
    free_mask = np.ones(4, dtype=bool)
    # Soft node residual 0.01 N is tiny globally (0.01/4000 = 2.5e-6) but huge locally (0.01/0.04 = 25%)
    residual_bad = np.array([0.0, 0.0, 0.0, 0.01], dtype=np.float64)
    residual_good = np.array([0.0, 0.0, 0.0, 1e-5], dtype=np.float64)

    assert local_nodal_residual_ok(residual_bad, f_node_mag, f_ext, free_mask, dim=2, r_tol=5e-3, r_zero=1e-12) is False
    assert local_nodal_residual_ok(residual_good, f_node_mag, f_ext, free_mask, dim=2, r_tol=5e-3, r_zero=1e-12) is True

    # Frame invariance under 37 deg rotation
    theta = np.deg2rad(37.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float64)
    r_bad_rot = np.concatenate([R @ residual_bad[:2], R @ residual_bad[2:]])
    r_good_rot = np.concatenate([R @ residual_good[:2], R @ residual_good[2:]])
    assert local_nodal_residual_ok(r_bad_rot, f_node_mag, f_ext, free_mask, dim=2, r_tol=5e-3, r_zero=1e-12) is False
    assert local_nodal_residual_ok(r_good_rot, f_node_mag, f_ext, free_mask, dim=2, r_tol=5e-3, r_zero=1e-12) is True

    # Two-layer 1e5 stiffness contrast 2D solve: stiff bottom (pid=0) + soft top (pid=1)
    mesh = Mesh2D()
    mesh.add_node(1, 0.0, 0.0)
    mesh.add_node(2, 1.0, 0.0)
    mesh.add_node(3, 0.0, 0.5)
    mesh.add_node(4, 1.0, 0.5)
    mesh.add_node(5, 0.0, 1.0)
    mesh.add_node(6, 1.0, 1.0)
    mesh.add_element(1, [1, 2, 4, 3], pid=0, elem_type="CPE4")
    mesh.add_element(2, [3, 4, 6, 5], pid=1, elem_type="CPE4")
    mats = {
        0: {"E": 4000.0, "nu": 0.3},
        1: {"E": 0.04, "nu": 0.3},
    }
    solver = DynamicSolver2D(mesh, materials=mats, nlgeom=True)
    solver.fix_dof(1, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    solver.fix_dof(2, 1, 0.0)
    solver.fix_dof(5, 0, 0.05)
    solver.fix_dof(6, 0, 0.05)
    ok, _iters = solver.solve_step(dt=1.0, max_iters=25)
    assert ok
    assert solver.last_accept is not None
    assert solver.last_accept["r_norm"] < 1e-8


def test_dynamic2d_honors_solution_control_and_strict_residual():
    """DynamicSolver2D checks SolutionControl STRICT/MODERATE/RELAXED and blocks loose residuals."""
    mesh = Mesh2D()
    mesh.add_node(1, 0.0, 0.0)
    mesh.add_node(2, 1.0, 0.0)
    mesh.add_node(3, 1.0, 1.0)
    mesh.add_node(4, 0.0, 1.0)
    mesh.add_element(1, [1, 2, 3, 4], elem_type="CPE4")

    solver = DynamicSolver2D(mesh, materials={"E": 1000.0, "nu": 0.3}, nlgeom=True)
    solver.solution_controls = SolutionControl(R_n=1e-6, C_n=0.01, convergenceCheck="STRICT")
    solver.fix_dof(1, 0, 0.0)
    solver.fix_dof(1, 1, 0.0)
    solver.fix_dof(2, 1, 0.0)
    solver.fix_dof(3, 1, 0.25)
    solver.fix_dof(4, 1, 0.25)
    ok, iters = solver.solve_step(dt=1.0, max_iters=25)
    assert ok
    assert iters >= 2
    assert solver.last_accept is not None
    assert solver.last_accept["r_norm"] < 1e-4


def test_contact_catalog_classes_state_contract_and_roundtrip():
    """Every ContactCatalog class passes verify_state_contract and a pickle roundtrip."""
    from dispsolver.constraint.dual_mortar_contact import DualMortarContactConstraint2D
    from dispsolver.constraint.finite_sliding_mortar2d import FiniteSlidingMortar2D
    from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
    from dispsolver.constraint.surface_contact2d_deformable import DeformableSurfaceContactConstraint2D
    from dispsolver.constraint3d.dual_mortar_clipping3d import DualMortarClippedContactConstraint3D
    from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
    from dispsolver.constraint3d.nitsche_contact3d import NitscheContactConstraint3D
    from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
    from dispsolver.constraint3d.surface_contact3d_deformable import DeformableSurfaceContactConstraint3D
    from dispsolver.contact.general_contact3d import GeneralContact3D

    assert verify_state_contract() == []

    # Minimal 2D coords/map
    c2 = np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    m2 = {1: 0, 2: 1, 3: 2, 4: 3}

    # Minimal 3D coords/map (8 nodes: bottom quad [1..4] at z=0, top quad [5..8] at z=0.1)
    c3 = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.1], [1.0, 0.0, 0.1], [1.0, 1.0, 0.1], [0.0, 1.0, 0.1],
    ], dtype=np.float64)
    m3 = {i + 1: i for i in range(8)}
    s_face = (5, 6, 7, 8)
    m_face = (1, 2, 3, 4)

    instances = [
        DualMortarContactConstraint2D([(1, 2)], [(3, 4)], m2, c2, augmented_lagrange=True),
        FiniteSlidingMortar2D([(1, 2)], [(4, 3)], m2, c2, augmented_lagrange=True, friction_coefficient=0.2),
        SurfaceContactConstraint2D([1, 2], np.array([0.0, 0.0]), np.array([0.0, 1.0]), m2, c2, augmented_lagrange=True),
        DeformableSurfaceContactConstraint2D([1, 2], [(3, 4)], m2, c2, friction_coefficient=0.2),
        DualMortarClippedContactConstraint3D([s_face], [m_face], m3, c3, augmented_lagrange=True),
        FiniteSlidingDualMortar3D([s_face], [m_face], m3, c3, augmented_lagrange=True, opposing_normal_threshold=1.0),
        NitscheContactConstraint3D([s_face], [m_face], m3, c3, consistency=False, sliding="FINITE"),
        SurfaceContactConstraint3D([5, 6], np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), m3, c3, augmented_lagrange=True),
        DeformableSurfaceContactConstraint3D([5, 6], [m_face], m3, c3, augmented_lagrange=True),
        GeneralContact3D(faces=[s_face, m_face], coords=c3, nid_to_idx=m3),
    ]

    assert {f"{type(c).__module__}.{type(c).__name__}" for c in instances} == set(catalog_class_paths())
    for obj in instances:
        # Mutate representative state before snapshot
        obj.frozen_active_nodes = {1, 2}
        if hasattr(obj, "_lam") and isinstance(obj._lam, dict) and obj._lam:
            first_k = next(iter(obj._lam))
            obj._lam[first_k] = 123.456
        if hasattr(obj, "_anchors") and isinstance(obj._anchors, dict):
            obj._anchors[(0, 1, 0)] = (0.25, -0.5)
        if hasattr(obj, "_elastic_slip") and isinstance(obj._elastic_slip, dict) and obj._elastic_slip:
            first_k = next(iter(obj._elastic_slip))
            obj._elastic_slip[first_k] = 0.07

        snap = obj.capture_state()
        blob = pickle.loads(pickle.dumps(snap, protocol=4))

        # Corrupt state after snapshot
        obj.frozen_active_nodes = None
        if hasattr(obj, "_lam") and isinstance(obj._lam, dict):
            for k in obj._lam:
                obj._lam[k] = -999.0
        if hasattr(obj, "_anchors") and isinstance(obj._anchors, dict):
            obj._anchors.clear()
        if hasattr(obj, "_elastic_slip") and isinstance(obj._elastic_slip, dict):
            for k in obj._elastic_slip:
                obj._elastic_slip[k] = -888.0

        obj.restore_state(blob)
        restored = obj.capture_state()
        _assert_state_equal(restored, snap)


if __name__ == "__main__":
    test_element_catalog_hybrid_no_spurious_warning()
    test_local_nodal_scaling_stiffness_contrast_and_frame_invariance()
    test_dynamic2d_honors_solution_control_and_strict_residual()
    test_contact_catalog_classes_state_contract_and_roundtrip()
    print("All P0 convergence & contact state contract checks passed.")
