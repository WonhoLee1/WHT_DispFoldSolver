"""RED tests for A5: Direct GeneralContact3D(..., friction_coefficient=mu) on all-quad4
faces without a law must assemble Coulomb friction identically to the Python path.

Root cause before fix:
- `GeneralContact3D.assemble` dispatches to `assemble_general_contact_quad4_numba`
  whenever `use_numba and _all_quad4 and law is None`.
- `assemble_general_contact_quad4_numba` never receives `self._anchors`; it computes
  tangential slip from `(x_qp - proj_pt)` where `proj_pt` is the orthogonal projection
  onto the master quad, which is parallel to `nb`, yielding `s_t == 0` and zero friction.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from dispsolver.constraint3d.pressure_overclosure import HardLaw
from dispsolver.contact.general_contact3d import GeneralContact3D
from dispsolver.model import Model, Part

K = 1000.0
MU = 0.3
DEPTH = 0.01
SHIFT_X = 0.3

# Two-block flat contact setup:
# Slave quad [0, 1]^2 at z = 0 with outward normal -z: (1, 4, 3, 2)
# Master quad [-2, 4]^2 at z = 0 with outward normal +z: (5, 6, 7, 8)
NODES_QUAD = {
    1: (0.0, 0.0, 0.0),
    2: (1.0, 0.0, 0.0),
    3: (1.0, 1.0, 0.0),
    4: (0.0, 1.0, 0.0),
    5: (-2.0, -2.0, 0.0),
    6: (4.0, -2.0, 0.0),
    7: (4.0, 4.0, 0.0),
    8: (-2.0, 4.0, 0.0),
}
SLAVE_NIDS = [1, 2, 3, 4]
SLAVE_QUAD = (1, 4, 3, 2)
MASTER_QUAD = (5, 6, 7, 8)


def _make_quad_gc(*, law=None, use_numba: bool = True, mu: float = MU, kt_ratio: float = 1.0):
    nid_to_idx = {n: i for i, n in enumerate(NODES_QUAD)}
    coords = np.array(list(NODES_QUAD.values()), dtype=np.float64)
    gc = GeneralContact3D(
        [SLAVE_QUAD, MASTER_QUAD],
        coords,
        nid_to_idx,
        gamma=K,
        law=law,
        friction_coefficient=mu,
        tangential_stiffness_ratio=kt_ratio,
    )
    gc.use_numba = use_numba
    return gc


def _eval(gc: GeneralContact3D, u: np.ndarray):
    u_flat = np.asarray(u, dtype=np.float64).ravel()
    gc.reproject_deformed(u_flat)
    f_c, (rows, cols, data), stats = gc.assemble(u_flat)
    K_c = csr_matrix((data, (rows, cols)), shape=(len(u_flat), len(u_flat)))
    return f_c, K_c, stats


def test_direct_general_contact_quad4_full_slip_coulomb_limit():
    """Direct GeneralContact3D(friction_coefficient=mu) all-quad4 reaches |F_t| = mu * F_n in full slip."""
    gc = _make_quad_gc(law=None, use_numba=True)
    assert gc._all_quad4 is True
    assert gc.law is None

    u = np.zeros((8, 3), dtype=np.float64)
    u[:4] = [0.0, 0.0, -DEPTH]

    # Step 1: initial landing has no prior anchor -> zero shear, normal force = K * DEPTH * Area = 10.0
    f_init, _, stats_init = _eval(gc, u)
    f_phys_init = -f_init.reshape(-1, 3)[:4].sum(axis=0)
    assert f_phys_init[2] == pytest.approx(K * DEPTH * 1.0, rel=1e-9)
    assert stats_init["total_normal_force"] == pytest.approx(K * DEPTH * 1.0, rel=1e-9)
    np.testing.assert_allclose(f_phys_init[:2], 0.0, atol=1e-12)

    gc.commit_friction_state(u.ravel())

    # Step 2: tangential slide well past s_crit = mu * DEPTH = 0.003 -> full slip
    u_slide = u.copy()
    u_slide[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_slide, _, stats_slide = _eval(gc, u_slide)
    f_phys_slide = -f_slide.reshape(-1, 3)[:4].sum(axis=0)

    expected_fn = K * DEPTH * 1.0
    expected_ft = MU * expected_fn
    assert f_phys_slide[2] == pytest.approx(expected_fn, rel=1e-9)
    assert stats_slide["total_normal_force"] == pytest.approx(expected_fn, rel=1e-9)
    # Physical friction force on slave opposes +x slide -> Fx = -mu * Fn
    assert f_phys_slide[0] == pytest.approx(-expected_ft, rel=1e-9)
    assert abs(f_phys_slide[1]) < 1e-12

    out = gc.nodal_output(u_slide.ravel())
    slave_mask = np.isin(out.node_ids, SLAVE_NIDS)
    np.testing.assert_allclose(out.pressure[slave_mask], expected_fn, rtol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(out.shear[slave_mask], axis=1), expected_ft, rtol=1e-9)
    assert out.sliding[slave_mask].all()


def test_direct_general_contact_quad4_stick_and_fd_tangent():
    """Direct all-quad4 Numba path matches analytical stick traction and central FD tangent."""
    gc = _make_quad_gc(law=None, use_numba=True, kt_ratio=1.0)
    u = np.zeros((8, 3), dtype=np.float64)
    u[:4] = [0.0, 0.0, -DEPTH]
    _eval(gc, u)
    gc.commit_friction_state(u.ravel())

    # Elastic stick: dx = 0.5 * s_crit = 0.5 * 0.003 = 0.0015
    s_stick = 0.5 * MU * DEPTH
    u_stick = u.copy()
    u_stick[:4] = [s_stick, 0.0, -DEPTH]
    f_stick, K_stick, _ = _eval(gc, u_stick)
    f_phys = -f_stick.reshape(-1, 3)[:4].sum(axis=0)
    expected_ft_stick = K * s_stick * 1.0  # k_t * dx * Area
    assert f_phys[0] == pytest.approx(-expected_ft_stick, rel=1e-9)
    assert f_phys[2] == pytest.approx(K * DEPTH, rel=1e-9)

    out_stick = gc.nodal_output(u_stick.ravel())
    assert not out_stick.sliding.any()

    # FD tangent check on slave DOFs in stick:
    # - Normal-normal block matches FD to machine precision (rel_err < 1e-6).
    # - Uniform tangential translation (dA == 0, N_a fixed) on slave tangential DOFs matches FD (< 1e-6);
    #   note GeneralContact3D (Python and Numba) intentionally omits slave d(dA)/du and master dN_b/du terms.
    u_flat = u_stick.ravel()
    eps = 1e-7
    slave_n_dofs = [3 * i + 2 for i in range(4)]
    slave_tan_dofs = [3 * i + d for i in range(4) for d in (0, 1)]
    K_fd_n = np.zeros((len(u_flat), len(u_flat)), dtype=np.float64)
    for j in slave_n_dofs:
        up, um = u_flat.copy(), u_flat.copy()
        up[j] += eps
        um[j] -= eps
        fp, _, _ = _eval(gc, up)
        fm, _, _ = _eval(gc, um)
        K_fd_n[:, j] = (fp - fm) / (2.0 * eps)
    K_n_sub = K_stick.toarray()[np.ix_(slave_n_dofs, slave_n_dofs)]
    K_n_ref = K_fd_n[np.ix_(slave_n_dofs, slave_n_dofs)]
    assert float(np.linalg.norm(K_n_sub - K_n_ref) / max(np.linalg.norm(K_n_ref), 1e-30)) < 1e-6

    for dir_vec in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        v = np.zeros_like(u_stick)
        v[:4] = dir_vec
        vf = v.ravel()
        fp, _, _ = _eval(gc, u_flat + eps * vf)
        fm, _, _ = _eval(gc, u_flat - eps * vf)
        fd_tan = ((fp - fm) / (2.0 * eps))[slave_tan_dofs]
        tan_tan = (K_stick @ vf)[slave_tan_dofs]
        assert float(np.linalg.norm(tan_tan - fd_tan) / max(np.linalg.norm(fd_tan), 1e-30)) < 1e-6

    # FD tangent check in oblique slip: normal-normal slave block & uniform tangential translations
    # (omits slave d(dA)/du and off-diagonal mu * dp/dh * shat x n by design, matching Python path)
    u_slip = u.copy()
    u_slip[:4] = [0.06, 0.08, -DEPTH]
    _, K_slip, _ = _eval(gc, u_slip)
    u_slip_flat = u_slip.ravel()
    K_fd_slip_n = np.zeros((len(u_slip_flat), len(u_slip_flat)), dtype=np.float64)
    for j in slave_n_dofs:
        up, um = u_slip_flat.copy(), u_slip_flat.copy()
        up[j] += eps
        um[j] -= eps
        fp, _, _ = _eval(gc, up)
        fm, _, _ = _eval(gc, um)
        K_fd_slip_n[:, j] = (fp - fm) / (2.0 * eps)
    K_sn_sub = K_slip.toarray()[np.ix_(slave_n_dofs, slave_n_dofs)]
    K_sn_ref = K_fd_slip_n[np.ix_(slave_n_dofs, slave_n_dofs)]
    assert float(np.linalg.norm(K_sn_sub - K_sn_ref) / max(np.linalg.norm(K_sn_ref), 1e-30)) < 1e-6

    for dir_vec in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        v = np.zeros_like(u_slip)
        v[:4] = dir_vec
        vf = v.ravel()
        fp, _, _ = _eval(gc, u_slip_flat + eps * vf)
        fm, _, _ = _eval(gc, u_slip_flat - eps * vf)
        fd_tan = ((fp - fm) / (2.0 * eps))[slave_tan_dofs]
        tan_tan = (K_slip @ vf)[slave_tan_dofs]
        assert float(np.linalg.norm(tan_tan - fd_tan) / max(np.linalg.norm(fd_tan), 1e-30)) < 1e-6


@pytest.mark.parametrize("slide_xy", [(0.001, 0.0005), (0.06, 0.08)])
def test_direct_general_contact_quad4_numba_matches_python_and_hard_law(slide_xy):
    """Numba path (law=None, use_numba=True) matches Python fallback and HardLaw(K) bit-for-bit up to FP tol."""
    gc_numba = _make_quad_gc(law=None, use_numba=True)
    gc_python = _make_quad_gc(law=None, use_numba=False)
    gc_hard = _make_quad_gc(law=HardLaw(K), use_numba=True)

    u0 = np.zeros((8, 3), dtype=np.float64)
    u0[:4] = [0.0, 0.0, -DEPTH]
    for gc in (gc_numba, gc_python, gc_hard):
        _eval(gc, u0)
        gc.commit_friction_state(u0.ravel())

    u1 = u0.copy()
    u1[:4] = [slide_xy[0], slide_xy[1], -DEPTH]
    f_n, K_n, st_n = _eval(gc_numba, u1)
    f_p, K_p, st_p = _eval(gc_python, u1)
    f_h, K_h, st_h = _eval(gc_hard, u1)

    np.testing.assert_allclose(f_n, f_p, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f_n, f_h, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(K_n.toarray(), K_p.toarray(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(K_n.toarray(), K_h.toarray(), rtol=1e-11, atol=1e-11)
    assert st_n["total_normal_force"] == pytest.approx(st_p["total_normal_force"], rel=1e-12)


def test_direct_general_contact_reopen_zero_shear_numba():
    """After separation and tangential shift while open, re-contact starts with zero shear in Numba path."""
    gc = _make_quad_gc(law=None, use_numba=True)
    u = np.zeros((8, 3), dtype=np.float64)

    u[:4] = [0.0, 0.0, -DEPTH]
    _eval(gc, u)
    gc.commit_friction_state(u.ravel())

    # Open and translate tangentially
    u[:4] = [SHIFT_X, 0.0, 0.5]
    _, _, st_open = _eval(gc, u)
    assert st_open["total_normal_force"] == 0.0
    gc.commit_friction_state(u.ravel())

    # Pure vertical re-contact -> must have zero shear
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_re, _, st_re = _eval(gc, u)
    assert st_re["total_normal_force"] == pytest.approx(K * DEPTH, rel=1e-9)
    f_phys_re = -f_re.reshape(-1, 3)[:4].sum(axis=0)
    np.testing.assert_allclose(f_phys_re[:2], 0.0, atol=1e-12)


def test_scope_tri_only_mixed_and_model_contact_std():
    """Scope check: tri-only direct, mixed quad+tri direct, and Model/ContactStd all yield |Ft| = mu * Fn."""
    nodes_t = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (1.0, 1.0, 0.0),
        4: (0.0, 1.0, 0.0),
        5: (-4.0, -4.0, 0.0),
        6: (10.0, -4.0, 0.0),
        7: (-4.0, 10.0, 0.0),
    }
    idx_t = {n: i for i, n in enumerate(nodes_t)}
    X_t = np.array(list(nodes_t.values()), dtype=np.float64)

    for faces in ([(1, 4, 3), (1, 3, 2), (5, 6, 7)], [(1, 4, 3, 2), (5, 6, 7)]):
        gc = GeneralContact3D(faces, X_t, idx_t, gamma=K, friction_coefficient=MU)
        assert gc._all_quad4 is False
        u = np.zeros((7, 3), dtype=np.float64)
        u[:4] = [0.0, 0.0, -DEPTH]
        _eval(gc, u)
        gc.commit_friction_state(u.ravel())
        u[:4] = [SHIFT_X, 0.0, -DEPTH]
        f_c, _, _ = _eval(gc, u)
        f_phys = -f_c.reshape(-1, 3)[:4].sum(axis=0)
        assert f_phys[2] == pytest.approx(K * DEPTH, rel=1e-9)
        assert f_phys[0] == pytest.approx(-MU * K * DEPTH, rel=1e-9)

    # Model / ContactStd path
    model = Model("A5Scope", dim=3)
    part = Part("B", dim=3)
    model.add_part(part)
    mat = model.Material("MAT")
    mat.Elastic(table=((1000.0, 0.0),))
    pts_top = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    pts_bot = [(-2, -2, -1), (4, -2, -1), (4, 4, -1), (-2, 4, -1), (-2, -2, 0), (4, -2, 0), (4, 4, 0), (-2, 4, 0)]
    for i, c in enumerate(pts_top + pts_bot, start=1):
        part.Node(i, *c)
    part.Element(1, "C3D8", [1, 2, 3, 4, 5, 6, 7, 8])
    part.Element(2, "C3D8", [9, 10, 11, 12, 13, 14, 15, 16])
    part.Set("ALL", elements=[1, 2])
    model.HomogeneousSolidSection("SEC", material="MAT")
    part.SectionAssignment("ALL", "SEC")
    model.root_assembly.Instance("B-1", part)
    prop = model.ContactProperty("FRIC")
    prop.NormalBehavior(pressureOverclosure="LINEAR", table=((K, 0.0),))
    prop.TangentialBehavior(table=((MU,),))
    cs = model.ContactStd("GC", interactionProperty="FRIC", useAllExterior=True)
    sys3 = model.build_solver_system(solver_dim=3)
    gc_m = cs.build_runtime_constraint(sys3.to_mesh3d(), sys3.nid_to_idx, sys3.coords, model=model, sys=sys3)
    assert gc_m.law is not None
    u_m = np.zeros((16, 3), dtype=np.float64)
    u_m[:8] = [0.0, 0.0, -DEPTH]
    _eval(gc_m, u_m)
    gc_m.commit_friction_state(u_m.ravel())
    u_m[:8] = [SHIFT_X, 0.0, -DEPTH]
    f_cm, _, _ = _eval(gc_m, u_m)
    f_phys_m = -f_cm.reshape(-1, 3)[:8].sum(axis=0)
    assert f_phys_m[2] == pytest.approx(K * DEPTH, rel=1e-9)
    assert f_phys_m[0] == pytest.approx(-MU * K * DEPTH, rel=1e-9)
