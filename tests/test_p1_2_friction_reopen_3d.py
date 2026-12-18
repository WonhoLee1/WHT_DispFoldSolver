"""RED tests for PRD P1-2 sec 8 issue (2): 3D contact friction must not count
tangential motion while separated as slip upon re-contact or first landing.

Expected right now (before fixing issue 2):
- Scenario (a) [contact -> separate & move tangentially -> vertical re-contact]:
  All 4 classes (rigid_plane, deformable_small, deformable_finite, general_contact)
  FAIL because commit_friction_state skips open points (p_i <= 0) without updating
  their anchors to the current open position, leaving stale anchors behind.
- Scenario (b) [initially open -> move tangentially -> vertical first contact]:
  SurfaceContactConstraint3D and DeformableSurfaceContactConstraint3D (SMALL, FINITE)
  FAIL because anchors are pre-populated for all initial pairs even when open;
  GeneralContact3D PASSES because `_anchors` starts empty until active contact.
- Scenario (c) [continuous contact -> tangential slide]:
  Control test -- ALL 4 classes PASS now, reaching Coulomb limit mu * F_n.
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from dispsolver.constraint3d.pressure_overclosure import HardLaw
from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
from dispsolver.constraint3d.surface_contact3d_deformable import DeformableSurfaceContactConstraint3D
from dispsolver.contact.general_contact3d import GeneralContact3D

K = 1000.0
MU = 0.3
DEPTH = 0.01
LIFT = 0.5
SHIFT_X = 0.3

SLAVE_NIDS = [1, 2, 3, 4]
# Outward normal -z on slave quad [0, 1] x [0, 1] at z = z0.
SLAVE_FACE = (1, 4, 3, 2)
# Large master quad [-2, 4] x [-2, 4] at z = 0, outward normal +z.
MASTER_FACE = (5, 6, 7, 8)


def _coords(z0: float = 0.0) -> tuple[dict[int, int], np.ndarray]:
    nodes = {
        1: (0.0, 0.0, z0),
        2: (1.0, 0.0, z0),
        3: (1.0, 1.0, z0),
        4: (0.0, 1.0, z0),
        5: (-2.0, -2.0, 0.0),
        6: (4.0, -2.0, 0.0),
        7: (4.0, 4.0, 0.0),
        8: (-2.0, 4.0, 0.0),
    }
    index = {n: i for i, n in enumerate(nodes)}
    X = np.array(list(nodes.values()), dtype=np.float64)
    return index, X


def _build(kind: str, z0: float = 0.0):
    index, X = _coords(z0=z0)
    inside = {MASTER_FACE: np.array([1.0, 1.0, -1.0], dtype=np.float64)}
    if kind == "rigid_plane":
        return SurfaceContactConstraint3D(
            SLAVE_NIDS,
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            index,
            X,
            penalty_stiffness=K,
            strain_free_adjust=False,
            friction_coefficient=MU,
        )
    if kind == "deformable_small":
        return DeformableSurfaceContactConstraint3D(
            SLAVE_NIDS,
            [MASTER_FACE],
            index,
            X,
            penalty_stiffness=K,
            master_interior=inside,
            sliding="SMALL",
            friction_coefficient=MU,
        )
    if kind == "deformable_finite":
        return DeformableSurfaceContactConstraint3D(
            SLAVE_NIDS,
            [MASTER_FACE],
            index,
            X,
            penalty_stiffness=K,
            master_interior=inside,
            sliding="FINITE",
            friction_coefficient=MU,
        )
    if kind == "general_contact":
        # law=HardLaw(K) matches ContactStd.build_runtime_constraint and uses the
        # anchor-based Python path instead of the unanchored Numba law=None path.
        return GeneralContact3D(
            [SLAVE_FACE, MASTER_FACE],
            X,
            index,
            gamma=K,
            law=HardLaw(K),
            friction_coefficient=MU,
        )
    raise ValueError(kind)


def _eval_step(c, u: np.ndarray):
    u_flat = u.ravel()
    if hasattr(c, "reproject_deformed"):
        c.reproject_deformed(u_flat)
    return c.assemble(u_flat)


def _commit_step(c, u: np.ndarray):
    u_flat = u.ravel()
    f_c, _, stats = _eval_step(c, u)
    c.commit_friction_state(u_flat)
    return f_c, stats


def _slave_forces(f_c: np.ndarray) -> tuple[float, np.ndarray]:
    f3 = f_c.reshape(-1, 3)[:4]
    # f_int = -F_phys, so physical normal push (+z) on slave is -f_c[:, 2].
    f_n_total = float(-f3[:, 2].sum())
    f_t = f3[:, :2]
    return f_n_total, f_t


def _assert_zero_shear(c, u: np.ndarray, f_c: np.ndarray, stats: dict, kind: str) -> None:
    f_n_total, f_t = _slave_forces(f_c)
    assert stats["total_normal_force"] > 0.0
    assert f_n_total > 0.0
    np.testing.assert_allclose(f_t, 0.0, atol=1e-12)

    out = c.nodal_output(u.ravel())
    slave_mask = np.isin(out.node_ids, SLAVE_NIDS)
    assert slave_mask.sum() == len(SLAVE_NIDS)
    np.testing.assert_allclose(out.shear[slave_mask], 0.0, atol=1e-12)
    if kind != "general_contact":
        assert not out.sliding[slave_mask].any()


KINDS = ["rigid_plane", "deformable_small", "deformable_finite", "general_contact"]


@pytest.mark.parametrize("kind", KINDS)
def test_tangential_motion_while_separated_produces_zero_shear_on_recontact(kind):
    """Scenario (a): contact -> separate & translate tangentially -> pure vertical re-contact => shear == 0."""
    c = _build(kind, z0=0.0)
    u = np.zeros((8, 3), dtype=np.float64)

    # Step 1: establish initial normal contact with zero tangential shift.
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)

    # Step 2: lift completely off master and slide tangentially while separated.
    u[:4] = [SHIFT_X, 0.0, LIFT]
    _, stats_open = _commit_step(c, u)
    assert stats_open["total_normal_force"] == 0.0

    # Step 3: pure vertical re-contact at x = SHIFT_X (zero tangential motion during closure).
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_c, _, stats_re = _eval_step(c, u)
    _assert_zero_shear(c, u, f_c, stats_re, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_tangential_motion_before_first_contact_produces_zero_shear(kind):
    """Scenario (b): start open -> translate tangentially -> pure vertical first contact => shear == 0."""
    c = _build(kind, z0=LIFT)
    u = np.zeros((8, 3), dtype=np.float64)

    # Step 1: translate tangentially while remaining separated at z = +LIFT.
    u[:4] = [SHIFT_X, 0.0, 0.0]
    _, stats_open = _commit_step(c, u)
    assert stats_open["total_normal_force"] == 0.0

    # Step 2: drop vertically to z = -DEPTH (first landing with no tangential motion while closed).
    u[:4] = [SHIFT_X, 0.0, -(LIFT + DEPTH)]
    f_c, _, stats_first = _eval_step(c, u)
    _assert_zero_shear(c, u, f_c, stats_first, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_continuous_contact_tangential_slide_produces_coulomb_friction(kind):
    """Control (c): remaining in closed contact while sliding tangentially yields full Coulomb traction mu * F_n."""
    c = _build(kind, z0=0.0)
    u = np.zeros((8, 3), dtype=np.float64)

    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)

    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_c, _, stats = _eval_step(c, u)
    f_n_total, f_t = _slave_forces(f_c)

    expected_fn = 10.0 if kind == "general_contact" else 40.0
    assert stats["total_normal_force"] == pytest.approx(expected_fn, rel=1e-9)
    assert f_n_total == pytest.approx(expected_fn, rel=1e-9)

    fx_total = float(f_t[:, 0].sum())
    fy_total = float(f_t[:, 1].sum())
    assert abs(fx_total) == pytest.approx(MU * expected_fn, rel=1e-9)
    assert abs(fx_total) > 0.0
    assert abs(fy_total) < 1e-12


def _rot_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _anchor_snapshot(c, kind: str):
    if kind == "rigid_plane":
        return {k: v.copy() for k, v in c._anchor.items()}
    if kind in ("deformable_small", "deformable_finite"):
        return {
            "xi": dict(c._anchor_xi),
            "eta": dict(c._anchor_eta),
            "face": dict(c._anchor_face),
        }
    return dict(c._anchors)


@pytest.mark.parametrize("kind", ["deformable_small", "deformable_finite", "general_contact"])
def test_master_translate_rotate_recontact_and_slide(kind):
    """Master translates & rotates while open -> re-contact has 0 shear -> co-rotation keeps 0 shear -> local slide hits Coulomb limit."""
    c = _build(kind, z0=0.0)
    _, X0 = _coords(z0=0.0)
    u = np.zeros_like(X0)

    # Step 1: initial vertical contact and commit.
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)

    # Step 2: separate while master translates & rotates in 3D and slave shifts in master frame.
    pivot = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    R1 = _rot_z(np.radians(25.0)) @ _rot_x(np.radians(10.0))
    T1 = np.array([0.6, 0.3, 0.25], dtype=np.float64)
    n_rot1 = R1 @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    slave_shift_local = np.array([SHIFT_X, 0.1, 0.0], dtype=np.float64)

    master_pos1 = T1 + pivot + (X0[4:8] - pivot) @ R1.T
    slave_land1 = T1 + pivot + (X0[:4] + slave_shift_local - pivot) @ R1.T
    u[4:8] = master_pos1 - X0[4:8]
    u[:4] = (slave_land1 + LIFT * n_rot1) - X0[:4]
    _, stats_open = _commit_step(c, u)
    assert stats_open["total_normal_force"] == 0.0

    # Step 3: pure normal closure along rotated normal n_rot1 -> shear must be zero.
    u[:4] = (slave_land1 - DEPTH * n_rot1) - X0[:4]
    f_re, _, stats_re = _eval_step(c, u)
    expected_fn = 10.0 if kind == "general_contact" else 40.0
    assert stats_re["total_normal_force"] == pytest.approx(expected_fn, rel=1e-7)
    f_slave_re = -f_re.reshape(-1, 3)[:4].sum(axis=0)  # physical force on slave
    f_re_tan = f_slave_re - float(np.dot(f_slave_re, n_rot1)) * n_rot1
    assert float(np.dot(f_slave_re, n_rot1)) == pytest.approx(expected_fn, rel=1e-7)
    np.testing.assert_allclose(f_re_tan, 0.0, atol=1e-10)
    _commit_step(c, u)

    # Step 4a: co-rotate & translate both master and slave rigidly after landing -> still 0 shear.
    R2 = _rot_z(np.radians(-15.0))
    T2 = np.array([-0.2, 0.4, 0.1], dtype=np.float64)
    n_rot2 = R2 @ n_rot1
    master_pos2 = T2 + (master_pos1 - pivot) @ R2.T + pivot
    slave_pos2 = T2 + ((slave_land1 - DEPTH * n_rot1) - pivot) @ R2.T + pivot
    u[4:8] = master_pos2 - X0[4:8]
    u[:4] = slave_pos2 - X0[:4]
    f_corot, _, _ = _eval_step(c, u)
    f_slave_corot = -f_corot.reshape(-1, 3)[:4].sum(axis=0)
    f_corot_tan = f_slave_corot - float(np.dot(f_slave_corot, n_rot2)) * n_rot2
    np.testing.assert_allclose(f_corot_tan, 0.0, atol=1e-9)

    # Step 4b: slide tangentially along the rotated local x-axis -> Coulomb friction opposes slide.
    t_rot = R2 @ (R1 @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
    s_crit = MU * 10.0 / c.k_t
    delta_slide = 5.0 * s_crit
    u[:4] = (slave_pos2 + delta_slide * t_rot) - X0[:4]
    f_slide, _, stats_slide = _eval_step(c, u)
    assert stats_slide["total_normal_force"] == pytest.approx(expected_fn, rel=1e-7)
    f_slave_slide = -f_slide.reshape(-1, 3)[:4].sum(axis=0)
    f_slide_tan = f_slave_slide - float(np.dot(f_slave_slide, n_rot2)) * n_rot2
    assert float(np.linalg.norm(f_slide_tan)) == pytest.approx(MU * expected_fn, rel=1e-7)
    assert float(np.dot(f_slide_tan, t_rot)) == pytest.approx(-MU * expected_fn, rel=1e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_post_recontact_slide_measured_from_recontact_point(kind):
    """After separation & re-contact, subsequent elastic stick displacement is measured from re-contact point only."""
    c = _build(kind, z0=0.0)
    u = np.zeros((8, 3), dtype=np.float64)

    # Initial contact -> open + tangential shift SHIFT_X -> pure vertical re-contact & commit.
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)
    u[:4] = [SHIFT_X, 0.0, LIFT]
    _commit_step(c, u)
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    _commit_step(c, u)

    # Elastic slide strictly below s_crit (while SHIFT_X is far above s_crit): force must match k_t * delta, NOT mu * Fn.
    s_crit = MU * 10.0 / c.k_t
    delta_elastic = 0.5 * s_crit
    u[:4] = [SHIFT_X + delta_elastic, 0.0, -DEPTH]
    f_el, _, stats_el = _eval_step(c, u)
    expected_fn = 10.0 if kind == "general_contact" else 40.0
    assert stats_el["total_normal_force"] == pytest.approx(expected_fn, rel=1e-9)
    _, f_t_el = _slave_forces(f_el)
    expected_elastic_fx = (1.0 if kind == "general_contact" else 4.0) * c.k_t * delta_elastic
    assert abs(float(f_t_el[:, 0].sum())) == pytest.approx(expected_elastic_fx, rel=1e-7)
    assert abs(float(f_t_el[:, 0].sum())) < 0.75 * MU * expected_fn

    # Exceed s_crit after re-contact -> saturates at Coulomb limit.
    delta_slip = 5.0 * s_crit
    u[:4] = [SHIFT_X + delta_slip, 0.0, -DEPTH]
    f_sl, _, _ = _eval_step(c, u)
    _, f_t_sl = _slave_forces(f_sl)
    assert abs(float(f_t_sl[:, 0].sum())) == pytest.approx(MU * expected_fn, rel=1e-9)


@pytest.mark.parametrize("kind", KINDS)
def test_restore_open_state_pickle_and_recontact(kind):
    """capture_state() in open state survives pickle round-trip, restore_state() erases subsequent anchors, and recontact gives 0 shear."""
    c = _build(kind, z0=0.0)
    u = np.zeros((8, 3), dtype=np.float64)

    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)

    # Open & shift -> commit -> capture & pickle open state.
    u[:4] = [SHIFT_X, 0.0, LIFT]
    _commit_step(c, u)
    open_state = pickle.loads(pickle.dumps(c.capture_state()))

    # Simulate a later accepted closed+slid step creating anchors (cutback/restart counterfactual).
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    _commit_step(c, u)

    # Restore pickled open state, then land vertically at SHIFT_X -> must give zero shear.
    c.restore_state(open_state)
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_re, _, stats_re = _eval_step(c, u)
    _assert_zero_shear(c, u, f_re, stats_re, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_unconverged_trials_do_not_mutate_anchors(kind):
    """reproject_deformed / assemble without commit_friction_state never create, shift, or destroy anchors."""
    # Case 1: Starting open (committed open), trial penetration + tangential motion leave open anchor state empty.
    c_open = _build(kind, z0=LIFT)
    u = np.zeros((8, 3), dtype=np.float64)
    u[:4] = [SHIFT_X, 0.0, 0.0]
    _commit_step(c_open, u)
    snap_open = _anchor_snapshot(c_open, kind)

    for trial_x in [SHIFT_X + 0.05, SHIFT_X + 0.5, SHIFT_X]:
        u[:4] = [trial_x, 0.0, -(LIFT + DEPTH)]
        _eval_step(c_open, u)
        assert _anchor_snapshot(c_open, kind) == snap_open

    u[:4] = [SHIFT_X, 0.0, -(LIFT + DEPTH)]
    f_re, _, stats_re = _eval_step(c_open, u)
    _assert_zero_shear(c_open, u, f_re, stats_re, kind)

    # Case 2: Starting closed (committed), large slip trials must not advance committed anchors.
    c_closed = _build(kind, z0=0.0)
    u = np.zeros((8, 3), dtype=np.float64)
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c_closed, u)
    snap_closed = _anchor_snapshot(c_closed, kind)

    for trial_x in [0.1, 0.8, 1.5]:
        u[:4] = [trial_x, 0.0, -DEPTH]
        _eval_step(c_closed, u)
        snap_after = _anchor_snapshot(c_closed, kind)
        assert snap_after.keys() == snap_closed.keys()
        for k in snap_closed:
            if isinstance(snap_closed[k], np.ndarray):
                np.testing.assert_allclose(snap_after[k], snap_closed[k], atol=0.0)
            else:
                assert snap_after[k] == snap_closed[k]


def test_deformable_finite_lost_pair_clears_anchor_and_resets_on_recontact():
    """FINITE sliding clears anchors when a slave node loses its master pair on convergence, so re-entry starts with 0 shear."""
    index, X = _coords(z0=0.0)
    inside = {MASTER_FACE: np.array([1.0, 1.0, -1.0], dtype=np.float64)}
    c = DeformableSurfaceContactConstraint3D(
        SLAVE_NIDS,
        [MASTER_FACE],
        index,
        X,
        penalty_stiffness=K,
        position_tolerance=1.0,
        master_interior=inside,
        sliding="FINITE",
        friction_coefficient=MU,
    )
    u = np.zeros((8, 3), dtype=np.float64)

    # Step 1: closed contact -> 4 committed anchors.
    u[:4] = [0.0, 0.0, -DEPTH]
    _commit_step(c, u)
    assert len(c._anchor_xi) == 4

    # Step 2: lift far outside position_tolerance (= 1.0) & shift laterally -> commit drops pairs & purges anchors.
    u[:4] = [SHIFT_X, 0.0, 2.5]
    _, stats_lost = _commit_step(c, u)
    assert stats_lost["total_normal_force"] == 0.0
    assert len(c.pairs) == 0
    assert len(c._anchor_xi) == 0
    assert len(c._anchor_eta) == 0
    assert len(c._anchor_face) == 0

    # Step 3: return into tolerance & land vertically at SHIFT_X -> zero shear.
    u[:4] = [SHIFT_X, 0.0, -DEPTH]
    f_re, _, stats_re = _eval_step(c, u)
    _assert_zero_shear(c, u, f_re, stats_re, "deformable_finite")
