"""P1-2 N (t16): cutback / restart path consistency of 3D mortar friction.

Same load path solved as (a) continuous, (b) half increments, (c) forced
cutbacks, (d) mid-restart. (a) vs (d) must match to roundoff. Penalty and AL.
New file only; dispsolver untouched.
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest

from benchmark_element.benchmark_3d_friction import _ironing_deck

BEHAVIORS = ["AUGMENTED LAGRANGE", "PRESSURE-OVERCLOSURE=HARD"]


def _run(path, max_iters=None, restart_write=None):
    from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor

    _, model = _parse_source(path, dim=3, strict=True)
    if max_iters is not None:
        model.steps["DRAG"].max_iters = int(max_iters)
    if restart_write is not None:
        model.steps["DRAG"].restart_write = dict(restart_write)
    ex = MultiStepExecutor(model, verbose=False, dim=3)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for step in model.steps.values():
            ok = ex.execute_step(step, from_parent_checkpoint=True)
            if not ok:
                break
    contact = next(c for c in ex.solver.constraints if isinstance(c, FiniteSlidingDualMortar3D))
    u = ex.solver.u.copy().ravel()
    fvec = np.asarray(contact.assemble(u)[0]).reshape(-1, 3)
    sidx = np.array([contact.nid_to_idx[n] for n in contact._slave_nids])
    fslave = fvec[sidx].sum(axis=0)
    out = contact.nodal_output(u)
    slip = np.asarray(out.slip if hasattr(out, "slip") else out.CSLIP)
    return ex, contact, u, fslave, np.asarray(slip)


def _metrics(path, **kw):
    _, _, u, fslave, slip = _run(path, **kw)
    return u, fslave, slip


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_half_increments_match_continuous(tmp_path, behavior):
    from benchmark_element.benchmark_3d_friction import _ironing_deck as deck
    (tmp_path / "a").mkdir(exist_ok=True); (tmp_path / "b").mkdir(exist_ok=True)
    pa = deck(tmp_path / "a", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.3)
    pb = deck(tmp_path / "b", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.15)
    ua, fa, sa = _metrics(str(pa))
    ub, fb, sb = _metrics(str(pb))
    np.testing.assert_allclose(fb, fa, rtol=2e-4, atol=1e-4 * abs(fa[2]))
    np.testing.assert_allclose(ub, ua, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sb, sa, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_forced_cutbacks_still_land_on_the_path(tmp_path, behavior):
    from benchmark_element.benchmark_3d_friction import _ironing_deck as deck
    (tmp_path / "a").mkdir(exist_ok=True); (tmp_path / "c").mkdir(exist_ok=True)
    pa = deck(tmp_path / "a", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.3)
    pc = deck(tmp_path / "c", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.3)
    ua, fa, sa = _metrics(str(pa))
    # few enough iterations to force cutbacks, enough to finish within the I_A = 5 attempts of an increment
    budget = 3 if behavior == "AUGMENTED LAGRANGE" else 2
    ex_c, _, uc, fc, sc = _run(str(pc), max_iters=budget)
    logc = getattr(ex_c.solver, "increment_log", []) or []
    assert logc[-1]["converged"] and abs(logc[-1]["t_step"] - 1.0) < 1e-9, "DRAG did not reach its end"
    ncut = sum(1 for e in logc if isinstance(e, dict) and (not e.get("converged", True) or e.get("att", 1) > 1))
    assert ncut >= 1, f"max_iters={budget}인데 컷백 0회: 시도 {len(logc)}건 전부 1회 수렴 (검증 무의미)"
    np.testing.assert_allclose(fc, fa, rtol=2e-2, atol=5e-3 * abs(fa[2]))
    np.testing.assert_allclose(uc, ua, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_mid_restart_matches_to_roundoff(tmp_path, behavior):
    from dispsolver.solver import restart as _restart
    from benchmark_element.benchmark_3d_friction import _ironing_deck as deck
    (tmp_path / "a").mkdir(exist_ok=True); (tmp_path / "r").mkdir(exist_ok=True)
    pa = deck(tmp_path / "a", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.3)
    ua, fa, sa = _metrics(str(pa))

    pr = deck(tmp_path / "r", behavior=behavior, n_soft=(1, 1, 1), drag=0.3, increment=0.3)
    ex_r, _, ur, fr, sr = _run(str(pr), restart_write={"frequency": 1, "path": str(tmp_path / "job"), "overlay": False})
    np.testing.assert_array_equal(ur, ua)  # writing must not change the answer

    mids = sorted(tmp_path.glob("job_DRAG_*.rst"))
    assert mids, "no restart records written"
    mid = mids[len(mids) // 2]

    # fresh solver continues from the mid record
    from dispsolver.io.abaqus_reader import _parse_source
    from dispsolver.solver.step_executor import MultiStepExecutor
    _, model2 = _parse_source(str(pr), dim=3, strict=True)
    ex2 = MultiStepExecutor(model2, verbose=False, dim=3)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ex2.initialize_solver()
        # run PRESS then resume DRAG from the record
        assert ex2.execute_step(model2.steps["PRESS"], from_parent_checkpoint=True)
        ok = ex2.solver.solve(step=model2.steps["DRAG"], sys=ex2.sys, verbose=False,
                              restart=_restart.load(str(mid)))
        assert ok
    u2 = ex2.solver.u.copy().ravel()
    np.testing.assert_allclose(u2, ua, rtol=0, atol=1e-12)
