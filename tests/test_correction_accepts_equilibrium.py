"""The state an increment is accepted in is in equilibrium.

The correction branch of the convergence test judges the correction du together with the residual of the
iterate du was computed FROM, and used to accept u + du without ever assembling it. Under stiff contact
(augmented Lagrange, 1000x) a correction within tolerance can still leave a force of the size of the
load: on the capstan deck a free-DOF residual of 14 % of q was accepted and the belt tension ratio came
out 1.73, above the Coulomb bound exp(mu*phi) = 1.60 the same deck otherwise approaches from below.
"""
import contextlib
import io
import warnings

import numpy as np
import pytest

from benchmark_element.benchmark_3d_friction import run_capstan
from dispsolver.solver3d.dynamic3d import DynamicSolver3D


class _Unbalanced(BaseException):
    """Ends the run at the first offence (BaseException: the solver wraps Exception)."""


@pytest.mark.parametrize("behavior", ["AUGMENTED LAGRANGE", "HARD"])
def test_every_accepted_increment_balances(tmp_path, monkeypatch, behavior):
    accept = DynamicSolver3D._accept_increment
    checked = []

    def check(self, u_acc, branch, f_ext, iter_count, dt, *args, **kwargs):
        f_int = np.asarray(self.assemble_system(np.array(u_acc, copy=True), dt=dt)[1]).ravel()
        free = np.ones(len(f_int), dtype=bool)
        free[list(self.fixed_dofs)] = False
        r = float(np.linalg.norm(f_int[free]))
        q = self._force_scale(f_int, f_ext, free)
        # R_p = 2e-2 is the loosest force tolerance any branch uses
        if q > 1e-9 and r > 2.5e-2 * q:
            raise _Unbalanced(f"{branch} branch accepted r = {r:.2e} at q = {q:.2e} (iteration {iter_count})")
        checked.append(branch)
        return accept(self, u_acc, branch, f_ext, iter_count, dt, *args, **kwargs)

    monkeypatch.setattr(DynamicSolver3D, "_accept_increment", check)
    state = DynamicSolver3D._correction_state
    went_on = []

    def spy(self, *args, **kwargs):
        accepted, u_go = state(self, *args, **kwargs)
        went_on.append(u_go is not None)
        return accepted, u_go

    monkeypatch.setattr(DynamicSolver3D, "_correction_state", spy)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = run_capstan(tmp_path, behavior=behavior, n_arc=12, pulls=[0.02, 0.05])
    assert out["success"]
    assert went_on                     # the correction test passed somewhere, so the branch was exercised
    if behavior == "HARD":
        assert any(went_on)            # ... and refused an unbalanced u_k + du, going on from it
    assert out["ratio"] <= out["expected_ratio"]
