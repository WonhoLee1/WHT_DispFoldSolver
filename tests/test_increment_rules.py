"""The Abaqus iteration checks and increment sizes; expected values by hand from the documented rules."""
from dataclasses import replace

import pytest

from dispsolver.solver.increment_control import IncrementController, IncrementRules, IterationMonitor

RULES = IncrementRules.from_controls(None, dynamic=False)


def _run(rules, residuals, tol):
    monitor = IterationMonitor(rules)
    verdicts = []
    for h in residuals:
        monitor.solved()
        verdicts.append(monitor.check(h, tol))
    return verdicts


def test_two_growing_residuals_from_i_0_diverge():
    h = [1.0, 0.5, 0.6, 0.7]
    assert _run(RULES, h, 1e-9) == [None, None, None, "diverged"]
    assert _run(replace(RULES, I_0=5), h, 1e-9) == [None] * 4


def test_rate_too_slow_to_converge_within_i_c():
    assert _run(RULES, [0.9 ** i for i in range(1, 9)], 1e-3) == [None] * 7 + ["slow"]    # about 58 more needed
    assert _run(RULES, [0.6 ** i for i in range(1, 9)], 1e-3) == [None] * 8               # about 6 more: 14 <= 16


def test_iteration_limit():
    verdicts = _run(replace(RULES, I_R=100), [0.99 ** i for i in range(1, 17)], 1e-3)
    assert verdicts == [None] * 15 + ["slow"]


def test_reset_starts_the_count_again():
    monitor = IterationMonitor(RULES)
    for h in (1.0, 0.5, 0.6):
        monitor.solved()
        monitor.check(h, 1e-9)
    monitor.reset()
    assert monitor.n == 0
    monitor.solved()
    assert monitor.check(0.7, 1e-9) is None and monitor.n == 1


def test_residual_before_the_first_correction_is_not_judged():
    monitor = IterationMonitor(replace(RULES, I_0=3))
    for h in (100.0, 100.0, 100.0):
        assert monitor.check(h, 1e-9) is None


def _controller(dt=0.1, dt_min=1e-5):
    return IncrementController(dt, dt_min, 1.0)


def _succeed(controller, n_eq, rules=RULES):
    controller.success(rules, n_eq, controller.dt)
    return controller.dt


def test_growth_needs_two_quick_increments():
    c = _controller()
    assert [_succeed(c, 1) for _ in range(4)] == pytest.approx([0.1, 0.15, 0.225, 0.3375])
    c = _controller()
    assert [_succeed(c, 5), _succeed(c, 1)] == pytest.approx([0.1, 0.1])


def test_many_iterations_shrink_the_next_increment():
    assert _succeed(_controller(), 11) == pytest.approx(0.075)


def test_an_increment_shortened_to_a_time_point_does_not_shrink_the_next():
    c = _controller()
    c.success(RULES, 5, 0.01)
    assert c.dt == pytest.approx(0.1)


def test_growth_factor_of_dynamics():
    rules = IncrementRules.from_controls(None, dynamic=True)
    c = _controller()
    assert [_succeed(c, 1, rules) for _ in range(2)] == pytest.approx([0.1, 0.125])


@pytest.mark.parametrize("reason, factor", [("diverged", 0.25), ("slow", 0.5), ("element", 0.25), ("sdi", 0.25),
                                            ("other", 0.25)])
def test_cutback_factor(reason, factor):
    c = _controller()
    assert c.failure(RULES, reason, 0.1)
    assert c.dt == pytest.approx(0.1 * factor)
    cut = c.dt
    assert _succeed(c, 1) == cut                    # one quick increment after a failure does not grow


def test_attempt_limit():
    c = _controller()
    assert [c.failure(RULES, "diverged", c.dt) for _ in range(5)] == [True] * 4 + [False]


def test_minimum_increment():
    assert not _controller(4e-5, 2e-5).failure(RULES, "diverged", 4e-5)
    assert _controller(4e-5, 2e-5).failure(RULES, "slow", 4e-5)       # exactly dt_min is still tried
