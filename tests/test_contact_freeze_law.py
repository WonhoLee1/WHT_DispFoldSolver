"""A contact set frozen by the SDI logic is part of the contact law of that iterate.

The freeze used to be installed after the assembly of K and the residual, so the Newton
correction was computed without the frozen springs while every line-search trial assembled
with them: the force grew linearly along the step, no trial reduced it, and the increment
was cut back (measured on this capstan deck: 15 of 49 attempts).
"""
from __future__ import annotations

import pytest

from benchmark_element.benchmark_3d_friction import _capstan_deck
from dispsolver.io.abaqus_reader import _parse_source
from dispsolver.solver.step_executor import MultiStepExecutor
from dispsolver.solver3d.dynamic3d import DynamicSolver3D


class _Enough(BaseException):  # not caught by the solver's linear-solve error handling
    pass


def _frozen(solver):
    return [None if c.frozen_active_nodes is None else frozenset(c.frozen_active_nodes)
            for c in solver.constraints if hasattr(c, "frozen_active_nodes")]


def test_linear_system_is_assembled_with_the_frozen_set_it_is_searched_with(tmp_path, monkeypatch):
    _, model = _parse_source(_capstan_deck(tmp_path, n_arc=12, pulls=[0.02]), dim=3, strict=True)
    executor = MultiStepExecutor(model, verbose=False, dim=3)
    pairs = []  # (frozen sets at the last assembly, frozen sets at the linear solve)
    assembled = {}
    assemble, linear = DynamicSolver3D.assemble_system, DynamicSolver3D._solve_linear

    def spy_assemble(self, *args, **kwargs):
        assembled["law"] = _frozen(self)
        return assemble(self, *args, **kwargs)

    def spy_linear(self, *args, **kwargs):
        pairs.append((assembled["law"], _frozen(self)))
        if len(pairs) >= 30:
            raise _Enough
        return linear(self, *args, **kwargs)

    steps = list(model.steps.values())
    assert executor.execute_step(steps[0], from_parent_checkpoint=True)
    assert executor.execute_step(steps[1], from_parent_checkpoint=True)  # SEAT
    monkeypatch.setattr(DynamicSolver3D, "assemble_system", spy_assemble)
    monkeypatch.setattr(DynamicSolver3D, "_solve_linear", spy_linear)
    with pytest.raises(_Enough):
        executor.execute_step(steps[2], from_parent_checkpoint=True)  # PULL

    assert any(any(s is not None for s in solved) for _, solved in pairs), "no freeze: the deck tests nothing"
    stale = [(i, used, solved) for i, (used, solved) in enumerate(pairs) if used != solved]
    assert not stale, f"linear solves with another contact law than assembled: {stale[:3]}"
