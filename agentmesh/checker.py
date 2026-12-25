"""Checker: independently recompute each step and compare.

The checker never sees the worker's code path; it recomputes the step
with the independent implementations in ``tools.check_*`` from the same
inputs (including the accepted answers of earlier steps) and accepts the
worker's value only if it matches. Note the honest limit: if an earlier
accepted answer was wrong, later steps are checked against that wrong
input, so the checker verifies each step *given its inputs*, not the
whole task end to end.
"""
from __future__ import annotations

from dataclasses import dataclass

from .tools import run_checker_tool, values_equal
from .types import Step, ToolError, Value


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    expected: Value | None
    reason: str


class Checker:
    def verify(self, step: Step, claimed: Value,
               answers: dict[int, Value]) -> Verdict:
        try:
            expected = run_checker_tool(step, answers)
        except ToolError as exc:
            return Verdict(False, None,
                           f"checker could not recompute: {exc}")
        if values_equal(claimed, expected):
            return Verdict(True, expected, "matches independent recompute")
        return Verdict(False, expected,
                       f"claimed {claimed!r}, recomputed {expected!r}")
