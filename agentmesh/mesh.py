"""The mesh loop, plus the two baselines it is measured against.

Modes:
- ``mesh``    planner + worker + checker, retry on rejection, replan
              (switch to the alternate tool implementation) after two
              rejections on the same step.
- ``planner`` planner + worker, no checker, no retry. Faulty results
              are accepted and propagate into dependent steps.
- ``single``  one worker, no planner: steps run in written order with
              no validation, so forward ``$n`` references fail and
              invalid tasks fail at execution instead of being rejected
              up front.

Budgets (steps, estimated tokens, wall-clock seconds) are enforced in
every mode before each worker execution; exceeding one aborts the task
with status ``budget_exceeded`` and keeps partial answers.
"""
from __future__ import annotations

import time
from collections.abc import Callable

from .checker import Checker
from .planner import parse_task, plan
from .types import (Budget, MeshResult, PlanError, Step, ToolError,
                    TraceMessage, Value)
from .worker import FaultDecider, Worker

MODES = ("mesh", "planner", "single")


class Mesh:
    def __init__(self, mode: str = "mesh", fault_rate: float = 0.0,
                 seed: int = 0, budget: Budget | None = None,
                 fault_decider: FaultDecider | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r} (expected {MODES})")
        self.mode = mode
        self.budget = budget or Budget()
        self.worker = Worker(fault_rate=fault_rate, seed=seed,
                             fault_decider=fault_decider)
        self.checker = Checker()
        self._clock = clock

    # ---------------------------------------------------------- helpers
    def _log(self, result: MeshResult, role: str, kind: str,
             step: int | None, content: str) -> None:
        result.trace.append(TraceMessage(
            seq=len(result.trace) + 1, role=role, kind=kind, step=step,
            content=content))

    def _budget_hit(self, result: MeshResult, started: float) -> str | None:
        if result.executions >= self.budget.max_steps:
            return (f"step budget exhausted "
                    f"({self.budget.max_steps} executions)")
        if result.tokens_est >= self.budget.max_tokens:
            return (f"token budget exhausted "
                    f"({self.budget.max_tokens} estimated tokens)")
        if self._clock() - started > self.budget.max_seconds:
            return f"time budget exhausted ({self.budget.max_seconds}s)"
        return None

    # -------------------------------------------------------------- run
    def run(self, task: str, task_id: str = "task") -> MeshResult:
        started = self._clock()
        result = MeshResult(task=task, mode=self.mode, status="ok")
        try:
            steps = self._prepare(task, result)
        except _SingleParseError as exc:
            result.status = "step_error"
            result.error = str(exc)
            self._log(result, "worker", "error", None, str(exc))
            result.elapsed_seconds = self._clock() - started
            return result
        except PlanError as exc:
            result.status = "plan_error"
            result.error = str(exc)
            self._log(result, "planner", "reject", None, str(exc))
            result.elapsed_seconds = self._clock() - started
            return result
        for step in steps:
            if not self._run_step(step, result, task_id, started):
                break
        result.elapsed_seconds = self._clock() - started
        return result

    def _prepare(self, task: str, result: MeshResult) -> tuple[Step, ...]:
        if self.mode == "single":
            # No planner: parse only, run in written order, no validation.
            # A parse failure is an execution failure, not a plan_error.
            try:
                steps = parse_task(task)
            except PlanError as exc:
                raise _SingleParseError(str(exc)) from exc
            self._log(result, "worker", "plan", None,
                      f"no planner; running {len(steps)} steps in "
                      f"written order")
            return steps
        planned = plan(task)
        self._log(result, "planner", "plan", None,
                  f"{len(planned.steps)} steps, execution order "
                  f"{planned.order()}")
        return planned.steps

    def _run_step(self, step: Step, result: MeshResult, task_id: str,
                  started: float) -> bool:
        """Run one step. Returns False if the task should stop."""
        rejections = 0
        alternate = False
        attempt = 0
        while True:
            hit = self._budget_hit(result, started)
            if hit:
                result.status = "budget_exceeded"
                result.error = hit
                self._log(result, "mesh", "budget", step.index, hit)
                return False
            attempt += 1
            self._log(result, "worker", "execute", step.index,
                      f"attempt {attempt}: {step.describe()}"
                      + (" [alternate tools]" if alternate else ""))
            try:
                value, faulted = self.worker.execute(
                    step, result.answers, task_id, attempt,
                    alternate=alternate)
            except ToolError as exc:
                result.executions += 1
                result.status = "step_error"
                result.error = f"step {step.index}: {exc}"
                self._log(result, "worker", "error", step.index, str(exc))
                return False
            result.executions += 1
            if faulted:
                result.faults_injected += 1
            self._log(result, "worker", "result", step.index,
                      f"step {step.index} -> {value!r}")

            if self.mode != "mesh":
                result.answers[step.index] = value
                return True

            verdict = self.checker.verify(step, value, result.answers)
            self._log(result, "checker", "verdict", step.index,
                      f"step {step.index} "
                      f"{'accepted' if verdict.accepted else 'REJECTED'}: "
                      f"{verdict.reason}")
            if verdict.accepted:
                result.answers[step.index] = value
                return True

            result.checker_rejections += 1
            if faulted:
                result.faults_caught += 1
            rejections += 1
            if rejections > self.budget.max_retries_per_step:
                result.status = "checker_exhausted"
                result.error = (f"step {step.index} still rejected after "
                                f"{self.budget.max_retries_per_step} "
                                f"retries")
                self._log(result, "mesh", "give_up", step.index,
                          result.error)
                return False
            result.retries += 1
            if rejections == 2 and not alternate:
                # Replan: the primary worker path keeps failing this step,
                # so the planner switches it to the alternate tools.
                alternate = True
                result.replans += 1
                self._log(result, "planner", "replan", step.index,
                          f"step {step.index} rejected twice; replanning "
                          f"onto alternate tool implementation")
            self._log(result, "mesh", "retry", step.index,
                      f"retrying step {step.index} "
                      f"(retry {rejections}/"
                      f"{self.budget.max_retries_per_step})")


class _SingleParseError(PlanError):
    """Parse failure in single mode: reported as step_error, not plan."""


def run_task(task: str, mode: str = "mesh", fault_rate: float = 0.0,
             seed: int = 0, budget: Budget | None = None,
             task_id: str = "task") -> MeshResult:
    mesh = Mesh(mode=mode, fault_rate=fault_rate, seed=seed, budget=budget)
    return mesh.run(task, task_id=task_id)
