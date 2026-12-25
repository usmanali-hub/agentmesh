"""Core data types for agentmesh.

A task is a semicolon-separated list of steps, for example::

    calc: (12 + 7) * 3; lookup: capital of France; calc: $1 + 10

``$n`` inside a calc step refers to the numeric result of step ``n``
(1-indexed, in the order steps are written). Steps may be written in any
order; ordering them is the planner's job.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Value = int | float | str


class PlanError(ValueError):
    """The task cannot be planned: bad syntax, unknown tool/key, cycle."""


class ToolError(ValueError):
    """A tool could not execute a step (e.g. division by zero)."""


@dataclass(frozen=True)
class Step:
    """One planned step. ``index`` is its 1-indexed written position."""

    index: int
    tool: str  # "calc" | "lookup" | "text"
    raw: str  # the step text as written, without the tool prefix
    # Parsed payload, one of:
    #   calc:   {"expression": str, "refs": tuple[int, ...]}
    #   lookup: {"field": str, "key": str}
    #   text:   {"metric": str, "text": str}
    payload: dict[str, Any]

    @property
    def refs(self) -> tuple[int, ...]:
        return tuple(self.payload.get("refs", ()))

    def describe(self) -> str:
        return f"step {self.index}: {self.tool}: {self.raw}"


@dataclass(frozen=True)
class Plan:
    """Planner output: steps in execution (topological) order."""

    steps: tuple[Step, ...]  # execution order
    written: tuple[Step, ...]  # as written in the task

    def order(self) -> list[int]:
        return [s.index for s in self.steps]


@dataclass
class TraceMessage:
    seq: int
    role: str  # "planner" | "worker" | "checker" | "mesh"
    kind: str  # "plan" | "execute" | "result" | "verdict" | "retry" | ...
    step: int | None
    content: str

    @property
    def tokens_est(self) -> int:
        # Rough token estimate used only for budget accounting.
        return len(self.content) // 4 + 1

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "role": self.role, "kind": self.kind,
                "step": self.step, "content": self.content,
                "tokens_est": self.tokens_est}


@dataclass(frozen=True)
class Budget:
    max_steps: int = 50          # total worker executions, retries included
    max_tokens: int = 10_000     # estimated trace tokens
    max_seconds: float = 5.0     # wall-clock budget per task
    max_retries_per_step: int = 3


@dataclass
class MeshResult:
    task: str
    mode: str  # "mesh" | "planner" | "single"
    status: str  # "ok" | "plan_error" | "step_error" | "checker_exhausted"
    #              | "budget_exceeded"
    answers: dict[int, Value] = field(default_factory=dict)
    trace: list[TraceMessage] = field(default_factory=list)
    executions: int = 0       # worker executions, retries included
    retries: int = 0
    replans: int = 0
    faults_injected: int = 0  # simulated faults actually applied
    faults_caught: int = 0    # checker rejections of faulty results
    checker_rejections: int = 0
    error: str | None = None
    elapsed_seconds: float = 0.0

    @property
    def tokens_est(self) -> int:
        return sum(m.tokens_est for m in self.trace)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task, "mode": self.mode, "status": self.status,
            "answers": {str(k): v for k, v in sorted(self.answers.items())},
            "executions": self.executions, "retries": self.retries,
            "replans": self.replans,
            "faults_injected": self.faults_injected,
            "faults_caught": self.faults_caught,
            "checker_rejections": self.checker_rejections,
            "tokens_est": self.tokens_est,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "error": self.error,
            "trace": [m.to_dict() for m in self.trace],
        }
