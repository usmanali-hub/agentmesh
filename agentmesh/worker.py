"""Worker execution with simulated, seeded fault injection.

Fault injection is a simulation, labelled as such everywhere it surfaces:
with probability ``fault_rate`` a worker execution returns a corrupted
result (a wrong number, or a wrong string) instead of the tool's real
output. It exists so the checker's value can be measured; real workers
fail in messier ways.

The fault decision for a given (seed, task_id, step, attempt) is derived
from a hash-seeded RNG, so the *same* first attempt is faulty in every
system configuration. That makes the mesh-vs-baseline comparison paired:
configurations differ only in what they do about the fault, not in which
faults they happen to draw.
"""
from __future__ import annotations

import random
from collections.abc import Callable

from .tools import run_worker_tool
from .types import Step, Value

# (task_id, step_index, attempt) -> True if this execution is corrupted.
FaultDecider = Callable[[str, int, int], bool]


def make_fault_decider(seed: int, fault_rate: float) -> FaultDecider:
    if not 0.0 <= fault_rate <= 1.0:
        raise ValueError("fault_rate must be between 0 and 1")

    def decide(task_id: str, step_index: int, attempt: int) -> bool:
        rng = random.Random(f"agentmesh:{seed}:{task_id}:"
                            f"{step_index}:{attempt}")
        return rng.random() < fault_rate

    return decide


def corrupt(value: Value, seed: int, task_id: str, step_index: int,
            attempt: int) -> Value:
    """Return a deterministically wrong version of ``value``."""
    rng = random.Random(f"agentmesh-corrupt:{seed}:{task_id}:"
                        f"{step_index}:{attempt}")
    if isinstance(value, str):
        wrong = value + rng.choice(["?", " (approx.)", "x"])
        return wrong if wrong != value else value + "?"
    offset = rng.choice([1, -1, 2, 10, -10])
    wrong = value + offset
    if isinstance(value, int):
        return int(wrong)
    return float(wrong)


class Worker:
    """Executes steps with the local tools, optionally fault-injected."""

    def __init__(self, fault_rate: float = 0.0, seed: int = 0,
                 fault_decider: FaultDecider | None = None) -> None:
        self.fault_rate = fault_rate
        self.seed = seed
        self._decide = fault_decider or make_fault_decider(seed, fault_rate)

    def execute(self, step: Step, answers: dict[int, Value], task_id: str,
                attempt: int, alternate: bool = False
                ) -> tuple[Value, bool]:
        """Run one step. Returns (value, fault_was_injected)."""
        value = run_worker_tool(step, answers, alternate=alternate)
        if self._decide(task_id, step.index, attempt):
            return corrupt(value, self.seed, task_id, step.index,
                           attempt), True
        return value, False
