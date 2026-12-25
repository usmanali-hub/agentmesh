"""Planner: parse a task into steps, validate it, order the steps.

The planner is what a single worker does not have: it rejects malformed
tasks before any execution (unknown tool/metric/key/field, bad ``$n``
reference, dependency cycle) and topologically orders steps so a step
written before its inputs still runs after them.
"""
from __future__ import annotations

import re

from .corpus import FIELDS, canonical_key
from .tools import TEXT_METRICS
from .types import Plan, PlanError, Step

_REF_RE = re.compile(r"\$(\d+)")
_LOOKUP_RE = re.compile(r"^(\w+)\s+of\s+(.+)$", re.IGNORECASE)
_TEXT_RE = re.compile(r"^(\w+)\s+of\s+'(.*)'$", re.DOTALL)


def parse_task(task: str) -> tuple[Step, ...]:
    """Parse task text into steps in written order. Raises PlanError."""
    if not task or not task.strip():
        raise PlanError("empty task")
    parts = [p.strip() for p in task.split(";")]
    if any(not p for p in parts):
        raise PlanError("empty step (check for a stray ';')")
    steps: list[Step] = []
    for index, part in enumerate(parts, start=1):
        tool, sep, raw = part.partition(":")
        tool, raw = tool.strip().lower(), raw.strip()
        if not sep or not raw:
            raise PlanError(f"step {index}: expected '<tool>: <...>', "
                            f"got {part!r}")
        if tool == "calc":
            refs = tuple(int(n) for n in _REF_RE.findall(raw))
            steps.append(Step(index, tool, raw,
                              {"expression": raw, "refs": refs}))
        elif tool == "lookup":
            match = _LOOKUP_RE.match(raw)
            if not match:
                raise PlanError(f"step {index}: expected "
                                f"'lookup: <field> of <key>', got {raw!r}")
            field, key = match.group(1).lower(), match.group(2).strip()
            steps.append(Step(index, tool, raw,
                              {"field": field, "key": key}))
        elif tool == "text":
            match = _TEXT_RE.match(raw)
            if not match:
                raise PlanError(f"step {index}: expected "
                                f"'text: <metric> of \\'<text>\\'', "
                                f"got {raw!r}")
            steps.append(Step(index, tool, raw,
                              {"metric": match.group(1).lower(),
                               "text": match.group(2)}))
        else:
            raise PlanError(f"step {index}: unknown tool {tool!r} "
                            f"(expected calc, lookup, or text)")
    return tuple(steps)


def validate(steps: tuple[Step, ...]) -> None:
    """Reject steps that cannot succeed. Raises PlanError."""
    count = len(steps)
    for step in steps:
        for ref in step.refs:
            if ref < 1 or ref > count:
                raise PlanError(f"step {step.index}: reference ${ref} "
                                f"out of range (task has {count} steps)")
            if ref == step.index:
                raise PlanError(f"step {step.index}: references itself")
        if step.tool == "lookup":
            field, key = step.payload["field"], step.payload["key"]
            if field not in FIELDS:
                raise PlanError(f"step {step.index}: unknown field "
                                f"{field!r}")
            canonical = canonical_key(key)
            if canonical is None:
                raise PlanError(f"step {step.index}: unknown key {key!r}")
            from .corpus import CORPUS
            if field not in CORPUS[canonical]:
                raise PlanError(f"step {step.index}: {canonical!r} has "
                                f"no field {field!r}")
        if step.tool == "text" and step.payload["metric"] not in TEXT_METRICS:
            raise PlanError(f"step {step.index}: unknown text metric "
                            f"{step.payload['metric']!r}")


def plan(task: str) -> Plan:
    """Parse, validate, and topologically order a task's steps."""
    written = parse_task(task)
    validate(written)
    by_index = {s.index: s for s in written}
    ordered: list[Step] = []
    state: dict[int, str] = {}  # index -> "visiting" | "done"

    def visit(step: Step, trail: list[int]) -> None:
        mark = state.get(step.index)
        if mark == "done":
            return
        if mark == "visiting":
            cycle = " -> ".join(str(i) for i in trail + [step.index])
            raise PlanError(f"dependency cycle: {cycle}")
        state[step.index] = "visiting"
        for ref in step.refs:
            visit(by_index[ref], trail + [step.index])
        state[step.index] = "done"
        ordered.append(step)

    for step in written:
        visit(step, [])
    return Plan(steps=tuple(ordered), written=written)
