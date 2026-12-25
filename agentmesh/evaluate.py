"""Evaluate mesh vs planner+worker vs single worker on labelled tasks.

Success definition: for a valid task, status ``ok`` and every step answer
equal to gold; for an invalid task, rejection with status ``plan_error``
before execution (only configurations with a planner can do this; a
single worker fails at execution time instead, which is counted as a
failure and reported separately in the valid-only column).

Fault injection is simulated and paired: the same (seed, task, step,
attempt) draws the same fault in every configuration, so differences
come from planning/checking/retry, not from luck of the draw.
"""
from __future__ import annotations

import statistics
import time

from .mesh import MODES, Mesh
from .tasks import LabelledTask, generate_tasks
from .tools import values_equal
from .types import MeshResult

LABELS = {"mesh": "mesh (planner+worker+checker+retry)",
          "planner": "planner+worker (no checker)",
          "single": "single worker (baseline)"}


def task_succeeded(task: LabelledTask, result: MeshResult) -> bool:
    if not task.valid:
        return result.status == "plan_error"
    if result.status != "ok" or set(result.answers) != set(task.gold):
        return False
    return all(values_equal(result.answers[k], task.gold[k])
               for k in task.gold)


def evaluate(tasks: list[LabelledTask], fault_rate: float = 0.15,
             seed: int = 42) -> dict:
    report: dict = {"tasks": len(tasks),
                    "valid_tasks": sum(t.valid for t in tasks),
                    "invalid_tasks": sum(not t.valid for t in tasks),
                    "fault_rate": fault_rate, "seed": seed, "systems": {}}
    for mode in MODES:
        mesh = Mesh(mode=mode, fault_rate=fault_rate, seed=seed)
        results: list[tuple[LabelledTask, MeshResult]] = []
        started = time.perf_counter()
        for task in tasks:
            results.append((task, mesh.run(task.task, task_id=task.task_id)))
        elapsed = time.perf_counter() - started
        valid = [(t, r) for t, r in results if t.valid]
        successes = sum(task_succeeded(t, r) for t, r in results)
        valid_successes = sum(task_succeeded(t, r) for t, r in valid)
        faults = sum(r.faults_injected for _, r in results)
        caught = sum(r.faults_caught for _, r in results)
        report["systems"][mode] = {
            "label": LABELS[mode],
            "successes": successes,
            "success_rate": successes / len(tasks) if tasks else 0.0,
            "valid_successes": valid_successes,
            "valid_success_rate": (valid_successes / len(valid)
                                   if valid else 0.0),
            "mean_executions": statistics.fmean(
                r.executions for _, r in results),
            "mean_retries": statistics.fmean(r.retries for _, r in results),
            "mean_replans": statistics.fmean(r.replans for _, r in results),
            "faults_injected": faults,
            "faults_caught": caught,
            "checker_catch_rate": caught / faults if faults else None,
            "checker_rejections": sum(r.checker_rejections
                                      for _, r in results),
            "mean_tokens_est": statistics.fmean(
                r.tokens_est for _, r in results),
            "mean_latency_ms": elapsed / len(tasks) * 1000 if tasks else 0.0,
            "statuses": {s: sum(1 for _, r in results if r.status == s)
                         for s in sorted({r.status for _, r in results})},
        }
    return report


def fault_sweep(tasks: list[LabelledTask],
                rates: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3),
                seed: int = 42) -> list[dict]:
    """Valid-task success rate per configuration at each fault rate."""
    rows = []
    for rate in rates:
        report = evaluate(tasks, fault_rate=rate, seed=seed)
        rows.append({"fault_rate": rate, **{
            mode: report["systems"][mode]["valid_success_rate"]
            for mode in MODES}})
    return rows


def format_report(report: dict, sweep: list[dict] | None = None) -> str:
    lines = [
        f"Tasks: {report['tasks']} ({report['valid_tasks']} valid, "
        f"{report['invalid_tasks']} invalid)  "
        f"simulated fault rate: {report['fault_rate']}  "
        f"seed: {report['seed']}",
        "",
        f"{'system':<42}{'success':>9}{'valid':>8}{'exec':>7}"
        f"{'retries':>9}{'catch':>8}{'tokens':>8}{'ms/task':>9}",
    ]
    for mode in MODES:
        s = report["systems"][mode]
        catch = (f"{s['checker_catch_rate']:.3f}"
                 if mode == "mesh" and s["checker_catch_rate"] is not None
                 else "-")
        lines.append(
            f"{s['label']:<42}{s['success_rate']:>9.3f}"
            f"{s['valid_success_rate']:>8.3f}{s['mean_executions']:>7.2f}"
            f"{s['mean_retries']:>9.2f}{catch:>8}"
            f"{s['mean_tokens_est']:>8.1f}{s['mean_latency_ms']:>9.3f}")
    lines.append("")
    lines.append("success = all step answers match gold (valid tasks) or "
                 "plan_error rejection (invalid tasks); "
                 "valid = valid tasks only; exec = mean worker executions "
                 "incl. retries; catch = checker-caught / injected faults")
    if sweep:
        lines += ["", "Valid-task success by simulated fault rate:",
                  f"{'fault rate':<12}" + "".join(
                      f"{m:>10}" for m in MODES)]
        for row in sweep:
            lines.append(f"{row['fault_rate']:<12.2f}" + "".join(
                f"{row[m]:>10.3f}" for m in MODES))
    return "\n".join(lines)
