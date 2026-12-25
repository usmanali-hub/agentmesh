"""Command line interface.

    python -m agentmesh run "calc: (2 + 3) * 4; calc: $1 + 10"
    python -m agentmesh run "<task>" --mode single --fault-rate 0.2 --json
    python -m agentmesh evaluate [--tasks 300] [--seed 42]
                                 [--fault-rate 0.15] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys

from .evaluate import evaluate, fault_sweep, format_report
from .mesh import MODES, run_task
from .tasks import generate_tasks
from .types import Budget


def _run_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="agentmesh run",
        description="Run one task through the planner/worker/checker loop.")
    parser.add_argument("task", help="e.g. \"calc: (2 + 3) * 4; "
                                     "lookup: capital of France; "
                                     "calc: $1 + 10\"")
    parser.add_argument("--mode", choices=MODES, default="mesh")
    parser.add_argument("--fault-rate", type=float, default=0.0,
                        help="simulated worker fault probability per "
                             "execution (default 0)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--json", action="store_true",
                        help="emit the full result incl. trace as JSON")
    args = parser.parse_args(argv)

    result = run_task(args.task, mode=args.mode,
                      fault_rate=args.fault_rate, seed=args.seed,
                      budget=Budget(max_steps=args.max_steps,
                                    max_retries_per_step=args.max_retries))
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        for message in result.trace:
            step = f" [{message.step}]" if message.step else ""
            print(f"{message.seq:>3} {message.role:<8}{step} "
                  f"{message.content}")
        print(f"\nstatus: {result.status}  executions: "
              f"{result.executions}  retries: {result.retries}  "
              f"replans: {result.replans}  tokens~{result.tokens_est}")
        if result.answers:
            print("answers: " + ", ".join(
                f"${k}={v!r}" for k, v in sorted(result.answers.items())))
        if result.error:
            print(f"error: {result.error}")
    return 0 if result.status == "ok" else 1


def _evaluate_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="agentmesh evaluate",
        description="Mesh vs baselines on the seeded labelled task set "
                    "with simulated, paired fault injection.")
    parser.add_argument("--tasks", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fault-rate", type=float, default=0.15)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    tasks = generate_tasks(count=args.tasks, seed=args.seed)
    report = evaluate(tasks, fault_rate=args.fault_rate, seed=args.seed)
    sweep = fault_sweep(tasks, seed=args.seed)
    if args.json:
        print(json.dumps({"report": report, "fault_sweep": sweep},
                         indent=2))
    else:
        print(format_report(report, sweep))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "run":
        return _run_command(argv[1:])
    if argv and argv[0] == "evaluate":
        return _evaluate_command(argv[1:])
    parser = argparse.ArgumentParser(
        prog="agentmesh",
        description="Planner, worker, checker agents in one loop. "
                    "Use 'agentmesh run <task>' or 'agentmesh evaluate'.")
    parser.parse_args(argv)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
