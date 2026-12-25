import contextlib
import io
import json
import unittest

from agentmesh.cli import main
from agentmesh.evaluate import evaluate, fault_sweep, task_succeeded
from agentmesh.mesh import Mesh
from agentmesh.tasks import generate_tasks


class TestGenerator(unittest.TestCase):
    def test_deterministic_for_seed(self):
        a = generate_tasks(count=50, seed=42)
        b = generate_tasks(count=50, seed=42)
        self.assertEqual([(t.task, t.gold) for t in a],
                         [(t.task, t.gold) for t in b])

    def test_different_seed_different_tasks(self):
        a = generate_tasks(count=50, seed=42)
        b = generate_tasks(count=50, seed=43)
        self.assertNotEqual([t.task for t in a], [t.task for t in b])

    def test_invalid_fraction_labelled(self):
        tasks = generate_tasks(count=300, seed=42)
        invalid = [t for t in tasks if not t.valid]
        self.assertEqual(len(invalid), 21)
        self.assertTrue(all(t.gold == {} for t in invalid))

    def test_gold_matches_fault_free_mesh(self):
        tasks = [t for t in generate_tasks(count=100, seed=9) if t.valid]
        mesh = Mesh(fault_rate=0.0, seed=9)
        for task in tasks:
            result = mesh.run(task.task, task_id=task.task_id)
            self.assertTrue(task_succeeded(task, result),
                            f"{task.task} -> {result.answers} "
                            f"vs gold {task.gold}")

    def test_invalid_tasks_rejected_by_planner(self):
        tasks = [t for t in generate_tasks(count=100, seed=9)
                 if not t.valid]
        self.assertTrue(tasks)
        for task in tasks:
            result = Mesh().run(task.task, task_id=task.task_id)
            self.assertEqual(result.status, "plan_error", task.task)


class TestEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate_tasks(count=300, seed=42)
        cls.report = evaluate(cls.tasks, fault_rate=0.15, seed=42)

    def test_mesh_beats_both_baselines(self):
        systems = self.report["systems"]
        self.assertGreater(systems["mesh"]["success_rate"],
                           systems["planner"]["success_rate"])
        self.assertGreater(systems["planner"]["success_rate"],
                           systems["single"]["success_rate"])

    def test_mesh_near_perfect_at_15pct_faults(self):
        self.assertGreaterEqual(
            self.report["systems"]["mesh"]["valid_success_rate"], 0.98)

    def test_checker_catches_every_injected_fault_it_sees(self):
        mesh = self.report["systems"]["mesh"]
        self.assertGreater(mesh["faults_injected"], 0)
        self.assertEqual(mesh["checker_catch_rate"], 1.0)

    def test_mesh_costs_more_executions_and_tokens(self):
        systems = self.report["systems"]
        self.assertGreater(systems["mesh"]["mean_executions"],
                           systems["planner"]["mean_executions"])
        self.assertGreater(systems["mesh"]["mean_tokens_est"],
                           systems["single"]["mean_tokens_est"])
        self.assertGreater(systems["mesh"]["mean_retries"], 0)
        self.assertEqual(systems["planner"]["mean_retries"], 0)

    def test_no_faults_planner_is_perfect_single_is_not(self):
        report = evaluate(self.tasks, fault_rate=0.0, seed=42)
        self.assertEqual(
            report["systems"]["planner"]["valid_success_rate"], 1.0)
        self.assertLess(
            report["systems"]["single"]["valid_success_rate"], 1.0)

    def test_fault_sweep_mesh_degrades_slowest(self):
        sweep = fault_sweep(self.tasks, rates=(0.0, 0.3), seed=42)
        self.assertEqual(sweep[0]["mesh"], 1.0)
        self.assertGreater(sweep[1]["mesh"], sweep[1]["planner"])
        self.assertGreater(sweep[1]["planner"], sweep[1]["single"])


class TestCli(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_run_ok(self):
        code, out = self.run_cli(["run", "calc: 6 * 7; calc: $1 + 8"])
        self.assertEqual(code, 0)
        self.assertIn("status: ok", out)
        self.assertIn("$2=50", out)

    def test_run_plan_error_exit_1(self):
        code, out = self.run_cli(["run", "lookup: capital of Atlantis"])
        self.assertEqual(code, 1)
        self.assertIn("plan_error", out)

    def test_run_json_has_trace(self):
        code, out = self.run_cli(["run", "calc: 2 + 2", "--json"])
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(payload["answers"], {"1": 4})
        self.assertTrue(payload["trace"])

    def test_run_single_mode_flag(self):
        code, out = self.run_cli(
            ["run", "calc: $2 + 1; calc: 3", "--mode", "single"])
        self.assertEqual(code, 1)
        self.assertIn("step_error", out)

    def test_evaluate_command(self):
        code, out = self.run_cli(["evaluate", "--tasks", "60"])
        self.assertEqual(code, 0)
        self.assertIn("mesh (planner+worker+checker+retry)", out)
        self.assertIn("single worker (baseline)", out)
        self.assertIn("fault rate", out)

    def test_evaluate_json(self):
        code, out = self.run_cli(["evaluate", "--tasks", "30", "--json"])
        payload = json.loads(out)
        self.assertEqual(code, 0)
        self.assertIn("mesh", payload["report"]["systems"])
        self.assertEqual(len(payload["fault_sweep"]), 4)

    def test_no_args_prints_help_exit_2(self):
        code, out = self.run_cli([])
        self.assertEqual(code, 2)
        self.assertIn("agentmesh", out)


if __name__ == "__main__":
    unittest.main()
