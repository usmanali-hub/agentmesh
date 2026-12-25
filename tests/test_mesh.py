import unittest

from agentmesh.mesh import Mesh, run_task
from agentmesh.types import Budget
from agentmesh.worker import corrupt, make_fault_decider

TASK = ("calc: $3 + 10; lookup: capital of France; "
        "calc: (12 + 7) * 3; text: word_count of 'the quick brown fox'")


def fault_first_attempt(task_id, step_index, attempt):
    return attempt == 1


def fault_always(task_id, step_index, attempt):
    return True


class TestMeshLoop(unittest.TestCase):
    def test_mesh_solves_shuffled_task(self):
        result = run_task(TASK)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.answers,
                         {1: 67, 2: "Paris", 3: 57, 4: 4})
        self.assertEqual(result.retries, 0)

    def test_trace_has_all_three_roles_in_order(self):
        result = run_task(TASK)
        roles = [m.role for m in result.trace]
        self.assertEqual(roles[0], "planner")
        self.assertIn("worker", roles)
        self.assertIn("checker", roles)
        self.assertEqual([m.seq for m in result.trace],
                         list(range(1, len(result.trace) + 1)))

    def test_single_worker_fails_forward_reference(self):
        result = run_task(TASK, mode="single")
        self.assertEqual(result.status, "step_error")

    def test_planner_mode_solves_without_checker(self):
        result = run_task(TASK, mode="planner")
        self.assertEqual(result.status, "ok")
        self.assertNotIn("checker", [m.role for m in result.trace])

    def test_invalid_task_plan_error_with_planner(self):
        for mode in ("mesh", "planner"):
            result = run_task("lookup: capital of Atlantis", mode=mode)
            self.assertEqual(result.status, "plan_error")
            self.assertEqual(result.executions, 0)

    def test_invalid_task_single_fails_at_execution(self):
        result = run_task("lookup: capital of Atlantis", mode="single")
        self.assertEqual(result.status, "step_error")
        self.assertEqual(result.executions, 1)

    def test_checker_catches_fault_and_retry_fixes(self):
        mesh = Mesh(fault_decider=fault_first_attempt)
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.answers, {1: 42})
        self.assertEqual(result.faults_injected, 1)
        self.assertEqual(result.faults_caught, 1)
        self.assertEqual(result.retries, 1)
        self.assertEqual(result.executions, 2)

    def test_no_checker_accepts_faulty_answer(self):
        mesh = Mesh(mode="planner", fault_decider=fault_first_attempt)
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.status, "ok")
        self.assertNotEqual(result.answers[1], 42)

    def test_fault_propagates_to_dependent_without_checker(self):
        mesh = Mesh(mode="planner",
                    fault_decider=lambda tid, step, att: step == 1)
        result = mesh.run("calc: 6 * 7; calc: $1 + 8", task_id="t")
        self.assertNotEqual(result.answers[2], 50)

    def test_checker_protects_dependent_step(self):
        mesh = Mesh(fault_decider=lambda tid, step, att:
                    step == 1 and att == 1)
        result = mesh.run("calc: 6 * 7; calc: $1 + 8", task_id="t")
        self.assertEqual(result.answers, {1: 42, 2: 50})

    def test_string_fault_caught(self):
        mesh = Mesh(fault_decider=fault_first_attempt)
        result = mesh.run("lookup: capital of Japan", task_id="t")
        self.assertEqual(result.answers, {1: "Tokyo"})
        self.assertEqual(result.faults_caught, 1)

    def test_retry_exhaustion(self):
        mesh = Mesh(fault_decider=fault_always,
                    budget=Budget(max_retries_per_step=2))
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.status, "checker_exhausted")
        self.assertEqual(result.executions, 3)  # 1 + 2 retries
        self.assertEqual(result.answers, {})

    def test_replan_after_two_rejections(self):
        mesh = Mesh(fault_decider=lambda tid, step, att: att <= 2)
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.replans, 1)
        kinds = [m.kind for m in result.trace]
        self.assertIn("replan", kinds)
        execute_msgs = [m.content for m in result.trace
                        if m.kind == "execute"]
        self.assertIn("alternate", execute_msgs[-1])

    def test_no_replan_when_first_retry_succeeds(self):
        mesh = Mesh(fault_decider=fault_first_attempt)
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.replans, 0)

    def test_step_error_not_retried(self):
        result = run_task("calc: 1 / 0")
        self.assertEqual(result.status, "step_error")
        self.assertEqual(result.executions, 1)
        self.assertEqual(result.retries, 0)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            Mesh(mode="swarm")


class TestBudgets(unittest.TestCase):
    def test_step_budget(self):
        mesh = Mesh(budget=Budget(max_steps=2))
        result = mesh.run("calc: 1; calc: 2; calc: 3", task_id="t")
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.executions, 2)
        self.assertEqual(result.answers, {1: 1, 2: 2})  # partial kept

    def test_token_budget(self):
        mesh = Mesh(budget=Budget(max_tokens=10))
        result = mesh.run("calc: 1; calc: 2", task_id="t")
        self.assertEqual(result.status, "budget_exceeded")
        self.assertIn("token", result.error)

    def test_time_budget_with_fake_clock(self):
        ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0])
        mesh = Mesh(budget=Budget(max_seconds=1.0),
                    clock=lambda: next(ticks, 100.0))
        result = mesh.run("calc: 1; calc: 2", task_id="t")
        self.assertEqual(result.status, "budget_exceeded")
        self.assertIn("time", result.error)

    def test_retries_count_against_step_budget(self):
        mesh = Mesh(fault_decider=fault_always,
                    budget=Budget(max_steps=2, max_retries_per_step=10))
        result = mesh.run("calc: 6 * 7", task_id="t")
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.executions, 2)

    def test_tokens_est_positive_and_grows_with_trace(self):
        short = run_task("calc: 1")
        long = run_task(TASK)
        self.assertGreater(short.tokens_est, 0)
        self.assertGreater(long.tokens_est, short.tokens_est)


class TestFaultInjection(unittest.TestCase):
    def test_rate_zero_never_faults(self):
        decide = make_fault_decider(seed=1, fault_rate=0.0)
        self.assertFalse(any(decide("t", s, a)
                             for s in range(20) for a in range(5)))

    def test_rate_one_always_faults(self):
        decide = make_fault_decider(seed=1, fault_rate=1.0)
        self.assertTrue(all(decide("t", s, a)
                            for s in range(20) for a in range(5)))

    def test_decider_is_deterministic(self):
        a = make_fault_decider(seed=7, fault_rate=0.5)
        b = make_fault_decider(seed=7, fault_rate=0.5)
        self.assertEqual([a("t", s, 1) for s in range(50)],
                         [b("t", s, 1) for s in range(50)])

    def test_paired_across_modes(self):
        # Same seed/task: planner mode's accepted answers show exactly the
        # faults the mesh catches on first attempts.
        task = "calc: 6 * 7; calc: 3 + 4; lookup: capital of Spain"
        mesh = Mesh(fault_rate=1.0, seed=3,
                    budget=Budget(max_retries_per_step=0)).run(
                        task, task_id="pair")
        self.assertEqual(mesh.faults_caught, 1)  # stops at first step
        single = Mesh(mode="single", fault_rate=1.0, seed=3).run(
            task, task_id="pair")
        self.assertEqual(single.faults_injected, 3)
        self.assertNotEqual(single.answers[1], 42)

    def test_corrupt_changes_value(self):
        for value in (42, 3.5, "Paris", 0):
            self.assertNotEqual(corrupt(value, 1, "t", 1, 1), value)

    def test_corrupt_preserves_type(self):
        self.assertIsInstance(corrupt(42, 1, "t", 1, 1), int)
        self.assertIsInstance(corrupt("Paris", 1, "t", 1, 1), str)

    def test_invalid_fault_rate_rejected(self):
        with self.assertRaises(ValueError):
            make_fault_decider(seed=1, fault_rate=1.5)


if __name__ == "__main__":
    unittest.main()
