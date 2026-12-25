import unittest

from agentmesh.planner import parse_task, plan
from agentmesh.tools import (check_calc, check_lookup, check_text,
                             values_equal, worker_calc, worker_lookup,
                             worker_text)
from agentmesh.types import PlanError, ToolError


class TestPlanner(unittest.TestCase):
    def test_parses_all_three_tools(self):
        steps = parse_task("calc: 2 + 3; lookup: capital of France; "
                           "text: word_count of 'a b c'")
        self.assertEqual([s.tool for s in steps],
                         ["calc", "lookup", "text"])
        self.assertEqual([s.index for s in steps], [1, 2, 3])

    def test_topological_order_forward_reference(self):
        planned = plan("calc: $2 + 1; calc: 3 * 4")
        self.assertEqual(planned.order(), [2, 1])

    def test_topological_order_chain(self):
        planned = plan("calc: $2 * 2; calc: $3 + 1; calc: 5")
        self.assertEqual(planned.order(), [3, 2, 1])

    def test_independent_steps_keep_written_order(self):
        planned = plan("calc: 1 + 1; calc: 2 + 2; calc: 3 + 3")
        self.assertEqual(planned.order(), [1, 2, 3])

    def test_empty_task_rejected(self):
        with self.assertRaises(PlanError):
            plan("   ")

    def test_empty_step_rejected(self):
        with self.assertRaises(PlanError):
            plan("calc: 2 + 2;; calc: 3 + 3")

    def test_unknown_tool_rejected(self):
        with self.assertRaises(PlanError):
            plan("search: the web")

    def test_missing_colon_rejected(self):
        with self.assertRaises(PlanError):
            plan("calc 2 + 2")

    def test_reference_out_of_range_rejected(self):
        with self.assertRaises(PlanError):
            plan("calc: $9 + 1; calc: 2 + 2")

    def test_self_reference_rejected(self):
        with self.assertRaises(PlanError):
            plan("calc: $1 + 1")

    def test_cycle_rejected(self):
        with self.assertRaises(PlanError):
            plan("calc: $2 + 1; calc: $1 + 1")

    def test_unknown_lookup_key_rejected(self):
        with self.assertRaises(PlanError):
            plan("lookup: capital of Atlantis")

    def test_unknown_field_rejected(self):
        with self.assertRaises(PlanError):
            plan("lookup: population of France")

    def test_field_not_on_key_rejected(self):
        with self.assertRaises(PlanError):
            plan("lookup: symbol of France")

    def test_unknown_text_metric_rejected(self):
        with self.assertRaises(PlanError):
            plan("text: syllable_count of 'hello'")

    def test_lookup_key_case_insensitive(self):
        planned = plan("lookup: capital of france")
        self.assertEqual(planned.steps[0].payload["key"], "france")

    def test_refs_recorded(self):
        steps = parse_task("calc: $1 + $2; calc: 1; calc: 2")
        self.assertEqual(steps[0].refs, (1, 2))


class TestCalcTools(unittest.TestCase):
    EXPRESSIONS = ["2 + 3 * 4", "(2 + 3) * 4", "10 - 4 - 3", "7 / 2",
                   "17 % 5", "-3 + 8", "2 * -3", "100 / 10 / 2",
                   "(1 + 2) * (3 + 4)", "5", "3.5 * 2", "9 - (2 - 5)"]

    def test_worker_and_checker_agree(self):
        for expr in self.EXPRESSIONS:
            with self.subTest(expr=expr):
                self.assertTrue(values_equal(worker_calc(expr, {}),
                                             check_calc(expr, {})))

    def test_precedence(self):
        self.assertEqual(worker_calc("2 + 3 * 4", {}), 14)
        self.assertEqual(check_calc("2 + 3 * 4", {}), 14)

    def test_refs_substituted(self):
        self.assertEqual(worker_calc("$1 + $2", {1: 10, 2: 5}), 15)
        self.assertEqual(check_calc("$1 + $2", {1: 10, 2: 5}), 15)

    def test_missing_ref_raises(self):
        with self.assertRaises(ToolError):
            worker_calc("$1 + 1", {})

    def test_string_ref_raises(self):
        with self.assertRaises(ToolError):
            worker_calc("$1 + 1", {1: "Paris"})

    def test_division_by_zero_both(self):
        with self.assertRaises(ToolError):
            worker_calc("1 / 0", {})
        with self.assertRaises(ToolError):
            check_calc("1 / 0", {})

    def test_bad_expression_both(self):
        with self.assertRaises(ToolError):
            worker_calc("2 +", {})
        with self.assertRaises(ToolError):
            check_calc("2 +", {})

    def test_no_code_execution(self):
        with self.assertRaises(ToolError):
            worker_calc("__import__('os')", {})
        with self.assertRaises(ToolError):
            check_calc("__import__('os')", {})

    def test_power_not_in_language(self):
        with self.assertRaises(ToolError):
            worker_calc("2 ** 3", {})


class TestTextAndLookupTools(unittest.TestCase):
    def test_text_metrics_agree(self):
        text = "the quick brown fox jumps over the lazy dog"
        for metric in ("word_count", "unique_word_count", "vowel_count",
                       "char_count", "longest_word_length"):
            with self.subTest(metric=metric):
                self.assertEqual(worker_text(metric, text),
                                 check_text(metric, text))

    def test_word_count(self):
        self.assertEqual(worker_text("word_count", "a b  c"), 3)

    def test_unique_word_count_case_insensitive(self):
        self.assertEqual(worker_text("unique_word_count", "The the THE"), 1)
        self.assertEqual(check_text("unique_word_count", "The the THE"), 1)

    def test_empty_text(self):
        self.assertEqual(worker_text("word_count", ""), 0)
        self.assertEqual(check_text("longest_word_length", ""), 0)

    def test_unknown_metric_raises(self):
        with self.assertRaises(ToolError):
            worker_text("nope", "hi")
        with self.assertRaises(ToolError):
            check_text("nope", "hi")

    def test_lookup_both_paths(self):
        self.assertEqual(worker_lookup("capital", "France"), "Paris")
        self.assertEqual(check_lookup("capital", "france"), "Paris")
        self.assertEqual(worker_lookup("atomic_number", "iron"), 26)
        self.assertEqual(check_lookup("atomic_number", "iron"), 26)

    def test_lookup_unknown_raises(self):
        with self.assertRaises(ToolError):
            worker_lookup("capital", "Atlantis")
        with self.assertRaises(ToolError):
            check_lookup("symbol", "France")


if __name__ == "__main__":
    unittest.main()
