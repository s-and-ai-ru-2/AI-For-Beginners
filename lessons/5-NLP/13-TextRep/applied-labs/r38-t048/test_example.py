"""Checks for the R38-T048 token-budget preflight.

Run from the repository root:
    python3 -m unittest discover -s lessons/5-NLP/13-TextRep/applied-labs/r38-t048 -p "test_*.py"
"""

import os
import subprocess
import sys
import unittest

import example
from example import PreflightError, preflight, run_batch

HERE = os.path.dirname(os.path.abspath(__file__))


class ContractTests(unittest.TestCase):
    """The cases named in the issue's 'Done when' list."""

    def test_budget_three_truncates_one_token(self):
        r = preflight("one two three four", 3)
        self.assertEqual(r.retained, ["one", "two", "three"])
        self.assertEqual(r.removed_count, 1)
        self.assertEqual(r.total_tokens, 4)
        self.assertTrue(r.truncated)

    def test_empty_input_retains_none(self):
        r = preflight("", 3)
        self.assertEqual(r.retained, [])
        self.assertEqual(r.removed_count, 0)
        self.assertFalse(r.truncated)

    def test_negative_budget_rejected(self):
        with self.assertRaises(PreflightError):
            preflight("one two", -1)

    def test_tokenizer_is_labelled_as_approximation(self):
        self.assertIn("teaching approximation", example.TOKENIZER_NOTE)
        self.assertIn("not a real model tokenizer", example.TOKENIZER_NOTE)


class NormalAndBoundaryCases(unittest.TestCase):
    def test_text_within_budget_is_untouched(self):
        r = preflight("alpha beta", 3)
        self.assertEqual(r.retained, ["alpha", "beta"])
        self.assertEqual(r.removed_count, 0)

    def test_exactly_at_budget_is_not_truncated(self):
        r = preflight("a b c", 3)
        self.assertEqual(r.retained, ["a", "b", "c"])
        self.assertFalse(r.truncated)

    def test_budget_zero_removes_everything(self):
        r = preflight("a b c", 0)
        self.assertEqual(r.retained, [])
        self.assertEqual(r.removed_count, 3)

    def test_whitespace_only_counts_as_empty(self):
        self.assertEqual(preflight("  \t\n ", 2).total_tokens, 0)

    def test_extra_whitespace_is_not_a_token(self):
        self.assertEqual(preflight("  one   two  ", 5).retained, ["one", "two"])

    def test_retained_plus_removed_equals_total(self):
        for budget in range(6):
            r = preflight("w1 w2 w3 w4", budget)
            self.assertEqual(len(r.retained) + r.removed_count, r.total_tokens)


class FailureCases(unittest.TestCase):
    def test_missing_text(self):
        with self.assertRaisesRegex(PreflightError, "missing"):
            preflight(None, 3)

    def test_non_string_text(self):
        with self.assertRaises(PreflightError):
            preflight(["one", "two"], 3)

    def test_non_int_budget(self):
        for bad in (2.5, "3", None, True):
            with self.subTest(budget=bad), self.assertRaises(PreflightError):
                preflight("one", bad)

    def test_preflight_error_is_a_value_error(self):
        self.assertTrue(issubclass(PreflightError, ValueError))


class FailureAndRecovery(unittest.TestCase):
    """An invalid request is reported, and the next valid one still works."""

    def setUp(self):
        self.outcomes = run_batch(example.RECOVERY_REQUESTS)

    def test_every_request_gets_an_outcome(self):
        self.assertEqual(len(self.outcomes), len(example.RECOVERY_REQUESTS))

    def test_invalid_requests_are_reported_with_reason(self):
        self.assertFalse(self.outcomes[1]["ok"])
        self.assertIn("budget must be >= 0", self.outcomes[1]["error"])
        self.assertFalse(self.outcomes[2]["ok"])
        self.assertIn("missing", self.outcomes[2]["error"])

    def test_next_valid_request_recovers(self):
        last = self.outcomes[3]
        self.assertTrue(last["ok"])
        self.assertEqual(last["result"].retained, ["alpha", "beta"])
        self.assertEqual(last["result"].removed_count, 0)

    def test_failure_does_not_change_later_results(self):
        alone = preflight("alpha beta", 3)
        self.assertEqual(self.outcomes[3]["result"], alone)


class FreshProcessTest(unittest.TestCase):
    def test_cli_runs_in_fresh_process(self):
        out = subprocess.run([sys.executable, "example.py"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("teaching approximation", out)
        self.assertIn("retained=['one', 'two', 'three'] removed=1", out)
        self.assertIn("REJECTED: budget must be >= 0, got -1", out)
        self.assertIn("4. text='alpha beta' budget=3: retained=['alpha', 'beta']", out)


if __name__ == "__main__":
    unittest.main()
