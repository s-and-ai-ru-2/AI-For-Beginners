"""Checks for the R38-T047 cosine-similarity scenario assessment.

Run from the repository root:
    python3 -m unittest discover -s lessons/5-NLP/16-RNN/applied-labs/r38-t047 -p "test_*.py"
"""

import math
import os
import subprocess
import sys
import unittest

import example
from example import UNDEFINED, cosine_similarity, lookup

HERE = os.path.dirname(os.path.abspath(__file__))


class ContractTests(unittest.TestCase):
    """The three cases named in the issue's 'Done when' list."""

    def test_identical_vectors_give_one(self):
        self.assertEqual(cosine_similarity([1, 0], [1, 0]), 1.0)

    def test_orthogonal_vectors_give_zero(self):
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_zero_vector_returns_sentinel(self):
        self.assertIs(UNDEFINED, None)
        self.assertIs(cosine_similarity([0, 0], [1, 0]), UNDEFINED)
        self.assertIs(cosine_similarity([1, 0], [0, 0]), UNDEFINED)


class NormalAndBoundaryCases(unittest.TestCase):
    def test_scale_does_not_matter(self):
        self.assertAlmostEqual(cosine_similarity([1, 1], [5, 5]), 1.0, places=12)

    def test_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1, 2], [-1, -2]), -1.0, places=12)

    def test_lookup_finds_closest(self):
        table = {"cat": [1.0, 0.1], "car": [0.0, 1.0]}
        self.assertEqual(lookup([2.0, 0.0], table)[0], "cat")

    def test_lookup_with_nothing_comparable(self):
        self.assertEqual(lookup([0, 0], {"a": [1, 0]}), (None, UNDEFINED))


class FailureCases(unittest.TestCase):
    def test_bad_inputs_raise(self):
        for a, b in (([1, 0], [1, 0, 0]), ([], []), ([float("nan"), 0], [1, 0]),
                     (["1", 0], [1, 0]), ([True, 0], [1, 0])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                cosine_similarity(a, b)

    def test_unknown_policy_raises(self):
        with self.assertRaises(ValueError):
            lookup([1, 0], {"a": [1, 0]}, zero_policy="ignore")


class Question1Predict(unittest.TestCase):
    """Q1: cos([3,4], [4,3]) = (12 + 12) / (5 * 5) = 24/25 = 0.96."""

    def test_answer(self):
        self.assertAlmostEqual(example.question_1_predict(), 0.96, places=12)
        self.assertAlmostEqual(example.Q1_ANSWER, 0.96, places=12)

    def test_rationale_dot_and_norms(self):
        self.assertEqual(example._dot([3, 4], [4, 3]), 24)
        self.assertEqual(example._norm([3, 4]), 5.0)
        self.assertEqual(example._norm([4, 3]), 5.0)


class Question2Diagnose(unittest.TestCase):
    """Q2: the naive version divides by |S_0| = 0; the fix returns UNDEFINED."""

    def test_naive_version_crashes_on_zero_state(self):
        with self.assertRaises(ZeroDivisionError):
            example.naive_cosine_similarity(example.Q2_INITIAL_STATE,
                                            example.Q2_STATE_AFTER_ONE_STEP)

    def test_cause_is_zero_norm(self):
        self.assertEqual(example._norm(example.Q2_INITIAL_STATE), 0.0)

    def test_fixed_version_returns_sentinel(self):
        naive, fixed = example.question_2_diagnose()
        self.assertTrue(naive.startswith("ZeroDivisionError"))
        self.assertIs(fixed, UNDEFINED)

    def test_naive_and_fixed_agree_on_normal_input(self):
        a, b = [0.2, -0.1, 0.4], [0.1, 0.3, 0.2]
        self.assertAlmostEqual(example.naive_cosine_similarity(a, b),
                               cosine_similarity(a, b), places=12)


class Question3Policy(unittest.TestCase):
    """Q3: skip zero vectors; scoring them as 0.0 returns a meaningless match."""

    def setUp(self):
        self.results = example.question_3_policy()

    def test_skip_returns_best_comparable_entry(self):
        key, score = self.results["skip"]
        self.assertEqual(key, "opposite")
        self.assertAlmostEqual(score, -1.0, places=12)

    def test_score_zero_wrongly_picks_padding(self):
        self.assertEqual(self.results["score_zero"], ("padding", 0.0))

    def test_raise_stops_the_lookup(self):
        self.assertTrue(self.results["raise"].startswith("ValueError"))
        self.assertIn("padding", self.results["raise"])

    def test_skip_is_the_default(self):
        self.assertEqual(lookup(example.Q3_QUERY, example.Q3_TABLE),
                         self.results["skip"])


class FreshProcessTest(unittest.TestCase):
    def test_cli_runs_in_fresh_process(self):
        out = subprocess.run([sys.executable, "example.py"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("[1,0] vs [1,0]: 1.0", out)
        self.assertIn("[1,0] vs [0,1]: 0.0", out)
        self.assertIn("[0,0] vs [1,0]: None", out)
        self.assertIn("= 0.96", out)
        self.assertIn("score_zero: ('padding', 0.0)", out)


if __name__ == "__main__":
    unittest.main()
