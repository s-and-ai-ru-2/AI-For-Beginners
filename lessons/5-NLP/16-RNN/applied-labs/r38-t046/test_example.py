"""Checks for the R38-T046 cosine-similarity lookup.

Run from the repository root:
    python3 -m unittest discover -s lessons/5-NLP/16-RNN/applied-labs/r38-t046 -p "test_*.py"
"""

import math
import os
import subprocess
import sys
import unittest

import example
from example import UNDEFINED, cosine_similarity, lookup, lookup_prenormalized, normalize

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
        self.assertIs(cosine_similarity([0.0, 0.0], [0.0, 0.0]), UNDEFINED)


class NormalCases(unittest.TestCase):
    def test_opposite_vectors_give_minus_one(self):
        # sqrt(5) * sqrt(5) is not exactly 5 in floating point, so compare
        # approximately; the exact cases are covered in ContractTests.
        self.assertAlmostEqual(cosine_similarity([1, 2], [-1, -2]), -1.0, places=12)

    def test_scale_does_not_matter(self):
        self.assertAlmostEqual(cosine_similarity([1, 1], [5, 5]), 1.0, places=12)

    def test_45_degrees(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 1]), 1 / math.sqrt(2), places=12)

    def test_result_stays_in_range(self):
        v = [0.1, 0.2, 0.3]
        s = cosine_similarity(v, v)
        self.assertLessEqual(s, 1.0)
        self.assertGreaterEqual(s, -1.0)

    def test_lookup_picks_closest_direction(self):
        table = {"cat": [1.0, 0.1], "car": [0.0, 1.0], "zero": [0.0, 0.0]}
        key, score = lookup([2.0, 0.0], table)
        self.assertEqual(key, "cat")
        self.assertGreater(score, 0.99)

    def test_lookup_skips_zero_entries_and_handles_zero_query(self):
        self.assertEqual(lookup([1, 0], {"z": [0, 0]}), (None, UNDEFINED))
        self.assertEqual(lookup([0, 0], {"a": [1, 0]}), (None, UNDEFINED))

    def test_normalize_gives_unit_length(self):
        self.assertAlmostEqual(math.hypot(*normalize([3, 4])), 1.0, places=12)
        self.assertIs(normalize([0, 0]), UNDEFINED)


class FailureCases(unittest.TestCase):
    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1, 0, 0])

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity([], [])

    def test_non_finite_values(self):
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cosine_similarity([bad, 0], [1, 0])

    def test_non_numeric_values(self):
        for bad in ("1", None, True):
            with self.assertRaises(ValueError):
                cosine_similarity([bad, 0], [1, 0])


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.rows = example.run_experiment()

    def test_three_configurations(self):
        self.assertEqual([r["dim"] for r in self.rows], [2, 16, 128])

    def test_both_strategies_agree(self):
        for r in self.rows:
            self.assertEqual(r["top1_agreement"], 1.0, r)
            self.assertLess(r["max_abs_score_diff"], 1e-12, r)

    def test_experiment_is_deterministic(self):
        self.assertEqual(self.rows, example.run_experiment())

    def test_operation_counts(self):
        # Hand-computed for 8 entries, 5 queries, dim 2:
        # direct = 5 * 8 * (3*2 + 2) = 320
        # prenorm = 8*2*2 + 5 * (2*2 + 8*2) = 32 + 100 = 132
        self.assertEqual(example.multiplications_direct(8, 5, 2), 320)
        self.assertEqual(example.multiplications_prenormalized(8, 5, 2), 132)

    def test_tradeoff_prenormalizing_wins_for_a_batch(self):
        for r in self.rows:
            self.assertLess(r["mults_prenormalized"], r["mults_direct"], r)

    def test_tradeoff_prenormalizing_loses_for_one_large_query(self):
        # With a single query the one-off normalization is not repaid:
        # 8 entries, dim 128: direct 3088 < prenorm 3328.
        self.assertEqual(example.multiplications_direct(8, 1, 128), 3088)
        self.assertEqual(example.multiplications_prenormalized(8, 1, 128), 3328)


class FreshProcessTest(unittest.TestCase):
    def test_cli_runs_in_fresh_process(self):
        out = subprocess.run([sys.executable, "example.py"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("[1,0] vs [1,0]: 1.0", out)
        self.assertIn("[1,0] vs [0,1]: 0.0", out)
        self.assertIn("[0,0] vs [1,0]: None", out)


if __name__ == "__main__":
    unittest.main()
