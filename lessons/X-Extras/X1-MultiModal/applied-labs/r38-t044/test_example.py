import unittest

from example import evaluate


class EvaluationTests(unittest.TestCase):
    def test_worked_example(self):
        self.assertEqual(
            evaluate([1, 1, 0, 0], [1, 0, 1, 0]),
            {"TP": 1, "FN": 1, "FP": 1, "TN": 1, "precision": 0.5, "recall": 0.5},
        )

    def test_actual_and_predicted_order(self):
        self.assertEqual(
            evaluate([1, 1, 0], [1, 0, 0]),
            {"TP": 1, "FN": 1, "FP": 0, "TN": 1, "precision": 1.0, "recall": 0.5},
        )

    def test_zero_denominator_policy(self):
        self.assertEqual(evaluate([1, 0], [0, 0])["precision"], 0.0)
        self.assertEqual(evaluate([0, 0], [1, 0])["recall"], 0.0)
        self.assertEqual(
            evaluate([], []),
            {"TP": 0, "FN": 0, "FP": 0, "TN": 0, "precision": 0.0, "recall": 0.0},
        )

    def test_invalid_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            evaluate([1], [])
        for actual, predicted in [([2], [0]), ([0], [-1])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                    evaluate(actual, predicted)
