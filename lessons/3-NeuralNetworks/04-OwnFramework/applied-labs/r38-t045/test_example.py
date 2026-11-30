import unittest

from example import local_example, train_once


class PerceptronTests(unittest.TestCase):
    def test_zero_score_predicts_zero_then_updates(self):
        self.assertEqual(
            train_once([0, 0], 0, 1, local_example),
            {"score": 0, "prediction": 0, "weights": [1, 2], "bias": 1},
        )

    def test_loads_once_and_keeps_weights_when_prediction_is_correct(self):
        calls = []

        def load_example():
            calls.append("load")
            return [1, 2], 1

        weights = [1, 2]
        self.assertEqual(
            train_once(weights, 1, 1, load_example),
            {"score": 6, "prediction": 1, "weights": [1, 2], "bias": 1},
        )
        self.assertEqual(calls, ["load"])
        self.assertEqual(weights, [1, 2])

    def test_false_positive_updates_downward(self):
        self.assertEqual(
            train_once([1, 1], 0, 0.5, lambda: ([1, 2], 0)),
            {"score": 3, "prediction": 1, "weights": [0.5, 0.0], "bias": -0.5},
        )

    def test_invalid_adapter_records_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "counts must match"):
            train_once([0, 0], 0, 1, lambda: ([1], 1))
        with self.assertRaisesRegex(ValueError, "target must be 0 or 1"):
            train_once([0, 0], 0, 1, lambda: ([1, 2], 2))
