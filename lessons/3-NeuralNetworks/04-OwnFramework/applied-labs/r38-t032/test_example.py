"""Unit tests for Applied Lab R38-T032: Single Perceptron Update with Zero-Score Tie Rule."""

import unittest

from example import compute_score, perceptron_step, predict


class TestPerceptronStep(unittest.TestCase):
    """Test suite covering normal, boundary, and error cases for single perceptron updates."""

    def test_assignment_contract_fixture(self):
        """Weights [0,0], bias 0, input [1,2], target 1: update gives weights [1,2], bias 1."""
        w = [0.0, 0.0]
        b = 0.0
        x = [1.0, 2.0]
        target = 1
        lr = 1.0

        new_state, initial_pred, error = perceptron_step(w, b, x, target, lr)

        self.assertEqual(initial_pred, 0, "Initial prediction with score 0 must be 0 (tie rule)")
        self.assertEqual(error, 1)
        self.assertEqual(new_state.weights, [1.0, 2.0])
        self.assertEqual(new_state.bias, 1.0)

    def test_zero_score_tie_rule_boundary(self):
        """A linear score of exactly 0.0 must classify as 0; slightly positive as 1."""
        # Exact zero: w=[1, -1], b=0, x=[2, 2] -> z = 2 - 2 + 0 = 0.0
        w = [1.0, -1.0]
        b = 0.0
        x_tie = [2.0, 2.0]
        self.assertEqual(compute_score(w, b, x_tie), 0.0)
        self.assertEqual(predict(w, b, x_tie), 0)

        # Epsilon positive: w=[0, 0], b=1e-7, x=[0, 0] -> z > 0 -> 1
        self.assertEqual(predict([0.0, 0.0], 1e-7, [0.0, 0.0]), 1)

        # Epsilon negative: w=[0, 0], b=-1e-7, x=[0, 0] -> z < 0 -> 0
        self.assertEqual(predict([0.0, 0.0], -1e-7, [0.0, 0.0]), 0)

    def test_negative_update_step(self):
        """When target is 0 and prediction is 1, parameters decrease."""
        w = [1.0, 1.0]
        b = 0.0
        x = [2.0, 3.0]  # z = 2 + 3 + 0 = 5 > 0 -> pred = 1
        target = 0
        lr = 0.5

        new_state, initial_pred, error = perceptron_step(w, b, x, target, lr)

        self.assertEqual(initial_pred, 1)
        self.assertEqual(error, -1)
        # w' = [1 - 0.5*2, 1 - 0.5*3] = [0.0, -0.5]
        self.assertEqual(new_state.weights, [0.0, -0.5])
        # b' = 0 - 0.5*1 = -0.5
        self.assertEqual(new_state.bias, -0.5)

    def test_correct_prediction_no_update(self):
        """When initial prediction matches target, no weights or bias change."""
        w = [1.0, 2.0]
        b = 1.0
        x = [1.0, 1.0]  # z = 1 + 2 + 1 = 4 > 0 -> pred = 1
        target = 1
        lr = 1.0

        new_state, initial_pred, error = perceptron_step(w, b, x, target, lr)

        self.assertEqual(initial_pred, 1)
        self.assertEqual(error, 0)
        self.assertEqual(new_state.weights, [1.0, 2.0])
        self.assertEqual(new_state.bias, 1.0)

    def test_dimension_mismatch_raises(self):
        """Weights and input dimensions must match."""
        with self.assertRaises(ValueError):
            perceptron_step([1.0, 0.0], 0.0, [1.0, 2.0, 3.0], 1)

    def test_invalid_target_raises(self):
        """Targets must be binary {0, 1}."""
        with self.assertRaises(ValueError):
            perceptron_step([1.0, 0.0], 0.0, [1.0, 2.0], 2)

    def test_invalid_learning_rate_raises(self):
        """Learning rate must be > 0."""
        with self.assertRaises(ValueError):
            perceptron_step([1.0, 0.0], 0.0, [1.0, 2.0], 1, learning_rate=0.0)
        with self.assertRaises(ValueError):
            perceptron_step([1.0, 0.0], 0.0, [1.0, 2.0], 1, learning_rate=-0.5)


if __name__ == "__main__":
    unittest.main()
