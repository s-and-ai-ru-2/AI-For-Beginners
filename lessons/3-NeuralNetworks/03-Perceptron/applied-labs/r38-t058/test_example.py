import unittest

from example import perceptron_step


class TestPerceptronStep(unittest.TestCase):

    def test_expected_update(self):
        prediction, score, weights, bias = perceptron_step(
            [0, 0], 0, [1, 2], 1, 1
        )
        self.assertEqual(prediction, 0)
        self.assertEqual(score, 0)
        self.assertEqual(weights, [1, 2])
        self.assertEqual(bias, 1)

    def test_zero_score_tie_rule(self):
        prediction, score, weights, bias = perceptron_step(
            [0, 0], 0, [1, 2], 0, 1
        )
        self.assertEqual(score, 0)
        self.assertEqual(prediction, 0)
        self.assertEqual(weights, [0, 0])
        self.assertEqual(bias, 0)

    def test_missing_input_value(self):
        with self.assertRaisesRegex(
            ValueError, "Input must contain valid numbers"
        ):
            perceptron_step([0, 0], 0, [1, None], 1, 1)

    def test_wrong_vector_dimensions(self):
        with self.assertRaisesRegex(
            ValueError, "Weights must contain exactly 2 numbers"
        ):
            perceptron_step([0], 0, [1, 2], 1, 1)

    def test_invalid_target(self):
        with self.assertRaisesRegex(
            ValueError, "Target must be 0 or 1"
        ):
            perceptron_step([0, 0], 0, [1, 2], 2, 1)


if __name__ == "__main__":
    unittest.main()