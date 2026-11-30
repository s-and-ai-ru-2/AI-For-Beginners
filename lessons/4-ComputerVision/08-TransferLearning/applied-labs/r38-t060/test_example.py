
import unittest

from example import MeanImputer


class TestMeanImputer(unittest.TestCase):

    def test_training_mean_and_validation(self):
        imputer = MeanImputer()
        imputer.fit([2, None, 4])

        self.assertEqual(imputer.mean_, 3.0)
        self.assertEqual(imputer.transform([100, None]), [100, 3.0])

    def test_boundary_zero(self):
        imputer = MeanImputer()
        imputer.fit([0, 0])

        self.assertEqual(imputer.mean_, 0.0)
        self.assertEqual(imputer.transform([None, 0]), [0.0, 0])

    def test_all_missing_training_data(self):
        imputer = MeanImputer()

        with self.assertRaisesRegex(ValueError, "at least one number"):
            imputer.fit([None, None])

    def test_transform_before_fit(self):
        imputer = MeanImputer()

        with self.assertRaisesRegex(ValueError, "fitted before transform"):
            imputer.transform([10, None])

    def test_invalid_training_value(self):
        imputer = MeanImputer()

        with self.assertRaisesRegex(ValueError, "must be numbers or None"):
            imputer.fit([2, "invalid", 4])

    def test_invalid_validation_value(self):
        imputer = MeanImputer()
        imputer.fit([2, 4])

        with self.assertRaisesRegex(ValueError, "must be numbers or None"):
            imputer.transform([10, "invalid"])


if __name__ == "__main__":
    unittest.main()
