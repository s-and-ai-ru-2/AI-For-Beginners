import unittest

from example import get_shape, normalize_batch


class TestNormalizeBatch(unittest.TestCase):

    def test_normalization_and_shape(self):
        batch = [[[0, 255], [128, 64]]]

        result = normalize_batch(batch)

        self.assertEqual(get_shape(result), (1, 2, 2))
        self.assertEqual(result[0][0][0], 0.0)
        self.assertEqual(result[0][0][1], 1.0)
        self.assertAlmostEqual(result[0][1][0], 128 / 255)
        self.assertAlmostEqual(result[0][1][1], 64 / 255)

    def test_boundary_values(self):
        batch = [[[0, 255]]]

        result = normalize_batch(batch)

        self.assertEqual(result, [[[0.0, 1.0]]])

    def test_negative_pixel(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 255"):
            normalize_batch([[[-1, 100]]])

    def test_pixel_above_255(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 255"):
            normalize_batch([[[100, 256]]])

    def test_invalid_pixel_type(self):
        with self.assertRaisesRegex(ValueError, "valid numbers"):
            normalize_batch([[[0, None]]])

    def test_empty_batch(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            normalize_batch([])

    def test_inconsistent_row_width(self):
        with self.assertRaisesRegex(ValueError, "same width"):
            normalize_batch([[[0, 255], [128]]])

    def test_multiple_images(self):
        batch = [
            [[0, 255], [128, 64]],
            [[10, 20], [30, 40]]
        ]

        result = normalize_batch(batch)

        self.assertEqual(get_shape(result), (2, 2, 2))
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()