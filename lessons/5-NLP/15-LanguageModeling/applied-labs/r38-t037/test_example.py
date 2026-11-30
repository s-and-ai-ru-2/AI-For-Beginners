import unittest
from example import cosine_similarity


class TestCosineSimilarity(unittest.TestCase):

    def test_same_direction(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)

    def test_perpendicular(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_zero_vector(self):
        self.assertIsNone(cosine_similarity([1, 0], [0, 0]))

    def test_missing_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], None)

    def test_empty_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity([], [1, 0])

    def test_different_lengths(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1, 0, 1])


if __name__ == "__main__":
    unittest.main()