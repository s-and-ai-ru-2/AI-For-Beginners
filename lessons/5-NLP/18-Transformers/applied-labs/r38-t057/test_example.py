import unittest

from example import cosine_similarity


class TestCosineSimilarity(unittest.TestCase):

    # Normal case: same direction
    def test_identical_vectors(self):
        self.assertEqual(
            cosine_similarity([1, 0], [1, 0]),
            1.0
        )

    # Normal case: perpendicular vectors
    def test_perpendicular_vectors(self):
        self.assertEqual(
            cosine_similarity([1, 0], [0, 1]),
            0.0
        )

    # Boundary case: zero vector
    def test_zero_vector(self):
        self.assertIsNone(
            cosine_similarity([0, 0], [1, 0])
        )

    # Failure case: different dimensions
    def test_different_dimensions(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1, 0, 1])


if __name__ == "__main__":
    unittest.main()