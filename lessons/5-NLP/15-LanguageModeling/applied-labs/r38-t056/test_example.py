import unittest
from example import (
    cosine_similarity,
    cosine_similarity_baseline,
    dot_product
)


class TestCosineSimilarity(unittest.TestCase):

    def test_identical_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([1, 0], [1, 0]), 1.0
        )

    def test_perpendicular_vectors(self):
        self.assertAlmostEqual(
            cosine_similarity([1, 0], [0, 1]), 0.0
        )

    def test_zero_vector(self):
        self.assertIsNone(cosine_similarity([0, 0], [1, 0]))

    def test_both_zero_vectors(self):
        self.assertIsNone(cosine_similarity([0, 0], [0, 0]))

    def test_mismatched_dimensions(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1, 0, 1])

    def test_dot_product(self):
        self.assertEqual(dot_product([1, 2], [3, 4]), 11)

    def test_baseline_and_refactored_equivalence(self):
        fixtures = [
            ([1, 0], [1, 0]),
            ([1, 0], [0, 1]),
            ([1, 2], [3, 4]),
            ([0, 0], [1, 0]),
            ([0, 0], [0, 0]),
        ]

        for vector_a, vector_b in fixtures:
            with self.subTest(a=vector_a, b=vector_b):
                self.assertEqual(
                    cosine_similarity_baseline(vector_a, vector_b),
                    cosine_similarity(vector_a, vector_b)
                )


if __name__ == "__main__":
    unittest.main()

