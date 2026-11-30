"""Unit tests for Applied Lab R38-T031: Cosine-Similarity Lookup."""

import math
import unittest

from example import (
    UNDEFINED_SENTINEL,
    cosine_similarity,
    dot_product,
    lookup_most_similar,
    vector_norm,
)


class TestCosineSimilarity(unittest.TestCase):
    """Test suite covering normal, boundary, and failure cases for cosine similarity."""

    def test_identical_vectors(self):
        """[1, 0] versus [1, 0] must give exactly 1.0."""
        vec1 = [1.0, 0.0]
        vec2 = [1.0, 0.0]
        result = cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(result, 1.0, places=6)

    def test_orthogonal_vectors(self):
        """[1, 0] versus [0, 1] must give exactly 0.0."""
        vec1 = [1.0, 0.0]
        vec2 = [0.0, 1.0]
        result = cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(result, 0.0, places=6)

    def test_zero_vector_sentinel(self):
        """A zero vector must return the documented undefined-result sentinel."""
        zero_vec = [0.0, 0.0]
        unit_vec = [1.0, 0.0]

        # First vector is zero
        self.assertIs(cosine_similarity(zero_vec, unit_vec), UNDEFINED_SENTINEL)
        # Second vector is zero
        self.assertIs(cosine_similarity(unit_vec, zero_vec), UNDEFINED_SENTINEL)
        # Both vectors are zero
        self.assertIs(cosine_similarity(zero_vec, zero_vec), UNDEFINED_SENTINEL)

    def test_opposite_vectors(self):
        """Vectors pointing in opposite directions should have similarity -1.0."""
        vec1 = [1.0, 0.0]
        vec2 = [-1.0, 0.0]
        result = cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(result, -1.0, places=6)

    def test_collinear_scaled_vectors(self):
        """Scaled positive vectors have cosine similarity 1.0."""
        vec1 = [3.0, 4.0]
        vec2 = [6.0, 8.0]
        result = cosine_similarity(vec1, vec2)
        self.assertAlmostEqual(result, 1.0, places=6)

    def test_dimension_mismatch_raises(self):
        """Passing vectors of unequal lengths should raise ValueError."""
        vec2d = [1.0, 2.0]
        vec3d = [1.0, 2.0, 3.0]
        with self.assertRaises(ValueError):
            cosine_similarity(vec2d, vec3d)

    def test_custom_sentinel(self):
        """Verify custom sentinel can be passed if callers need nan or custom object."""
        res = cosine_similarity([0.0, 0.0], [1.0, 0.0], sentinel=float("nan"))
        self.assertTrue(math.isnan(res))

    def test_candidate_lookup_ranking(self):
        """Test candidate ranking places most similar items first and zero vectors last."""
        query = [1.0, 0.0]
        candidates = {
            "identical": [2.0, 0.0],
            "orthogonal": [0.0, 5.0],
            "zero": [0.0, 0.0],
            "negative": [-1.0, 0.0],
        }
        ranked = lookup_most_similar(query, candidates)
        labels = [item[0] for item in ranked]
        self.assertEqual(labels[0], "identical")
        self.assertEqual(labels[-1], "zero")


if __name__ == "__main__":
    unittest.main()
