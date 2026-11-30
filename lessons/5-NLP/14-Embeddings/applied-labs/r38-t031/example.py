"""Applied Lab R38-T031: Cosine-Similarity Lookup for Embeddings.

This module provides a minimal, self-contained implementation of cosine similarity
for embedding vectors with explicit handling for zero-magnitude vectors.

In NLP embeddings, semantic similarity between concepts is frequently measured using
cosine similarity (the normalized dot product). When an embedding vector has zero norm
(e.g., an uninitialized token or an empty representation), cosine similarity is mathematically
undefined (division by zero). This implementation returns an explicit documented sentinel (None)
rather than raising an unhandled ZeroDivisionError.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# Documented undefined-result sentinel for zero-magnitude vectors
UNDEFINED_SENTINEL: Any = None


def vector_norm(vec: Sequence[float]) -> float:
    """Compute the Euclidean (L2) norm of a vector."""
    return math.sqrt(sum(x * x for x in vec))


def dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute the dot product of two vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Dimension mismatch: len(vec_a)={len(vec_a)} != len(vec_b)={len(vec_b)}"
        )
    return sum(a * b for a, b in zip(vec_a, vec_b))


def cosine_similarity(
    vec_a: Sequence[float],
    vec_b: Sequence[float],
    sentinel: Any = UNDEFINED_SENTINEL,
) -> float | Any:
    """Compute cosine similarity between two embedding vectors.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector.
        sentinel: Value returned when either vector has zero magnitude (norm == 0).
                  Defaults to UNDEFINED_SENTINEL (None).

    Returns:
        Cosine similarity in range [-1.0, 1.0], or sentinel if undefined.

    Examples:
        >>> cosine_similarity([1, 0], [1, 0])
        1.0
        >>> cosine_similarity([1, 0], [0, 1])
        0.0
        >>> cosine_similarity([0, 0], [1, 0]) is None
        True
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Dimension mismatch: len(vec_a)={len(vec_a)} != len(vec_b)={len(vec_b)}"
        )

    norm_a = vector_norm(vec_a)
    norm_b = vector_norm(vec_b)

    # Explicit handling for zero vectors
    if norm_a == 0.0 or norm_b == 0.0:
        return sentinel

    cos_sim = dot_product(vec_a, vec_b) / (norm_a * norm_b)
    # Clamp small floating point rounding issues into [-1.0, 1.0]
    return max(-1.0, min(1.0, cos_sim))


def lookup_most_similar(
    query_vector: Sequence[float],
    candidates: dict[str, Sequence[float]],
) -> list[tuple[str, float | Any]]:
    """Rank candidate items by cosine similarity to query_vector."""
    results = []
    for label, vector in candidates.items():
        sim = cosine_similarity(query_vector, vector)
        results.append((label, sim))

    # Sort valid scores descending, placing undefined sentinels at the end
    results.sort(
        key=lambda item: (item[1] is not None, item[1] if item[1] is not None else -999.0),
        reverse=True,
    )
    return results


def run_demo() -> int:
    """Run demonstration fixtures."""
    fixtures = [
        ("Identical [1, 0] vs [1, 0]", [1.0, 0.0], [1.0, 0.0]),
        ("Orthogonal [1, 0] vs [0, 1]", [1.0, 0.0], [0.0, 1.0]),
        ("Zero vector [0, 0] vs [1, 0]", [0.0, 0.0], [1.0, 0.0]),
        ("Opposite [1, 0] vs [-1, 0]", [1.0, 0.0], [-1.0, 0.0]),
    ]

    print("=== R38-T031: Cosine-Similarity Lookup Concept Example ===")
    for desc, u, v in fixtures:
        score = cosine_similarity(u, v)
        print(f"{desc} -> similarity = {score}")
    return 0


if __name__ == "__main__":
    run_demo()
