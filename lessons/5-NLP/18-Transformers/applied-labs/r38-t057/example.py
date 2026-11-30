from math import sqrt
from typing import Optional, Sequence


def cosine_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float]
) -> Optional[float]:
    """Calculate cosine similarity between two vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = sqrt(sum(x ** 2 for x in vector_a))
    magnitude_b = sqrt(sum(x ** 2 for x in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return None

    return dot_product / (magnitude_a * magnitude_b)


if __name__ == "__main__":
    examples = [
        ([1, 0], [1, 0]),
        ([1, 0], [0, 1]),
        ([0, 0], [1, 0]),
    ]

    for vector_a, vector_b in examples:
        result = cosine_similarity(vector_a, vector_b)
        print(f"{vector_a} vs {vector_b} -> {result}")