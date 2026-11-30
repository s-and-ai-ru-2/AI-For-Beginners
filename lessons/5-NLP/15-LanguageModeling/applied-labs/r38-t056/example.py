
from math import sqrt
from typing import Optional, Sequence


def cosine_similarity_baseline(
    vector_a: Sequence[float],
    vector_b: Sequence[float]
) -> Optional[float]:
    """Original implementation before refactoring."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    magnitude_a = sqrt(sum(x ** 2 for x in vector_a))
    magnitude_b = sqrt(sum(x ** 2 for x in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return None

    product = sum(a * b for a, b in zip(vector_a, vector_b))
    return product / (magnitude_a * magnitude_b)


def dot_product(
    vector_a: Sequence[float],
    vector_b: Sequence[float]
) -> float:
    """Calculate the dot product of two vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    return sum(a * b for a, b in zip(vector_a, vector_b))


def cosine_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float]
) -> Optional[float]:
    """Refactored cosine similarity implementation."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    magnitude_a = sqrt(sum(x ** 2 for x in vector_a))
    magnitude_b = sqrt(sum(x ** 2 for x in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return None

    return dot_product(vector_a, vector_b) / (
        magnitude_a * magnitude_b
    )


if __name__ == "__main__":
    examples = [
        ([1, 0], [1, 0]),
        ([1, 0], [0, 1]),
        ([0, 0], [1, 0]),
    ]

    for vector_a, vector_b in examples:
        result = cosine_similarity(vector_a, vector_b)
        print(f"{vector_a} vs {vector_b} -> {result}")

