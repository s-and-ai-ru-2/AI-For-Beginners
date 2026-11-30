import math


def cosine_similarity(vector_a, vector_b):
    if vector_a is None or vector_b is None:
        raise ValueError("Both vectors must be provided.")

    if len(vector_a) == 0 or len(vector_b) == 0:
        raise ValueError("Vectors cannot be empty.")

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same length.")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return None

    return dot_product / (magnitude_a * magnitude_b)


def main():
    print("Cosine Similarity Demo")

    # Demonstrate missing input and recovery
    try:
        cosine_similarity([1, 0], None)
    except ValueError as error:
        print("Input error:", error)
        print("Recovering with valid vectors...")

    # Valid examples
    similarity_same = cosine_similarity([1, 0], [1, 0])
    similarity_orthogonal = cosine_similarity([1, 0], [0, 1])

    # Zero vector case
    similarity_zero = cosine_similarity([1, 0], [0, 0])

    print("Same direction:", similarity_same)
    print("Perpendicular vectors:", similarity_orthogonal)
    print("Zero vector:", similarity_zero)


if __name__ == "__main__":
    main()