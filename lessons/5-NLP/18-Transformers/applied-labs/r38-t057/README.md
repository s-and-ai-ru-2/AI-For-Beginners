
# R38-T057: Cosine Similarity Lookup

## Objective

This lab demonstrates how cosine similarity compares two small embedding vectors. It uses locally created vectors and Python's standard library.

## How It Works

Cosine similarity measures the angle between two vectors.

The formula is:

cosine similarity = (A · B) / (|A| × |B|)

Where:

- A · B is the dot product.
- |A| is the magnitude of vector A.
- |B| is the magnitude of vector B.

### Step-by-Step Example

Consider these vectors:

A = [1, 0]

B = [1, 0]

**Step 1: Calculate the dot product**

(1 × 1) + (0 × 0) = 1

**Step 2: Calculate magnitudes**

Magnitude of A = √(1² + 0²) = 1

Magnitude of B = √(1² + 0²) = 1

**Step 3: Calculate cosine similarity**

1 / (1 × 1) = 1.0

The vectors point in the same direction, so their cosine similarity is 1.0.

## Worked Examples

| Vector A | Vector B | Expected Output | Explanation |
|---|---|---:|---|
| [1, 0] | [1, 0] | 1.0 | Same direction |
| [1, 0] | [0, 1] | 0.0 | Perpendicular directions |
| [0, 0] | [1, 0] | None | Undefined because one vector is zero |

## Zero Vector Handling

Cosine similarity is undefined if either vector has zero magnitude because the formula would require division by zero.

This implementation returns `None` when either vector is a zero vector.

## Dimension Validation

Both vectors must have the same number of elements. Otherwise, the function raises a `ValueError`.

## Running the Example

From the repository root, run:

```bash
python3 lessons/5-NLP/18-Transformers/applied-labs/r38-t057/example.py
```

## Running Tests

Run the regression tests using:

```bash
python3 -m unittest discover -s lessons/5-NLP/18-Transformers/applied-labs/r38-t057 -p "test_*.py"
```

The tests cover identical vectors, perpendicular vectors, zero vectors, and vectors with different dimensions.

## Scope and Limitations

This is a small local demonstration using manually created vectors. It does not download or generate embeddings using an AI model. It does not implement Transformer attention or perform actual semantic search.
