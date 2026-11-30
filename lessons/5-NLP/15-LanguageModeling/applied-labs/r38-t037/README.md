# R38-T037: Cosine Similarity Lookup — Failure & Recovery

## Objective
This lab demonstrates cosine similarity between two vectors. It also handles invalid input and zero vectors safely.

## How it works
Cosine similarity measures how similar the directions of two vectors are.

- `1.0` means the vectors point in the same direction.
- `0.0` means the vectors are perpendicular.
- `-1.0` means the vectors point in opposite directions.

The program calculates the dot product and vector magnitudes using Python's built-in `math` module.

## Failure Handling
The program handles missing vectors by raising a `ValueError`. The error is caught in the main function, and execution recovers by continuing with valid vectors.

Empty vectors and vectors of different lengths are also rejected.

## Zero Vector
Cosine similarity is undefined when either vector has zero magnitude. In this lab, the function returns `None` for the zero-vector case.

## Run the Example

```bash
python3 example.py
```

## Run the Tests

```bash
python3 -m unittest test_example.py
```

## Expected Output

```text
Cosine Similarity Demo
Input error: Both vectors must be provided.
Recovering with valid vectors...
Same direction: 1.0
Perpendicular vectors: 0.0
Zero vector: None
```

## Testing
The unit tests verify:
- Same-direction vectors
- Perpendicular vectors
- Zero vector handling
- Missing vector handling
- Empty vector handling
- Different vector lengths


## Applied Lab: Cosine Similarity Lookup — Failure & Recovery

This local lab demonstrates cosine similarity between vectors, handling invalid inputs, recovering from errors, and safely handling zero vectors.

[Open R38-T037 Lab](applied-labs/r38-t037/README.md)