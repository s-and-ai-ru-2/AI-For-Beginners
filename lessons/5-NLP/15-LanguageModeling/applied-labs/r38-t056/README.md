# Cosine Similarity Between Embedding Vectors

## Objective

This lab demonstrates how cosine similarity compares two local embedding vectors. It also explains zero-vector handling and code refactoring.

## Connection to Language Modeling

Word2Vec and GloVe represent words as numerical vectors called embeddings.

Cosine similarity compares the direction of two vectors.

This lab uses manually created vectors to demonstrate the mathematical concept. It does not train or load an actual language model.

## Implementation

The example contains three functions:

- `cosine_similarity_baseline()`: Original implementation.
- `dot_product()`: Calculates the dot product of two vectors.
- `cosine_similarity()`: Refactored implementation using the dot product helper.

If either vector has zero magnitude, the function returns `None`, because cosine similarity is undefined for a zero vector.

Vectors with different dimensions raise a `ValueError`.

## Run the Example

From the repository root:

```bash
python3 lessons/5-NLP/15-LanguageModeling/applied-labs/r38-t056/example.py
```

## Expected Output

```text
[1, 0] vs [1, 0] -> 1.0
[1, 0] vs [0, 1] -> 0.0
[0, 0] vs [1, 0] -> None
```

## Run the Tests

```bash
python3 -m unittest discover -s lessons/5-NLP/15-LanguageModeling/applied-labs/r38-t056 -p "test_*.py"
```

The tests cover normal cases, zero vectors, mismatched dimensions, dot product calculation, and equivalence between the baseline and refactored implementations.

## Scope and Limitations

This is a local mathematical simulation using manually created vectors. It does not use a downloaded embedding model, external API, GPU, or specialized hardware.

The examples demonstrate cosine similarity, not the actual semantic quality of trained embeddings.