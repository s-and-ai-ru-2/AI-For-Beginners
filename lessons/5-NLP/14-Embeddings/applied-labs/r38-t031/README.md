# Applied Lab R38-T031: Cosine-Similarity Lookup for Embeddings

## Overview & Lesson Connection
This applied lab complements [Lesson 14: Embeddings](../../README.md) by implementing a runnable, pure-Python example of **cosine similarity** for embedding vector comparison.

In natural language processing, embeddings map discrete vocabulary tokens into a continuous geometric space where angular proximity reflects semantic relatedness. Given two embedding vectors $\mathbf{u}$ and $\mathbf{v}$:

$$\text{cosine\_similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

### Zero-Norm Boundary Policy
When an embedding vector is zero ($\|\mathbf{u}\| = 0$, such as an uninitialized token or masked embedding), division by zero occurs. Rather than allowing an uncaught runtime exception, this implementation explicitly returns a documented sentinel value (`None`).

## Contract & Fixtures

| Input $\mathbf{u}$ | Input $\mathbf{v}$ | Expected Output | Concept Illustrated |
| :--- | :--- | :--- | :--- |
| `[1, 0]` | `[1, 0]` | `1.0` | Maximum similarity (identical direction) |
| `[1, 0]` | `[0, 1]` | `0.0` | Orthogonal vectors (no semantic correlation) |
| `[1, 0]` | `[-1, 0]` | `-1.0` | Opposite vectors |
| `[0, 0]` | `[1, 0]` | `None` (`UNDEFINED_SENTINEL`) | Zero-magnitude vector boundary case |

## Limitations & Scope
- **Pure Local Fixture**: Uses Python 3 standard library (`math`, `typing`).
- **No Heavy Dependencies**: No pretrained neural models, Word2Vec binaries, GPU, or cloud APIs required.
- **Scope**: Illustrates vector normalization and distance metrics at the core of semantic search.

## Running Tests & Invocation

```bash
# Run standalone demo
python3 lessons/5-NLP/14-Embeddings/applied-labs/r38-t031/example.py

# Run unit tests via discovery
python3 -m unittest discover -s lessons/5-NLP/14-Embeddings/applied-labs/r38-t031 -p "test_*.py"
```
