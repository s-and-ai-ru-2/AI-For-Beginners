# Applied lab R38-T047: cosine-similarity lookup (scenario assessment)

A small, standard-library-only example for the [Recurrent Neural Networks](../../README.md) lesson. It ends with three applied questions, and each answer is checked by a test.

## How this connects to the lesson

An RNN reads **embedding vectors** X<sub>i</sub> and passes a **state vector** S<sub>i</sub> from step to step. The first state, S<sub>0</sub>, is usually all zeros. Cosine similarity compares two vectors by direction:

```
cos(a, b) = (a · b) / (|a| · |b|)
```

- **Dot product** (`a · b`) measures how much the vectors line up.
- **Normalization** (dividing by `|a| · |b|`) removes the effect of length.
- **Zero norm:** an all-zeros vector, such as S<sub>0</sub> or a padding embedding, has no direction. This example returns a documented sentinel, `UNDEFINED` (which is `None`), and does not divide by zero.

**Where the simplification stops:** every vector here is a tiny hand-written fixture. They are **not trained embeddings and not states from a real RNN**, and no RNN is run. The lab teaches the vector comparison only, and says nothing about the accuracy of any real model.

## Prerequisites

Python 3 (standard library only). No model download, GPU, internet access or paid service.

## Run it

From the repository root:

```bash
python3 lessons/5-NLP/16-RNN/applied-labs/r38-t047/example.py
python3 -m unittest discover -s lessons/5-NLP/16-RNN/applied-labs/r38-t047 -p "test_*.py"
```

Expected output of `example.py`:

```
Contract (UNDEFINED sentinel is None):
  [1,0] vs [1,0]: 1.0
  [1,0] vs [0,1]: 0.0
  [0,0] vs [1,0]: None

Q1 predict:  cosine_similarity([3, 4], [4, 3]) = 0.96
Q2 diagnose: naive version -> ZeroDivisionError: division by zero; fixed version -> None
Q3 policy:
        skip: ('opposite', -1.0)
  score_zero: ('padding', 0.0)
       raise: ValueError: similarity with 'padding' is undefined (zero vector)
```

The test run should report `Ran 20 tests` and `OK`, and exit with status 0.

## Contract

| Input | Result |
|---|---|
| `[1,0]` vs `[1,0]` | `1.0` |
| `[1,0]` vs `[0,1]` | `0.0` |
| either vector all zeros | `UNDEFINED` (`None`) |
| different lengths, empty, NaN/inf, non-numeric (including `True`/`False`) | `ValueError` |

## Applied questions

Try answering each question before you read the answer.

### Q1. Predict an output

What does `cosine_similarity([3, 4], [4, 3])` return?

**Answer:** `0.96`

**Rationale:**
- Dot product: `3·4 + 4·3 = 24`.
- Both norms: `sqrt(9 + 16) = 5`.
- So `24 / (5 · 5) = 24/25 = 0.96`.

The vectors point in nearly the same direction, but are not identical.

**Check:** `Question1Predict` asserts the result, the dot product and both norms.

### Q2. Diagnose a failure

A classmate wrote `naive_cosine_similarity(a, b)` without the zero check. It crashes with `ZeroDivisionError` when comparing the RNN's initial state `S_0 = [0, 0, 0]` with the state after one step, `[0.2, -0.1, 0.4]`. Why?

**Answer:** S<sub>0</sub> has norm 0, so the denominator `|a| · |b|` is 0.

**Rationale:**
- A zero vector has no direction, so its angle to anything is undefined.
- Returning `0.0` would be wrong too, because it would claim the vectors are at right angles.
- The fix is to check for a zero norm first and return `UNDEFINED`.

**Check:** `Question2Diagnose` asserts four things:
- the naive version raises `ZeroDivisionError`
- `|S_0| = 0`
- the fixed version returns `None`
- both versions agree on non-zero input

### Q3. Choose a boundary policy

`lookup(query, table)` searches a table that contains a zero `padding` vector. Query: `[1, 0]`. Table: `{"opposite": [-1, 0], "padding": [0, 0]}`.

There are three possible policies for an undefined similarity:

| Policy | Result |
|---|---|
| `skip` | `("opposite", -1.0)` |
| `score_zero` | `("padding", 0.0)` |
| `raise` | `ValueError` |

Which should be the default?

**Answer:** `skip`

**Rationale:**
- `score_zero` treats "undefined" as "at right angles". In this table that is *higher* than −1, so the meaningless padding vector wins the lookup.
- `raise` is safe, but one padding row would stop every query.
- `skip` ignores entries that can't be compared, and still returns the best real match. Here that is a poor match (−1.0), and the score shows that honestly.
- If nothing can be compared, `skip` returns `(None, UNDEFINED)`.

**Check:** `Question3Policy` asserts all three results, and that `skip` is the default.

## What the tests cover

- **Normal:** identical, orthogonal, opposite and scaled vectors; lookup chooses the closest entry.
- **Boundary:** zero vectors return the sentinel; a lookup with nothing comparable returns `(None, UNDEFINED)`.
- **Failure:** length mismatch, empty input, NaN, text and booleans raise `ValueError`, as does an unknown policy name.
- **Questions:** one test class per question, as described above.
- **Fresh process:** `example.py` is run in a new Python interpreter, and its printed output is checked.

If you change an expected value (for example, assert that `[1,0]` vs `[0,1]` gives `1.0`), the suite fails with a non-zero exit code.
