# Applied lab R38-T046: cosine-similarity lookup (evaluation experiment)

A small, standard-library-only example for the [Recurrent Neural Networks](../../README.md) lesson.

## How this connects to the lesson

An RNN reads **embedding vectors** X<sub>i</sub> and carries a **state vector** S<sub>i</sub> from step to step. To ask whether two such vectors "mean the same thing", we compare their **directions**, not their lengths:

```
cos(a, b) = (a · b) / (|a| · |b|)
```

- **Dot product** (`a · b`) measures how much the vectors line up.
- **Normalization** (dividing by the norms `|a|`, `|b|`) removes the effect of length, so `[1, 1]` and `[5, 5]` count as identical.
- **Zero norm:** a vector of all zeros has no direction. The formula would divide by zero, so this example returns a documented sentinel, `UNDEFINED` (which is `None`), and does not return a made-up number.

**Where the simplification stops:** the vectors here are tiny, hand-written or seeded random numbers. They are **not trained embeddings and not real RNN hidden states**. The results say nothing about how well any real model works. There is no RNN in this example; it shows only the vector comparison that is used on RNN inputs and outputs.

## Prerequisites

Python 3 (standard library only). No model download, GPU, internet access or paid service.

## Run it

From the repository root:

```bash
python3 lessons/5-NLP/16-RNN/applied-labs/r38-t046/example.py
python3 -m unittest discover -s lessons/5-NLP/16-RNN/applied-labs/r38-t046 -p "test_*.py"
```

Expected output of `example.py`:

```
Contract (UNDEFINED sentinel is None):
  [1,0] vs [1,0]: 1.0
  [1,0] vs [0,1]: 0.0
  [0,0] vs [1,0]: None

Evaluation experiment (synthetic seeded vectors, seed=46):
   dim top1_agree   max_diff  mults_direct  mults_prenorm
     2       1.00    0.0e+00           320            132
    16       1.00    1.1e-16          2000           1056
   128       1.00    0.0e+00         15440           8448
```

The test run should report `Ran 21 tests` and `OK`, and exit with status 0.

## Contract

| Input | Result |
|---|---|
| `[1,0]` vs `[1,0]` | `1.0` |
| `[1,0]` vs `[0,1]` | `0.0` |
| either vector all zeros | `UNDEFINED` (`None`) |
| different lengths, empty, NaN/inf, non-numeric (including `True`/`False`) | `ValueError` |

`lookup(query, table)` returns the `(key, score)` of the most similar entry. It skips zero-norm entries and returns `(None, UNDEFINED)` if nothing can be compared.

## Evaluation experiment

**Question:** a lookup table can be searched in two ways.

1. **Direct:** compute the full cosine formula for every (query, entry) pair.
2. **Pre-normalized:** divide every table vector by its length once, up front. After that, each comparison is just a dot product.

Do the two give the same answers, and what does each cost?

**Setup:** three controlled vector sizes (dim = 2, 16, 128). Each uses 8 table entries and 5 queries, drawn from `random.Random(46)` Gaussian noise (synthetic, not embeddings).

**Metrics:**

- **Correctness:** top-1 key agreement between the two methods, and the largest absolute score difference.
- **Cost:** the number of multiplications and divisions. This is counted exactly from the algorithm, so it is the same on every machine (wall-clock timing would not be).

**Result:**

- **Correctness:** both methods agree on the top-1 key in 100% of queries at every size. Scores differ by at most about 1e-16, which is ordinary floating-point rounding.
- **Cost:** with a batch of 5 queries, pre-normalizing needs about half the multiplications (for example, 8,448 vs 15,440 at dim 128).
- **The trade-off:** the up-front normalization has to be paid for. With a **single** query at dim 128, pre-normalizing is *more* expensive (3,328 vs 3,088), because the setup cost is never repaid. Normalize once when you will run many lookups against the same table; compute directly for a one-off comparison.

The tests check both sides of this trade-off, and that the experiment gives the same result on every run.

## What the tests cover

- **Normal:** identical, orthogonal, opposite, scaled and 45° vectors; lookup chooses the closest direction.
- **Boundary:** zero vectors return the sentinel; scores stay within [-1, 1]; zero entries in a lookup table are skipped.
- **Failure:** length mismatch, empty input, NaN/inf and non-numeric values raise `ValueError`.
- **Fresh process:** `example.py` is run in a new Python interpreter, and its printed output is checked.

If you change an expected value (for example, assert that `[1,0]` vs `[0,1]` gives `1.0`), the suite fails with a non-zero exit code.
