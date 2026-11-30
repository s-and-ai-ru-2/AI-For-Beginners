"""Cosine-similarity lookup over small local embedding vectors (R38-T046).

Teaching example for lessons/5-NLP/16-RNN. RNN cells consume embedding
vectors, and hidden states are vectors too; cosine similarity is the usual
way to ask "do these two vectors point the same way?".

Contract
--------
* ``cosine_similarity([1, 0], [1, 0]) == 1.0``
* ``cosine_similarity([1, 0], [0, 1]) == 0.0``
* If either vector has zero norm the angle is undefined, so the function
  returns the sentinel ``UNDEFINED`` (which is ``None``) instead of dividing
  by zero or inventing a number.
* Vectors of different length, empty vectors, and non-finite or non-numeric
  components raise ``ValueError``.

Everything here is pure Python standard library with hand-made or seeded
synthetic vectors. These are NOT trained embeddings: nothing in this file
says anything about the quality of a real model.

Run ``python3 example.py`` to print the contract demo and the evaluation
experiment.
"""

import math
import random

UNDEFINED = None
"""Sentinel returned when cosine similarity is undefined (a zero-norm vector)."""


def _validate(vector, name):
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple of numbers")
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"{name} contains a non-numeric value: {x!r}")
        if not math.isfinite(x):
            raise ValueError(f"{name} contains a non-finite value: {x!r}")


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(math.fsum(x * x for x in a))


def cosine_similarity(a, b):
    """Return cos(angle) between a and b, or UNDEFINED if either has zero norm."""
    _validate(a, "a")
    _validate(b, "b")
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} != {len(b)}")
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return UNDEFINED
    # Clamp: rounding can push the value a hair outside [-1, 1].
    return max(-1.0, min(1.0, dot(a, b) / (na * nb)))


def normalize(a):
    """Return a unit-length copy of a, or UNDEFINED for a zero vector."""
    _validate(a, "a")
    n = norm(a)
    if n == 0.0:
        return UNDEFINED
    return [x / n for x in a]


def lookup(query, table):
    """Return (best_key, score) of the table entry most similar to query.

    Entries whose similarity is UNDEFINED are skipped. If nothing is
    comparable (zero query, or every entry is zero) returns (None, UNDEFINED).
    Ties are broken by the first key in iteration order.
    """
    best_key, best_score = None, UNDEFINED
    for key, vec in table.items():
        score = cosine_similarity(query, vec)
        if score is UNDEFINED:
            continue
        if best_score is UNDEFINED or score > best_score:
            best_key, best_score = key, score
    return best_key, best_score


def lookup_prenormalized(query, unit_table):
    """Same as lookup(), but the table was normalized once in advance.

    With unit vectors, cosine similarity is just the dot product.
    """
    q = normalize(query)
    if q is UNDEFINED:
        return None, UNDEFINED
    best_key, best_score = None, UNDEFINED
    for key, unit in unit_table.items():
        if unit is UNDEFINED:
            continue
        score = max(-1.0, min(1.0, dot(q, unit)))
        if best_score is UNDEFINED or score > best_score:
            best_key, best_score = key, score
    return best_key, best_score


# --- Evaluation experiment -------------------------------------------------

EXPERIMENT_SEED = 46
EXPERIMENT_DIMS = (2, 16, 128)
TABLE_SIZE = 8
NUM_QUERIES = 5


def multiplications_direct(n_entries, n_queries, dim):
    """Multiplications/divisions done by lookup() for a whole query batch.

    Per (query, entry) pair: dim for the dot product, dim + dim for the two
    squared norms, and 2 for the product of norms and the final division.
    """
    return n_queries * n_entries * (3 * dim + 2)


def multiplications_prenormalized(n_entries, n_queries, dim):
    """Multiplications/divisions done by the normalize-once strategy.

    One-off cost: each table entry needs dim squares and dim divisions.
    Per query: normalize it (2 * dim), then dim per entry for the dot product.
    """
    setup = n_entries * 2 * dim
    per_query = 2 * dim + n_entries * dim
    return setup + n_queries * per_query


def synthetic_table(rng, n_entries, dim):
    """Seeded Gaussian vectors labelled w0..wN. Synthetic, not embeddings."""
    return {f"w{i}": [rng.gauss(0.0, 1.0) for _ in range(dim)] for i in range(n_entries)}


def run_experiment(seed=EXPERIMENT_SEED, dims=EXPERIMENT_DIMS,
                   n_entries=TABLE_SIZE, n_queries=NUM_QUERIES):
    """Compare the direct and pre-normalized lookups at three vector sizes.

    Correctness metric: top-1 key agreement and the largest absolute score
    difference between the two strategies. Cost metric: multiplication
    count (deterministic, unlike wall-clock time).
    """
    rng = random.Random(seed)
    rows = []
    for dim in dims:
        table = synthetic_table(rng, n_entries, dim)
        unit_table = {k: normalize(v) for k, v in table.items()}
        queries = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n_queries)]
        agree, max_diff = 0, 0.0
        for q in queries:
            k1, s1 = lookup(q, table)
            k2, s2 = lookup_prenormalized(q, unit_table)
            agree += k1 == k2
            max_diff = max(max_diff, abs(s1 - s2))
        rows.append({
            "dim": dim,
            "entries": n_entries,
            "queries": n_queries,
            "top1_agreement": agree / n_queries,
            "max_abs_score_diff": max_diff,
            "mults_direct": multiplications_direct(n_entries, n_queries, dim),
            "mults_prenormalized": multiplications_prenormalized(n_entries, n_queries, dim),
        })
    return rows


def contract_demo():
    return {
        "[1,0] vs [1,0]": cosine_similarity([1, 0], [1, 0]),
        "[1,0] vs [0,1]": cosine_similarity([1, 0], [0, 1]),
        "[0,0] vs [1,0]": cosine_similarity([0, 0], [1, 0]),
    }


def main():
    print("Contract (UNDEFINED sentinel is None):")
    for label, value in contract_demo().items():
        print(f"  {label}: {value}")
    print()
    print(f"Evaluation experiment (synthetic seeded vectors, seed={EXPERIMENT_SEED}):")
    header = f"  {'dim':>4} {'top1_agree':>10} {'max_diff':>10} {'mults_direct':>13} {'mults_prenorm':>14}"
    print(header)
    for r in run_experiment():
        print(f"  {r['dim']:>4} {r['top1_agreement']:>10.2f} {r['max_abs_score_diff']:>10.1e}"
              f" {r['mults_direct']:>13} {r['mults_prenormalized']:>14}")


if __name__ == "__main__":
    main()
