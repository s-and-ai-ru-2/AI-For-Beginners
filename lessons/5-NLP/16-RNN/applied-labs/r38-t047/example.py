"""Cosine-similarity lookup: scenario assessment (R38-T047).

Teaching example for lessons/5-NLP/16-RNN. An RNN reads embedding vectors
X_i and carries a state vector S_i; the initial state S_0 is usually all
zeros. Cosine similarity compares two such vectors by direction.

Contract
--------
* ``cosine_similarity([1, 0], [1, 0]) == 1.0``
* ``cosine_similarity([1, 0], [0, 1]) == 0.0``
* If either vector has zero norm, the angle is undefined and the function
  returns the sentinel ``UNDEFINED`` (which is ``None``).
* Different lengths, empty vectors, and non-finite or non-numeric
  components raise ``ValueError``.

The file also holds the code behind the three applied questions in
README.md (predict an output, diagnose a failure, choose a boundary policy).

All vectors are tiny hand-written fixtures. They are NOT trained embeddings
or real RNN states; nothing here measures a real model.
Run ``python3 example.py`` to print the contract and the three answers.
"""

import math

UNDEFINED = None
"""Sentinel returned when cosine similarity is undefined (a zero-norm vector)."""

ZERO_POLICIES = ("skip", "score_zero", "raise")


def _validate(vector, name):
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError(f"{name} must be a non-empty list or tuple of numbers")
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"{name} contains a non-numeric value: {x!r}")
        if not math.isfinite(x):
            raise ValueError(f"{name} contains a non-finite value: {x!r}")


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(math.fsum(x * x for x in a))


def cosine_similarity(a, b):
    """Return cos(angle) between a and b, or UNDEFINED if either has zero norm."""
    _validate(a, "a")
    _validate(b, "b")
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} != {len(b)}")
    na, nb = _norm(a), _norm(b)
    if na == 0.0 or nb == 0.0:
        return UNDEFINED
    return max(-1.0, min(1.0, _dot(a, b) / (na * nb)))


def naive_cosine_similarity(a, b):
    """A deliberately buggy version used in Question 2: no zero-norm check."""
    return _dot(a, b) / (_norm(a) * _norm(b))


def lookup(query, table, zero_policy="skip"):
    """Return (best_key, score) for the table entry most similar to query.

    zero_policy decides what happens when a similarity is UNDEFINED:
      "skip"       - ignore that entry (the policy this lab recommends)
      "score_zero" - pretend the similarity is 0.0
      "raise"      - raise ValueError
    Returns (None, UNDEFINED) if no entry can be compared. Ties keep the
    first key in the table's order.
    """
    if zero_policy not in ZERO_POLICIES:
        raise ValueError(f"unknown zero_policy: {zero_policy!r}")
    best_key, best_score = None, UNDEFINED
    for key, vec in table.items():
        score = cosine_similarity(query, vec)
        if score is UNDEFINED:
            if zero_policy == "skip":
                continue
            if zero_policy == "raise":
                raise ValueError(f"similarity with {key!r} is undefined (zero vector)")
            score = 0.0
        if best_score is UNDEFINED or score > best_score:
            best_key, best_score = key, score
    return best_key, best_score


# --- The three applied questions (answers are checked in test_example.py) --

Q1_A, Q1_B = [3, 4], [4, 3]
Q1_ANSWER = 24 / 25  # (3*4 + 4*3) / (5 * 5)

Q2_INITIAL_STATE = [0.0, 0.0, 0.0]  # S_0 of an RNN is commonly all zeros
Q2_STATE_AFTER_ONE_STEP = [0.2, -0.1, 0.4]

Q3_QUERY = [1.0, 0.0]
Q3_TABLE = {"opposite": [-1.0, 0.0], "padding": [0.0, 0.0]}


def question_1_predict():
    """Q1: what does cosine_similarity([3, 4], [4, 3]) return?"""
    return cosine_similarity(Q1_A, Q1_B)


def question_2_diagnose():
    """Q2: why does the naive version crash on S_0, and what does the fix return?"""
    try:
        naive_cosine_similarity(Q2_INITIAL_STATE, Q2_STATE_AFTER_ONE_STEP)
        naive = "no error"
    except ZeroDivisionError as exc:
        naive = f"ZeroDivisionError: {exc}"
    fixed = cosine_similarity(Q2_INITIAL_STATE, Q2_STATE_AFTER_ONE_STEP)
    return naive, fixed


def question_3_policy():
    """Q3: which zero-vector policy should lookup() use? Compare all three."""
    results = {}
    for policy in ZERO_POLICIES:
        try:
            results[policy] = lookup(Q3_QUERY, Q3_TABLE, zero_policy=policy)
        except ValueError as exc:
            results[policy] = f"ValueError: {exc}"
    return results


def main():
    print("Contract (UNDEFINED sentinel is None):")
    print(f"  [1,0] vs [1,0]: {cosine_similarity([1, 0], [1, 0])}")
    print(f"  [1,0] vs [0,1]: {cosine_similarity([1, 0], [0, 1])}")
    print(f"  [0,0] vs [1,0]: {cosine_similarity([0, 0], [1, 0])}")
    print()
    print(f"Q1 predict:  cosine_similarity({Q1_A}, {Q1_B}) = {question_1_predict()}")
    naive, fixed = question_2_diagnose()
    print(f"Q2 diagnose: naive version -> {naive}; fixed version -> {fixed}")
    print("Q3 policy:")
    for policy, result in question_3_policy().items():
        print(f"  {policy:>10}: {result}")


if __name__ == "__main__":
    main()
