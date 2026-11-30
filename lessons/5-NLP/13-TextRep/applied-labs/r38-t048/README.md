# Applied lab R38-T048: token-budget preflight (failure and recovery)

A small, standard-library-only example for the [Representing Text as Tensors](../../README.md) lesson.

## How this connects to the lesson

The lesson explains that text must first be split into **tokens** before it can become a tensor. A model can only take a limited number of tokens, so a program should check the length **before** sending text. That check is called a *preflight*. It reports exactly what was kept and what was cut, so nothing is lost silently.

- **Tokenization boundary:** this lab treats a token as a whitespace-separated word, the simplest form of the lesson's word-level representation.
- **Resource budget:** the maximum number of tokens allowed.
- **Preflight reporting:** the result says which tokens were retained, how many were removed, the total, and whether truncation happened.

> ⚠️ **Teaching approximation:** the tokenizer is `str.split()`. It is **not** the tokenizer of any real model. Real tokenizers split words into sub-word pieces, so the same sentence usually gives a different count. Do not use this lab to estimate a real model's limits.

**Where the simplification stops:**
- There is no vocabulary, no conversion to numbers and no model.
- Truncation simply keeps the first `budget` tokens.
- Real systems may instead keep the end of the text, summarize it, or reject it.

## Prerequisites

Python 3 (standard library only). No model download, GPU, internet access or paid service.

## Run it

From the repository root:

```bash
python3 lessons/5-NLP/13-TextRep/applied-labs/r38-t048/example.py
python3 -m unittest discover -s lessons/5-NLP/13-TextRep/applied-labs/r38-t048 -p "test_*.py"
```

Expected output of `example.py`:

```
Tokenizer: whitespace split (teaching approximation, not a real model tokenizer)

Contract:
  budget 3, 'one two three four': retained=['one', 'two', 'three'] removed=1 total=4 truncated=True
  budget 3, '':                   retained=[] removed=0 total=0 truncated=False
  budget -1:                      REJECTED: budget must be >= 0, got -1

Failure and recovery (one batch, processed in order):
  1. text='one two three four' budget=3: retained=['one', 'two', 'three'] removed=1 total=4 truncated=True
  2. text='one two three four' budget=-1: REJECTED: budget must be >= 0, got -1
  3. text=None budget=3: REJECTED: text is missing (None)
  4. text='alpha beta' budget=3: retained=['alpha', 'beta'] removed=0 total=2 truncated=False
```

The test run should report `Ran 19 tests` and `OK`, and exit with status 0.

## Contract

| Input | Result |
|---|---|
| `"one two three four"`, budget `3` | retained `["one", "two", "three"]`, 1 removed, `truncated=True` |
| `""` (or only whitespace), any valid budget | retained `[]`, 0 removed |
| budget `0` | everything removed |
| negative budget | `PreflightError` |
| text `None` (missing) or not a string | `PreflightError` |
| budget not an `int` (`2.5`, `"3"`, `None`, `True`) | `PreflightError` |

`PreflightError` is a subclass of `ValueError`.

## Failure and recovery

`run_batch()` checks a list of `(text, budget)` requests in order:

1. **Valid:** truncated to 3 tokens, with 1 removed.
2. **Invalid, negative budget:** rejected with `budget must be >= 0, got -1`. A token count can't be negative, so the request can't be checked; guessing a value like 0 would silently delete all the text.
3. **Invalid, missing text:** rejected with `text is missing (None)`. Missing data is different from empty text. `""` is a valid request with zero tokens, but `None` means the caller forgot to provide anything, so the request is rejected instead of being treated as empty.
4. **Valid again (recovery):** `"alpha beta"` gives the same result as it would on its own.

**Why recovery works:** `preflight()` keeps no state between calls. A bad request raises `PreflightError`; the batch catches it, records the reason, and moves on. The tests check that request 4's result is identical to running it alone.

## What the tests cover

- **Contract:** the three cases above, plus the label saying the tokenizer is an approximation.
- **Boundary:** exactly at the budget (not truncated), budget 0, whitespace-only text, extra spaces, and `retained + removed = total` for budgets 0–5.
- **Failure:** missing text, non-string text, and non-int budgets.
- **Recovery:** errors are reported with a reason, and the next valid request is unaffected.
- **Fresh process:** `example.py` is run in a new Python interpreter, and its printed output is checked.

If you change an expected value (for example, assert that 2 tokens are removed instead of 1), the suite fails with a non-zero exit code.
