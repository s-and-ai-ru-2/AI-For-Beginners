"""Token-budget preflight: failure and recovery example (R38-T048).

Teaching example for lessons/5-NLP/13-TextRep. Before text becomes a tensor
it is split into tokens, and a model can only accept a limited number of
them. A "preflight" checks the length against a budget BEFORE any model
work and reports exactly what was kept and what was cut.

TEACHING APPROXIMATION: tokens here are whitespace-separated words
(str.split()). This is NOT the tokenizer of any real model: real
tokenizers split words into sub-word pieces and count differently.

Contract
--------
* budget 3, "one two three four" -> retained ["one", "two", "three"],
  removed_count 1, truncated True
* empty (or whitespace-only) text -> retained [], removed_count 0
* a negative budget is rejected with PreflightError
* missing text (None) or a non-string is rejected with PreflightError
* a budget that is not an int (including bool) is rejected

Failure and recovery: run_batch() processes several requests. An invalid
request is reported with its error message and does not stop the batch;
the next valid request is processed normally.

Run ``python3 example.py`` to print the contract and the recovery demo.
"""

from dataclasses import dataclass

TOKENIZER_NOTE = "whitespace split (teaching approximation, not a real model tokenizer)"


class PreflightError(ValueError):
    """Raised when a request cannot be checked (bad budget or missing text)."""


@dataclass(frozen=True)
class PreflightResult:
    retained: list
    removed_count: int
    total_tokens: int
    budget: int

    @property
    def truncated(self):
        return self.removed_count > 0


def whitespace_tokenize(text):
    """Split text on runs of whitespace. A teaching approximation only."""
    return text.split()


def preflight(text, budget):
    """Check text against a token budget and report what is kept and cut."""
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise PreflightError(f"budget must be an int, got {type(budget).__name__}")
    if budget < 0:
        raise PreflightError(f"budget must be >= 0, got {budget}")
    if text is None:
        raise PreflightError("text is missing (None)")
    if not isinstance(text, str):
        raise PreflightError(f"text must be a string, got {type(text).__name__}")
    tokens = whitespace_tokenize(text)
    retained = tokens[:budget]
    return PreflightResult(retained=retained,
                           removed_count=len(tokens) - len(retained),
                           total_tokens=len(tokens),
                           budget=budget)


def run_batch(requests):
    """Run preflight on each (text, budget) pair, recovering from bad ones.

    Returns one dict per request: {"ok": True, "result": PreflightResult}
    or {"ok": False, "error": message}. A failure never affects the
    requests after it, because preflight() keeps no state between calls.
    """
    outcomes = []
    for text, budget in requests:
        try:
            outcomes.append({"ok": True, "result": preflight(text, budget)})
        except PreflightError as exc:
            outcomes.append({"ok": False, "error": str(exc)})
    return outcomes


# Fixture for the failure-and-recovery demo.
RECOVERY_REQUESTS = [
    ("one two three four", 3),   # valid: truncated
    ("one two three four", -1),  # invalid: negative budget
    (None, 3),                   # invalid: missing text
    ("alpha beta", 3),           # valid again: recovery, nothing cut
]


def describe(outcome):
    if not outcome["ok"]:
        return f"REJECTED: {outcome['error']}"
    r = outcome["result"]
    return (f"retained={r.retained} removed={r.removed_count} "
            f"total={r.total_tokens} truncated={r.truncated}")


def main():
    print(f"Tokenizer: {TOKENIZER_NOTE}")
    print()
    print("Contract:")
    print(f"  budget 3, 'one two three four': {describe(run_batch([('one two three four', 3)])[0])}")
    print(f"  budget 3, '':                   {describe(run_batch([('', 3)])[0])}")
    print(f"  budget -1:                      {describe(run_batch([('one', -1)])[0])}")
    print()
    print("Failure and recovery (one batch, processed in order):")
    for i, ((text, budget), outcome) in enumerate(zip(RECOVERY_REQUESTS,
                                                      run_batch(RECOVERY_REQUESTS)), 1):
        print(f"  {i}. text={text!r} budget={budget}: {describe(outcome)}")


if __name__ == "__main__":
    main()
