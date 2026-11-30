# Token-budget preflight verification

Tools used were Python 3.15.2, its standard library unittest, and git version 2.56.1.

## Inputs and expected behavior

Budget 3 with four tokens removes one. Empty input, an exact fit, a zero budget, and extra capacity follow the same invariant. A negative budget raises ValueError.

## Expected and actual output

Command `python3 lessons/5-NLP/19-NER/applied-labs/r38-t041/example.py`

Expected JSON

```json
{"budget":3,"tokens":["one","two","three","four"],"retained":["one","two","three"],"removed":["four"],"removed_count":1,"truncated":true}
```

Actual JSON

```json
{"budget": 3, "tokens": ["one", "two", "three", "four"], "retained": ["one", "two", "three"], "removed": ["four"], "removed_count": 1, "truncated": true}
```

## Test results

Command `python3 -m unittest discover -s lessons/5-NLP/19-NER/applied-labs/r38-t041 -p "test_*.py" -v`

Exit status 0

```text
test_negative_budget_is_rejected (test_example.PreflightTests.test_negative_budget_is_rejected) ... ok
test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) ... ok

----------------------------------------------------------------------
Ran 2 tests in 0.000s

OK
```

## Deliberate failure

In a temporary copy of the lab, changed `"removed_count": len(removed)` to `"removed_count": len(removed) + 1`.
The same suite exited with status 1. It reported these assertion failures.

```text
FAIL: test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) (text='one two three four', budget=3)
AssertionError: 2 != 1
FAIL: test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) (text='', budget=3)
AssertionError: 1 != 0
FAIL: test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) (text='one\ttwo\nthree', budget=3)
AssertionError: 1 != 0
FAIL: test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) (text='one', budget=0)
AssertionError: 2 != 1
FAIL: test_trace_matches_report (test_example.PreflightTests.test_trace_matches_report) (text='one', budget=5)
AssertionError: 1 != 0
FAILED (failures=5)
```
