# Binary classification evaluation verification

Tools used were Python 3.15.2, its standard library unittest, and git version 2.56.1.

## Inputs and expected behavior

The worked example returns four counts of 1 and both ratios equal to 0.5. An asymmetric fixture checks label order. No positive predictions, no actual positives, and empty inputs exercise the zero-denominator policy. Mismatched lengths and invalid labels raise ValueError.

## Expected and actual output

Command `python3 lessons/X-Extras/X1-MultiModal/applied-labs/r38-t044/example.py`

Expected JSON

```json
{"TP":1,"FN":1,"FP":1,"TN":1,"precision":0.5,"recall":0.5}
```

Actual JSON

```json
{"TP": 1, "FN": 1, "FP": 1, "TN": 1, "precision": 0.5, "recall": 0.5}
```

## Test results

Command `python3 -m unittest discover -s lessons/X-Extras/X1-MultiModal/applied-labs/r38-t044 -p "test_*.py" -v`

Exit status 0

```text
test_actual_and_predicted_order (test_example.EvaluationTests.test_actual_and_predicted_order) ... ok
test_invalid_labels_are_rejected (test_example.EvaluationTests.test_invalid_labels_are_rejected) ... ok
test_worked_example (test_example.EvaluationTests.test_worked_example) ... ok
test_zero_denominator_policy (test_example.EvaluationTests.test_zero_denominator_policy) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.000s

OK
```

## Deliberate failure

In a temporary copy of the lab, changed `counts[actual, predicted] += 1` to `counts[predicted, actual] += 1`.
The same suite exited with status 1. It reported these assertion failures.

```text
FAIL: test_actual_and_predicted_order (test_example.EvaluationTests.test_actual_and_predicted_order)
AssertionError: {'TP': 1, 'FN': 0, 'FP': 1, 'TN': 1, 'precision': 0.5, 'recall': 1.0} != {'TP': 1, 'FN': 1, 'FP': 0, 'TN': 1, 'precision': 1.0, 'recall': 0.5}
FAILED (failures=1)
```
