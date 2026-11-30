# Single perceptron update verification

Tools used were Python 3.15.2, its standard library unittest, and git version 2.56.1.

## Inputs and expected behavior

The fixed record exercises the zero-score tie and produces weights [1, 2] and bias 1. A correct prediction leaves weights and bias unchanged, and a false positive adjusts both downward. Invalid record dimensions and labels raise ValueError.

## Expected and actual output

Command `python3 lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t045/example.py`

Expected JSON

```json
{"score":0,"prediction":0,"weights":[1,2],"bias":1}
```

Actual JSON

```json
{"score": 0, "prediction": 0, "weights": [1, 2], "bias": 1}
```

## Test results

Command `python3 -m unittest discover -s lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t045 -p "test_*.py" -v`

Exit status 0

```text
test_false_positive_updates_downward (test_example.PerceptronTests.test_false_positive_updates_downward) ... ok
test_invalid_adapter_records_are_rejected (test_example.PerceptronTests.test_invalid_adapter_records_are_rejected) ... ok
test_loads_once_and_keeps_weights_when_prediction_is_correct (test_example.PerceptronTests.test_loads_once_and_keeps_weights_when_prediction_is_correct) ... ok
test_zero_score_predicts_zero_then_updates (test_example.PerceptronTests.test_zero_score_predicts_zero_then_updates) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.000s

OK
```

## Deliberate failure

In a temporary copy of the lab, changed `prediction = int(score > 0)` to `prediction = int(score >= 0)`.
The same suite exited with status 1. It reported these assertion failures.

```text
FAIL: test_zero_score_predicts_zero_then_updates (test_example.PerceptronTests.test_zero_score_predicts_zero_then_updates)
AssertionError: {'score': 0, 'prediction': 1, 'weights': [0, 0], 'bias': 0} != {'score': 0, 'prediction': 0, 'weights': [1, 2], 'bias': 1}
FAILED (failures=1)
```
