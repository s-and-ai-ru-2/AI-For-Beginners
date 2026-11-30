# Finite-state reward trace verification

Tools used were Python 3.15.2, its standard library unittest, and git version 2.56.1.

## Inputs and expected behavior

Two right moves end with reward 1. Repeated left stops at five steps with reward 0. Short and empty action lists exhaust normally. Terminal state takes precedence on step five. An unknown action raises ValueError.

## Expected and actual output

Command `python3 lessons/6-Other/22-DeepRL/applied-labs/r38-t043/example.py`

Expected JSON

```json
{"steps":[{"from":0,"action":"right","to":1,"reward":0},{"from":1,"action":"right","to":2,"reward":1}],"final_state":2,"total_reward":1,"stop":"terminal"}
```

Actual JSON

```json
{"steps": [{"from": 0, "action": "right", "to": 1, "reward": 0}, {"from": 1, "action": "right", "to": 2, "reward": 1}], "final_state": 2, "total_reward": 1, "stop": "terminal"}
```

## Test results

Command `python3 -m unittest discover -s lessons/6-Other/22-DeepRL/applied-labs/r38-t043 -p "test_*.py" -v`

Exit status 0

```text
test_invalid_action_is_rejected (test_example.SimulationTests.test_invalid_action_is_rejected) ... ok
test_trace_against_expected_results_table (test_example.SimulationTests.test_trace_against_expected_results_table) ... ok

----------------------------------------------------------------------
Ran 2 tests in 0.000s

OK
```

## Deliberate failure

In a temporary copy of the lab, changed `"reward": int(next_state == 2)` to `"reward": int(next_state == 1)`.
The same suite exited with status 1. It reported these assertion failures.

```text
FAIL: test_trace_against_expected_results_table (test_example.SimulationTests.test_trace_against_expected_results_table) (actions=['right', 'right', 'left'])
AssertionError: {'ste[51 chars]rd': 1}, {'from': 1, 'action': 'right', 'to': [69 chars]nal'} != {'ste[51 chars]rd': 0}, {'from': 1, 'action': 'right', 'to': [69 chars]nal'}
FAIL: test_trace_against_expected_results_table (test_example.SimulationTests.test_trace_against_expected_results_table) (actions=['right', 'left'])
AssertionError: {'ste[51 chars]rd': 1}, {'from': 1, 'action': 'left', 'to': 0[77 chars]ted'} != {'ste[51 chars]rd': 0}, {'from': 1, 'action': 'left', 'to': 0[77 chars]ted'}
FAIL: test_trace_against_expected_results_table (test_example.SimulationTests.test_trace_against_expected_results_table) (actions=['left', 'left', 'left', 'right', 'right'])
AssertionError: {'ste[210 chars]rd': 1}, {'from': 1, 'action': 'right', 'to': [69 chars]nal'} != {'ste[210 chars]rd': 0}, {'from': 1, 'action': 'right', 'to': [69 chars]nal'}
FAILED (failures=3)
```
