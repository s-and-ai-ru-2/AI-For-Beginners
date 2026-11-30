# Capability negotiation verification

Tools used were Python 3.15.2, its standard library unittest, and git version 2.56.1.

## Inputs and expected behavior

Shared tools dispatches once. Client-only resources, server-only prompts, and an empty intersection reject before dispatch. Baseline and refactored implementations agree on return values, errors, and calls.

## Expected and actual output

Command `python3 lessons/4-ComputerVision/07-ConvNets/applied-labs/r38-t042/example.py`

Expected JSON

```json
{"negotiated":["tools"],"dispatched":["tools"],"error":"capability was not negotiated: resources"}
```

Actual JSON

```json
{"negotiated": ["tools"], "dispatched": ["tools"], "error": "capability was not negotiated: resources"}
```

## Test results

Command `python3 -m unittest discover -s lessons/4-ComputerVision/07-ConvNets/applied-labs/r38-t042 -p "test_*.py" -v`

Exit status 0

```text
test_negotiation (test_example.CapabilityTests.test_negotiation) ... ok
test_refactor_matches_baseline_before_dispatch (test_example.CapabilityTests.test_refactor_matches_baseline_before_dispatch) ... ok

----------------------------------------------------------------------
Ran 2 tests in 0.000s

OK
```

## Deliberate failure

In a temporary copy of the lab, changed `return client & server` to `return client | server`.
The same suite exited with status 1. It reported these assertion failures.

```text
FAIL: test_negotiation (test_example.CapabilityTests.test_negotiation)
AssertionError: Items in the first set but not the second:
FAIL: test_refactor_matches_baseline_before_dispatch (test_example.CapabilityTests.test_refactor_matches_baseline_before_dispatch) (client={'resources', 'tools'}, server={'tools', 'prompts'}, capability='resources')
AssertionError: ValueError not raised
FAIL: test_refactor_matches_baseline_before_dispatch (test_example.CapabilityTests.test_refactor_matches_baseline_before_dispatch) (client={'resources', 'tools'}, server={'tools', 'prompts'}, capability='prompts')
AssertionError: ValueError not raised
FAIL: test_refactor_matches_baseline_before_dispatch (test_example.CapabilityTests.test_refactor_matches_baseline_before_dispatch) (client=set(), server={'tools'}, capability='tools')
AssertionError: ValueError not raised
FAILED (failures=4)
```
