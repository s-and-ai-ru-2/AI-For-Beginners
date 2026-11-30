# Applied Lab R38-T034: Dependency-Plan Validation & Invariant State Trace

## Overview & Lesson Connection
This applied lab complements [Lesson 23: Multi-Agent Systems](../../README.md) by implementing a pre-execution plan validator and topological scheduler for deliberative multi-agent workflows.

In distributed multi-agent systems, agents collaborate by executing sub-tasks with strict inter-task dependencies. Before allocating resources or dispatching messages across the network, the orchestrating system must validate that:
1. **No Unknown Dependencies Exist**: Every prerequisite task cited by an agent has been declared and tracked.
2. **No Deadlock/Cycles Exist**: There are no circular dependencies ($A \to B \to A$) that cause system deadlocks.
3. **Execution Invariant Holds**: At each step of execution, all prerequisite outputs required by a newly dispatched task have already been computed.

## Contract & Fixtures

| Plan Specification | Validation Result | Behavior / Invariant Demonstrated |
| :--- | :--- | :--- |
| `A: []`, `B: [A]`, `C: [B]` | **`['A', 'B', 'C']`** | Valid linear DAG; prerequisite invariant satisfied at every step |
| `A: [B]`, `B: [A]` | **`CycleDetectedError`** | Circular dependency rejected before runtime execution |
| `A: []`, `B: ['UNKNOWN_X']` | **`MissingDependencyError`** | Undeclared dependency reported specifically by `task_id='B'` |

### Intermediate State Trace & Invariants
During Kahn's algorithm execution, intermediate state snapshots (`StepTrace`) record:
- The task currently scheduled.
- The remaining in-degrees of all unresolved tasks.
- The state of the ready queue.
- The accumulated execution sequence.

**Invariant**: At step $k$, for the task $T$ selected from the ready queue, $\text{prerequisites}(T) \subseteq \{\text{order}_0, \dots, \text{order}_{k-1}\}$.

## Scope & Limitations
- **Pure Local Fixture**: Built solely on Python 3 standard library data structures (`dataclasses`, `typing`).
- **Scope**: Implements graph validation and scheduling without distributed network communication or physical agent nodes.

## Running Tests & Invocation

```bash
# Run standalone demo
python3 lessons/6-Other/23-MultiagentSystems/applied-labs/r38-t034/example.py

# Run unit tests via discovery
python3 -m unittest discover -s lessons/6-Other/23-MultiagentSystems/applied-labs/r38-t034 -p "test_*.py"
```
