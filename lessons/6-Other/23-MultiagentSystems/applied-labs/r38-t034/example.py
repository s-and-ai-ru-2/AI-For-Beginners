"""Applied Lab R38-T034: Dependency-Plan Validation & Invariant State Trace.

This module validates and topologically orders a multi-agent task execution plan.
It detects missing/unknown prerequisites and dependency cycles before execution,
while recording intermediate states at each step to verify the state invariant.

Core Contract:
- Plan: A has no dependencies, B depends on A, C depends on B.
    Valid topological order: ['A', 'B', 'C'].
- Rejections:
    - Cycles: A -> B -> A raises CycleDetectedError.
    - Unknown dependencies: Task depending on undeclared task raises MissingDependencyError with task ID.
- Focus: Intermediate state trace recording at every step, verifying that every scheduled
  task only executes after all its declared dependencies are already completed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


class PlanValidationError(Exception):
    """Base exception for plan validation errors."""


class MissingDependencyError(PlanValidationError):
    """Raised when a task requires an unknown/undeclared dependency."""

    def __init__(self, task_id: str, missing_dependency: str):
        super().__init__(
            f"Task '{task_id}' specifies unknown dependency '{missing_dependency}'"
        )
        self.task_id = task_id
        self.missing_dependency = missing_dependency


class CycleDetectedError(PlanValidationError):
    """Raised when a dependency cycle is detected among tasks."""

    def __init__(self, message: str, cycle_nodes: Sequence[str] | None = None):
        super().__init__(message)
        self.cycle_nodes = list(cycle_nodes) if cycle_nodes else []


@dataclass(frozen=True)
class StepTrace:
    """Snapshot of intermediate execution state during topological ordering."""

    step_number: int
    scheduled_task: str
    remaining_in_degrees: dict[str, int]
    ready_queue: list[str]
    accumulated_order: list[str]


@dataclass
class PlanValidationResult:
    """Complete result of plan validation including topological order and traces."""

    order: list[str]
    traces: list[StepTrace] = field(default_factory=list)


def validate_and_order_plan(
    plan: Mapping[str, Sequence[str]],
) -> PlanValidationResult:
    """Validate task dependencies and compute a topological execution order.

    Args:
        plan: Mapping from task_id to collection of prerequisite task_ids.
              e.g., {'A': [], 'B': ['A'], 'C': ['B']}

    Returns:
        PlanValidationResult containing the ordered list and step-by-step traces.

    Raises:
        MissingDependencyError: If a task depends on an ID not in plan.
        CycleDetectedError: If circular dependencies prevent completion.
    """
    declared_tasks = set(plan.keys())

    # 1. Check for unknown/missing dependencies
    for task_id, deps in plan.items():
        for dep in deps:
            if dep not in declared_tasks:
                raise MissingDependencyError(task_id=task_id, missing_dependency=dep)

    # 2. Build adjacency list (dep -> dependents) and compute in-degrees
    in_degrees: dict[str, int] = {t: len(deps) for t, deps in plan.items()}
    dependents: dict[str, list[str]] = {t: [] for t in declared_tasks}
    for task_id, deps in plan.items():
        for dep in deps:
            dependents[dep].append(task_id)

    # 3. Deterministic ready queue (sort for reproducible tie-breaking)
    ready = sorted([t for t, deg in in_degrees.items() if deg == 0])

    order: list[str] = []
    traces: list[StepTrace] = []
    step = 0

    while ready:
        curr = ready.pop(0)
        order.append(curr)
        step += 1

        # Decrement in-degree for downstream dependents
        for nxt in dependents[curr]:
            in_degrees[nxt] -= 1
            if in_degrees[nxt] == 0:
                ready.append(nxt)
                ready.sort()

        # Record intermediate state snapshot
        trace = StepTrace(
            step_number=step,
            scheduled_task=curr,
            remaining_in_degrees=dict(in_degrees),
            ready_queue=list(ready),
            accumulated_order=list(order),
        )
        traces.append(trace)

    # 4. Check for cycles (unresolved tasks with remaining in-degree > 0)
    if len(order) != len(declared_tasks):
        unresolved = [t for t, deg in in_degrees.items() if deg > 0]
        raise CycleDetectedError(
            f"Cycle detected; tasks could not be resolved: {sorted(unresolved)}",
            cycle_nodes=sorted(unresolved),
        )

    return PlanValidationResult(order=order, traces=traces)


def verify_state_invariants(
    plan: Mapping[str, Sequence[str]],
    result: PlanValidationResult,
) -> bool:
    """Verify that every step trace maintains the prerequisite fulfillment invariant."""
    resolved_set: set[str] = set()

    for trace in result.traces:
        task = trace.scheduled_task
        prereqs = set(plan[task])

        # Invariant: All prerequisites of the scheduled task must have already been completed
        if not prereqs.issubset(resolved_set):
            return False

        resolved_set.add(task)

    # Final invariant: All tasks in plan must be resolved exactly once
    return resolved_set == set(plan.keys()) and len(result.order) == len(plan)


def run_demo() -> int:
    """Run demonstration with the assignment fixtures."""
    print("=== R38-T034: Dependency-Plan Validation & State Trace ===")

    # 1. Valid Linear Plan
    plan_valid = {"A": [], "B": ["A"], "C": ["B"]}
    result = validate_and_order_plan(plan_valid)
    print(f"Valid Plan: {plan_valid}")
    print(f"Computed Topological Order: {result.order}")
    print(f"Step Invariants Verified: {verify_state_invariants(plan_valid, result)}")
    for tr in result.traces:
        print(
            f"  Step {tr.step_number}: scheduled '{tr.scheduled_task}', "
            f"accumulated={tr.accumulated_order}, ready_queue={tr.ready_queue}"
        )

    # 2. Cycle Detection
    plan_cycle = {"A": ["B"], "B": ["A"]}
    try:
        validate_and_order_plan(plan_cycle)
    except CycleDetectedError as err:
        print(f"\nCycle Test (A <-> B): Correctly caught -> {err}")

    # 3. Missing Dependency Detection
    plan_missing = {"A": [], "B": ["UNKNOWN_X"]}
    try:
        validate_and_order_plan(plan_missing)
    except MissingDependencyError as err:
        print(f"Missing Dep Test: Correctly caught -> {err}")

    return 0


if __name__ == "__main__":
    run_demo()
