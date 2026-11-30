"""Unit tests for Applied Lab R38-T034: Dependency-Plan Validation & State Trace."""

import unittest

from example import (
    CycleDetectedError,
    MissingDependencyError,
    validate_and_order_plan,
    verify_state_invariants,
)


class TestDependencyPlanValidation(unittest.TestCase):
    """Test suite covering plan validation, topological ordering, cycle detection, and invariants."""

    def test_assignment_contract_fixture(self):
        """A has no dependencies, B depends on A, C on B: order A,B,C."""
        plan = {"A": [], "B": ["A"], "C": ["B"]}
        result = validate_and_order_plan(plan)
        self.assertEqual(result.order, ["A", "B", "C"])
        self.assertTrue(verify_state_invariants(plan, result))

    def test_cycle_rejection(self):
        """A -> B -> A cycle must be rejected with CycleDetectedError."""
        plan_cycle = {"A": ["B"], "B": ["A"]}
        with self.assertRaises(CycleDetectedError) as ctx:
            validate_and_order_plan(plan_cycle)
        self.assertTrue(len(ctx.exception.cycle_nodes) > 0)

    def test_self_cycle_rejection(self):
        """A task depending on itself must be rejected."""
        with self.assertRaises(CycleDetectedError):
            validate_and_order_plan({"A": ["A"]})

    def test_unknown_dependency_reported_by_task_id(self):
        """Unknown dependency must raise MissingDependencyError detailing the task and missing ID."""
        plan = {"A": [], "B": ["MISSING_DEP_Z"]}
        with self.assertRaises(MissingDependencyError) as ctx:
            validate_and_order_plan(plan)
        self.assertEqual(ctx.exception.task_id, "B")
        self.assertEqual(ctx.exception.missing_dependency, "MISSING_DEP_Z")

    def test_step_trace_invariant_diamond_dag(self):
        """Verify invariant holding at each step for diamond DAG: A -> (B, C) -> D."""
        plan = {
            "A": [],
            "B": ["A"],
            "C": ["A"],
            "D": ["B", "C"],
        }
        result = validate_and_order_plan(plan)
        self.assertEqual(len(result.traces), 4)
        self.assertEqual(result.order[0], "A")
        self.assertEqual(result.order[-1], "D")
        self.assertTrue(verify_state_invariants(plan, result))

        # Check step snapshots
        first_step = result.traces[0]
        self.assertEqual(first_step.step_number, 1)
        self.assertEqual(first_step.scheduled_task, "A")
        self.assertEqual(first_step.accumulated_order, ["A"])

    def test_empty_plan(self):
        """An empty plan should yield an empty order and zero traces."""
        result = validate_and_order_plan({})
        self.assertEqual(result.order, [])
        self.assertEqual(len(result.traces), 0)


if __name__ == "__main__":
    unittest.main()
