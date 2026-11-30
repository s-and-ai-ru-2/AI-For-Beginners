import unittest

from example import simulate


class SimulationTests(unittest.TestCase):
    def test_trace_against_expected_results_table(self):
        cases = [
            (["right", "right", "left"], [(0, "right", 1, 0), (1, "right", 2, 1)],
             2, 1, "terminal"),
            (["left"] * 6, [(0, "left", 0, 0)] * 5, 0, 0, "step_cap"),
            (["right", "left"], [(0, "right", 1, 0), (1, "left", 0, 0)],
             0, 0, "actions_exhausted"),
            ([], [], 0, 0, "actions_exhausted"),
            (["left"] * 3 + ["right", "right"],
             [(0, "left", 0, 0)] * 3 + [(0, "right", 1, 0), (1, "right", 2, 1)],
             2, 1, "terminal"),
        ]
        for actions, steps, state, reward, stop in cases:
            with self.subTest(actions=actions):
                self.assertEqual(simulate(actions), {
                    "steps": [dict(zip(("from", "action", "to", "reward"), step))
                              for step in steps],
                    "final_state": state,
                    "total_reward": reward,
                    "stop": stop,
                })

    def test_invalid_action_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown action"):
            simulate(["right", "jump"])
