import unittest

from example import invoke, negotiate


def baseline(client, server, capability, dispatch):
    """Reference implementation before extracting negotiation."""
    available = client & server
    if capability not in available:
        raise ValueError(f"capability was not negotiated: {capability}")
    return dispatch(capability)


class CapabilityTests(unittest.TestCase):
    def test_negotiation(self):
        self.assertEqual(
            negotiate({"tools", "resources"}, {"tools", "prompts"}), {"tools"}
        )
        self.assertEqual(negotiate(set(), {"tools"}), set())

    def test_refactor_matches_baseline_before_dispatch(self):
        cases = [
            ({"tools", "resources"}, {"tools", "prompts"}, "tools", ["tools"]),
            ({"tools", "resources"}, {"tools", "prompts"}, "resources", []),
            ({"tools", "resources"}, {"tools", "prompts"}, "prompts", []),
            (set(), {"tools"}, "tools", []),
            ({"tools"}, {"tools"}, "tools", ["tools"]),
        ]
        for client, server, capability, expected_calls in cases:
            with self.subTest(client=client, server=server, capability=capability):
                baseline_calls = []
                refactored_calls = []

                def baseline_dispatch(name):
                    baseline_calls.append(name)
                    return name.upper()

                def refactored_dispatch(name):
                    refactored_calls.append(name)
                    return name.upper()

                if expected_calls:
                    expected = baseline(client, server, capability, baseline_dispatch)
                    actual = invoke(
                        capability, negotiate(client, server), refactored_dispatch
                    )
                    self.assertEqual(actual, expected)
                    self.assertEqual(actual, capability.upper())
                else:
                    with self.assertRaises(ValueError) as expected:
                        baseline(client, server, capability, baseline_dispatch)
                    with self.assertRaises(ValueError) as actual:
                        invoke(capability, negotiate(client, server), refactored_dispatch)
                    self.assertEqual(str(actual.exception), str(expected.exception))

                self.assertEqual(baseline_calls, expected_calls)
                self.assertEqual(refactored_calls, expected_calls)
