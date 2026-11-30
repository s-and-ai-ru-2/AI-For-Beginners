import unittest

from example import preflight


class PreflightTests(unittest.TestCase):
    def test_trace_matches_report(self):
        cases = [
            ("one two three four", 3, ["one", "two", "three"], ["four"]),
            ("", 3, [], []),
            ("one\ttwo\nthree", 3, ["one", "two", "three"], []),
            ("one", 0, [], ["one"]),
            ("one", 5, ["one"], []),
        ]
        for text, budget, retained, removed in cases:
            with self.subTest(text=text, budget=budget):
                trace = preflight(text, budget)
                self.assertEqual(trace["budget"], budget)
                self.assertEqual(trace["tokens"], text.split())
                self.assertEqual(trace["retained"], retained)
                self.assertEqual(trace["removed"], removed)
                self.assertEqual(trace["tokens"], trace["retained"] + trace["removed"])
                self.assertEqual(len(trace["retained"]), min(budget, len(trace["tokens"])))
                self.assertEqual(trace["removed_count"], len(trace["removed"]))
                self.assertIs(trace["truncated"], bool(trace["removed"]))

    def test_negative_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            preflight("one", -1)
