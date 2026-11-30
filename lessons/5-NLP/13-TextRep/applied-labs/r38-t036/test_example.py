import unittest

from example import token_budget_preflight


class TestTokenBudgetPreflight(unittest.TestCase):

    def test_normal_input(self):
        retained, truncated = token_budget_preflight(
            "one two three four", 3
        )

        self.assertEqual(retained, ["one", "two", "three"])
        self.assertEqual(truncated, 1)

    def test_empty_input(self):
        retained, truncated = token_budget_preflight("", 3)

        self.assertEqual(retained, [])
        self.assertEqual(truncated, 0)

    def test_zero_budget(self):
        retained, truncated = token_budget_preflight("one two", 0)

        self.assertEqual(retained, [])
        self.assertEqual(truncated, 2)

    def test_negative_budget(self):
        with self.assertRaises(ValueError):
            token_budget_preflight("one two", -1)


if __name__ == "__main__":
    unittest.main()