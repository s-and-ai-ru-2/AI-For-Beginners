"""Checks for the R38-T050 bounding-box IoU.

Run from the repository root:
    python3 -m unittest discover -s lessons/4-ComputerVision/11-ObjectDetection/applied-labs/r38-t050 -p "test_*.py"
"""

import os
import subprocess
import sys
import unittest
from fractions import Fraction

import example
from example import box_area, intersection_area, iou

HERE = os.path.dirname(os.path.abspath(__file__))


class ContractTests(unittest.TestCase):
    """The three cases named in the issue's 'Done when' list."""

    def test_issue_example_is_one_seventh(self):
        self.assertEqual(iou([0, 0, 2, 2], [1, 1, 3, 3]), Fraction(1, 7))

    def test_identical_boxes_give_one(self):
        self.assertEqual(iou([0, 0, 2, 2], [0, 0, 2, 2]), 1)

    def test_disjoint_boxes_give_zero(self):
        self.assertEqual(iou([0, 0, 1, 1], [5, 5, 6, 6]), 0)

    def test_inverted_boxes_rejected(self):
        for bad in ([2, 0, 0, 2], [0, 2, 2, 0], [3, 3, 1, 1]):
            with self.subTest(box=bad), self.assertRaisesRegex(ValueError, "inverted"):
                iou(bad, [0, 0, 1, 1])


class RationaleTests(unittest.TestCase):
    """The arithmetic behind 1/7, step by step."""

    def test_parts_of_the_issue_example(self):
        a, b = [0, 0, 2, 2], [1, 1, 3, 3]
        self.assertEqual(box_area(a), 4)
        self.assertEqual(box_area(b), 4)
        self.assertEqual(intersection_area(a, b), 1)  # the square [1,1,2,2]
        # union = 4 + 4 - 1 = 7

    def test_convention_matters(self):
        # Under a pixel-inclusive "+1" convention, [0,0,2,2] would be 3x3 = 9,
        # the overlap 2x2 = 4, and IoU = 4 / (9 + 9 - 4) = 2/7, not 1/7.
        # This lab uses the continuous convention, so the answer is 1/7.
        pixel_inclusive = Fraction(4, 9 + 9 - 4)
        self.assertEqual(pixel_inclusive, Fraction(2, 7))
        self.assertNotEqual(iou([0, 0, 2, 2], [1, 1, 3, 3]), pixel_inclusive)


class BoundaryCases(unittest.TestCase):
    def test_smallest_valid_box(self):
        self.assertEqual(box_area([0, 0, 1, 1]), 1)
        self.assertEqual(iou([0, 0, 1, 1], [0, 0, 1, 1]), 1)

    def test_touching_edge_is_zero(self):
        self.assertEqual(iou([0, 0, 1, 1], [1, 0, 2, 1]), 0)

    def test_touching_corner_is_zero(self):
        self.assertEqual(iou([0, 0, 1, 1], [1, 1, 2, 2]), 0)

    def test_tiny_overlap_is_positive(self):
        # Just past touching: a 0.5-wide overlap is no longer zero.
        self.assertGreater(iou([0, 0, 1, 1], [0.5, 0, 1.5, 1]), 0)

    def test_containment(self):
        self.assertEqual(iou([0, 0, 2, 2], [0, 0, 1, 1]), Fraction(1, 4))

    def test_iou_is_symmetric(self):
        for _, a, b, _ in example.VALID_CASES:
            self.assertEqual(iou(a, b), iou(b, a))

    def test_float_boxes(self):
        self.assertAlmostEqual(iou([0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]), 1 / 7, places=12)

    def test_negative_coordinates_are_allowed(self):
        self.assertEqual(iou([-2, -2, 0, 0], [-1, -1, 1, 1]), Fraction(1, 7))

    def test_whole_fixture_table(self):
        for label, a, b, expected in example.VALID_CASES:
            with self.subTest(case=label):
                self.assertEqual(iou(a, b), expected)


class InvalidCases(unittest.TestCase):
    def test_zero_width_or_height_rejected(self):
        for bad in ([1, 0, 1, 2], [0, 1, 2, 1], [0, 0, 0, 0]):
            with self.subTest(box=bad), self.assertRaisesRegex(ValueError, "zero width or height"):
                iou(bad, [0, 0, 1, 1])

    def test_invalid_second_box_is_also_checked(self):
        with self.assertRaises(ValueError):
            iou([0, 0, 1, 1], [2, 0, 0, 2])

    def test_wrong_shape_or_type(self):
        for bad in ([0, 0, 1], [0, 0, 1, 1, 1], "0011", None,
                    [0, 0, "1", 1], [0, 0, True, 1], [0, 0, float("nan"), 1]):
            with self.subTest(box=bad), self.assertRaises(ValueError):
                iou(bad, [0, 0, 1, 1])

    def test_fixture_invalid_cases(self):
        for label, box in example.INVALID_CASES:
            with self.subTest(case=label), self.assertRaises(ValueError):
                iou(box, [0, 0, 1, 1])


class FreshProcessTest(unittest.TestCase):
    def test_cli_runs_in_fresh_process(self):
        out = subprocess.run([sys.executable, "example.py"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("[0, 0, 2, 2] vs [1, 1, 3, 3]: IoU = 1/7", out)
        self.assertIn("touching edge", out)
        self.assertIn("inverted x (x2 < x1)   ValueError", out)
        self.assertNotIn("unexpected", out)


if __name__ == "__main__":
    unittest.main()
