"""Checks for the R38-T049 tensor-shape contract.

Run from the repository root:
    python3 -m unittest discover -s lessons/4-ComputerVision/06-IntroCV/applied-labs/r38-t049 -p "test_*.py"
"""

import copy
import os
import subprocess
import sys
import unittest

import example
from example import batch_shape, normalize_batch, validate_batch

HERE = os.path.dirname(os.path.abspath(__file__))


class ContractTests(unittest.TestCase):
    """The cases named in the issue's 'Done when' list."""

    def setUp(self):
        self.batch = [[[0, 255], [128, 64]]]
        self.out = normalize_batch(self.batch)

    def test_shape_is_unchanged(self):
        self.assertEqual(batch_shape(self.batch), (1, 2, 2))
        self.assertEqual(batch_shape(self.out), (1, 2, 2))

    def test_zero_maps_to_zero_and_255_to_one(self):
        self.assertEqual(self.out[0][0][0], 0.0)
        self.assertEqual(self.out[0][0][1], 1.0)

    def test_middle_values_are_divided_by_255(self):
        self.assertAlmostEqual(self.out[0][1][0], 128 / 255, places=12)
        self.assertAlmostEqual(self.out[0][1][1], 64 / 255, places=12)

    def test_negative_pixel_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside 0..255"):
            normalize_batch([[[-1, 0]]])

    def test_pixel_above_255_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside 0..255"):
            normalize_batch([[[0, 256]]])


class NormalAndBoundaryCases(unittest.TestCase):
    def test_all_outputs_in_unit_range(self):
        out = normalize_batch([[[0, 1, 254, 255]], [[10, 20, 30, 40]]])
        for v in (v for img in out for row in img for v in row):
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

    def test_multi_image_batch_keeps_shape(self):
        batch = [[[1, 2, 3], [4, 5, 6]] for _ in range(3)]
        self.assertEqual(batch_shape(batch), (3, 2, 3))
        self.assertEqual(batch_shape(normalize_batch(batch)), (3, 2, 3))

    def test_smallest_batch_1x1x1(self):
        self.assertEqual(normalize_batch([[[255]]]), [[[1.0]]])

    def test_exact_limits_accepted(self):
        self.assertEqual(validate_batch([[[0, 255]]]), (1, 1, 2))

    def test_float_pixels_accepted(self):
        self.assertAlmostEqual(normalize_batch([[[127.5]]])[0][0][0], 0.5, places=12)

    def test_height_is_rows_width_is_columns(self):
        # 2 rows of 3 pixels: H=2, W=3 (rows first, like the lesson's 200x320 array).
        self.assertEqual(batch_shape([[[0, 0, 0], [0, 0, 0]]]), (1, 2, 3))

    def test_input_is_not_modified(self):
        batch = [[[0, 255], [128, 64]]]
        before = copy.deepcopy(batch)
        normalize_batch(batch)
        self.assertEqual(batch, before)


class FailureCases(unittest.TestCase):
    def test_bad_pixel_values(self):
        for bad in (-0.5, 255.1, float("nan"), float("inf"), "7", None, True):
            with self.subTest(pixel=bad), self.assertRaises(ValueError):
                normalize_batch([[[0, bad]]])

    def test_bad_shapes(self):
        for bad in ([], [[]], [[[]]], [[[0, 1], [2]]],
                    [[[0, 1]], [[0, 1], [2, 3]]], [[0, 1]], "image"):
            with self.subTest(batch=bad), self.assertRaises(ValueError):
                normalize_batch(bad)

    def test_error_names_the_bad_pixel_position(self):
        with self.assertRaisesRegex(ValueError, r"\(1, 0, 1\)"):
            normalize_batch([[[0, 0]], [[0, 300]]])


class FreshProcessTest(unittest.TestCase):
    def test_cli_runs_in_fresh_process(self):
        out = subprocess.run([sys.executable, "example.py"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("shape=(1, 2, 2)", out)
        self.assertIn("output: [[[0.0, 1.0], [0.502, 0.251]]]", out)
        self.assertIn("negative pixel: ValueError", out)
        self.assertIn("pixel > 255: ValueError", out)


if __name__ == "__main__":
    unittest.main()
