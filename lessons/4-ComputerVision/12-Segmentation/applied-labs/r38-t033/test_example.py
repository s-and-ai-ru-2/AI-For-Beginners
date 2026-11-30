"""Unit tests for Applied Lab R38-T033: Segmentation-Mask Overlap."""

import unittest

from example import (
    ABSENT_CLASS_SENTINEL,
    compare_iou_methods,
    compute_iou_direct,
    compute_iou_table,
)


class TestSegmentationOverlap(unittest.TestCase):
    """Test suite for per-class IoU calculations and approach comparison."""

    def test_assignment_contract_fixture(self):
        """truth [0,1,1,0], prediction [0,1,0,0]: class1 IoU=1/2, class0 IoU=2/3."""
        truth = [0, 1, 1, 0]
        prediction = [0, 1, 0, 0]

        # Test Direct approach
        iou_direct = compute_iou_direct(truth, prediction)
        self.assertAlmostEqual(iou_direct[1], 1 / 2, places=6)
        self.assertAlmostEqual(iou_direct[0], 2 / 3, places=6)

        # Test Table approach
        iou_table = compute_iou_table(truth, prediction)
        self.assertAlmostEqual(iou_table[1], 1 / 2, places=6)
        self.assertAlmostEqual(iou_table[0], 2 / 3, places=6)

    def test_absent_class_policy(self):
        """Classes absent from both masks must return the documented sentinel."""
        truth = [0, 1, 1, 0]
        prediction = [0, 1, 0, 0]
        classes_with_absent = [0, 1, 2, 99]

        res = compute_iou_direct(truth, prediction, classes=classes_with_absent)
        self.assertIs(res[2], ABSENT_CLASS_SENTINEL)
        self.assertIs(res[99], ABSENT_CLASS_SENTINEL)

        res_table = compute_iou_table(truth, prediction, classes=classes_with_absent)
        self.assertIs(res_table[2], ABSENT_CLASS_SENTINEL)
        self.assertIs(res_table[99], ABSENT_CLASS_SENTINEL)

    def test_approaches_equivalence(self):
        """Direct and Table methods must produce identical results across multiple fixtures."""
        fixtures = [
            ([0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 2]),
            ([1, 1, 1, 1], [1, 1, 1, 1], [0, 1]),
            ([0, 0, 0, 0], [1, 1, 1, 1], [0, 1]),
            ([0, 1, 2, 0, 1, 2], [0, 2, 1, 0, 1, 2], [0, 1, 2, 3]),
        ]
        for truth, pred, clss in fixtures:
            cmp = compare_iou_methods(truth, pred, clss)
            self.assertTrue(cmp["equivalent"], f"Failed on fixture: {truth} vs {pred}")

    def test_perfect_overlap(self):
        """Identical masks should give IoU = 1.0 for present classes."""
        truth = [0, 1, 2, 1, 0]
        prediction = [0, 1, 2, 1, 0]
        res = compute_iou_direct(truth, prediction)
        for c in (0, 1, 2):
            self.assertAlmostEqual(res[c], 1.0, places=6)

    def test_zero_overlap(self):
        """Non-overlapping predictions for a class should give IoU = 0.0."""
        truth = [1, 1, 1]
        prediction = [0, 0, 0]
        res = compute_iou_direct(truth, prediction, classes=[0, 1])
        self.assertAlmostEqual(res[0], 0.0)
        self.assertAlmostEqual(res[1], 0.0)

    def test_mask_length_mismatch_raises(self):
        """Mismatched mask sizes must raise ValueError."""
        with self.assertRaises(ValueError):
            compute_iou_direct([0, 1], [0, 1, 0])
        with self.assertRaises(ValueError):
            compute_iou_table([0, 1], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
