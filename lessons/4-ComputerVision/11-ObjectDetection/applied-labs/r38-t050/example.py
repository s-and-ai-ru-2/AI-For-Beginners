"""Bounding-box intersection over union, with boundary cases (R38-T050).

Teaching example for lessons/4-ComputerVision/11-ObjectDetection.

Coordinate convention (same as the lesson's ObjectDetectionPyTorch notebook
and torchvision): a box is [x1, y1, x2, y2] = top-left and bottom-right
corners on a continuous plane, with

    width = x2 - x1, height = y2 - y1, area = width * height

(no "+1 pixel" correction). Under this convention:

* [0,0,2,2] and [1,1,3,3] -> IoU = 1/7  (intersection 1, union 4 + 4 - 1 = 7)
* identical boxes          -> IoU = 1
* disjoint boxes           -> IoU = 0

Boundary decisions
------------------
* Touching boxes (sharing only an edge or a corner) have intersection area 0,
  so IoU = 0. Touching is not overlapping.
* An inverted box (x2 < x1 or y2 < y1) is rejected with ValueError.
* A zero-width or zero-height box (x2 == x1 or y2 == y1) is ALSO rejected:
  it has area 0, so the IoU of two identical degenerate boxes would be
  0 / 0. Rejecting it is clearer than returning a made-up number.
* The smallest valid integer box is therefore 1 x 1, e.g. [0, 0, 1, 1].

The boxes are hand-written fixtures; nothing here runs or evaluates a
detector. Run ``python3 example.py`` to print the fixture table.
"""

import math
from fractions import Fraction


def validate_box(box, name="box"):
    """Check box is [x1, y1, x2, y2] with x2 > x1 and y2 > y1; return it as a tuple."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"{name} must be a list of 4 numbers [x1, y1, x2, y2]")
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float, Fraction)):
            raise ValueError(f"{name} contains a non-numeric value: {v!r}")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError(f"{name} contains a non-finite value: {v!r}")
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError(f"{name} is inverted (x2 < x1 or y2 < y1): {list(box)}")
    if x2 == x1 or y2 == y1:
        raise ValueError(f"{name} has zero width or height (area 0): {list(box)}")
    return (x1, y1, x2, y2)


def box_area(box):
    x1, y1, x2, y2 = validate_box(box)
    return (x2 - x1) * (y2 - y1)


def intersection_area(a, b):
    ax1, ay1, ax2, ay2 = validate_box(a, "a")
    bx1, by1, bx2, by2 = validate_box(b, "b")
    w = min(ax2, bx2) - max(ax1, bx1)
    h = min(ay2, by2) - max(ay1, by1)
    # Negative means a gap; zero means the boxes only touch. Both give 0.
    return max(w, 0) * max(h, 0)


def iou(a, b):
    """Intersection over union of two valid boxes, in [0, 1].

    Integer or Fraction inputs give an exact Fraction; float inputs a float.
    """
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    if isinstance(inter, int) and isinstance(union, int):
        return Fraction(inter, union)
    return inter / union


# Fixture: the smallest valid, boundary and invalid cases.
VALID_CASES = [
    ("issue example: partial overlap", [0, 0, 2, 2], [1, 1, 3, 3], Fraction(1, 7)),
    ("identical boxes", [0, 0, 2, 2], [0, 0, 2, 2], Fraction(1)),
    ("disjoint boxes (gap)", [0, 0, 1, 1], [5, 5, 6, 6], Fraction(0)),
    ("smallest valid: identical 1x1", [0, 0, 1, 1], [0, 0, 1, 1], Fraction(1)),
    ("boundary: touching edge", [0, 0, 1, 1], [1, 0, 2, 1], Fraction(0)),
    ("boundary: touching corner", [0, 0, 1, 1], [1, 1, 2, 2], Fraction(0)),
    ("containment: 1x1 inside 2x2", [0, 0, 2, 2], [0, 0, 1, 1], Fraction(1, 4)),
]

INVALID_CASES = [
    ("inverted x (x2 < x1)", [2, 0, 0, 2]),
    ("inverted y (y2 < y1)", [0, 2, 2, 0]),
    ("zero width", [1, 0, 1, 2]),
    ("zero height", [0, 1, 2, 1]),
]


def main():
    print("Convention: [x1, y1, x2, y2], area = (x2 - x1) * (y2 - y1)")
    print()
    print("Valid cases:")
    for label, a, b, _ in VALID_CASES:
        print(f"  {label:<32} {a} vs {b}: IoU = {iou(a, b)}")
    print()
    print("Invalid cases (compared with [0, 0, 1, 1]):")
    for label, box in INVALID_CASES:
        try:
            iou(box, [0, 0, 1, 1])
            print(f"  {label:<22} accepted (unexpected)")
        except ValueError as exc:
            print(f"  {label:<22} ValueError: {exc}")


if __name__ == "__main__":
    main()
