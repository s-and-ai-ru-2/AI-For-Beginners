# Applied lab R38-T050: bounding-box intersection over union (boundary cases)

A small, standard-library-only example for the [Object Detection](../../README.md) lesson.

## How this connects to the lesson

The lesson introduces **Intersection over Union (IoU)**: the area where two boxes overlap divided by the area they cover together. It is 1 for identical boxes and 0 for disjoint ones, and it is used for IoU thresholds, AP/mAP and non-maximum suppression. This lab implements IoU for two boxes and pins down the edge cases precisely.

**Coordinate convention:** the same as the lesson's [PyTorch notebook](../../ObjectDetectionPyTorch.ipynb) and `torchvision`.

```
box = [x1, y1, x2, y2]        top-left and bottom-right corners
width = x2 - x1, height = y2 - y1, area = width * height   (no "+1 pixel")
IoU(A, B) = area(A ∩ B) / (area(A) + area(B) - area(A ∩ B))
```

Integer inputs return an exact `Fraction`, so `1/7` is exactly one seventh. Float inputs return a float.

**Where the simplification stops:**
- Two boxes at a time; there is no IoU matrix, NMS or mAP.
- Axis-aligned boxes only, with no rotated boxes.
- The boxes are hand-written fixtures. No detector is run, and nothing here measures the accuracy of a real model.

## Prerequisites

Python 3 (standard library only). No NumPy, PyTorch, images or GPU.

## Run it

From the repository root:

```bash
python3 lessons/4-ComputerVision/11-ObjectDetection/applied-labs/r38-t050/example.py
python3 -m unittest discover -s lessons/4-ComputerVision/11-ObjectDetection/applied-labs/r38-t050 -p "test_*.py"
```

Expected output of `example.py`:

```
Convention: [x1, y1, x2, y2], area = (x2 - x1) * (y2 - y1)

Valid cases:
  issue example: partial overlap   [0, 0, 2, 2] vs [1, 1, 3, 3]: IoU = 1/7
  identical boxes                  [0, 0, 2, 2] vs [0, 0, 2, 2]: IoU = 1
  disjoint boxes (gap)             [0, 0, 1, 1] vs [5, 5, 6, 6]: IoU = 0
  smallest valid: identical 1x1    [0, 0, 1, 1] vs [0, 0, 1, 1]: IoU = 1
  boundary: touching edge          [0, 0, 1, 1] vs [1, 0, 2, 1]: IoU = 0
  boundary: touching corner        [0, 0, 1, 1] vs [1, 1, 2, 2]: IoU = 0
  containment: 1x1 inside 2x2      [0, 0, 2, 2] vs [0, 0, 1, 1]: IoU = 1/4

Invalid cases (compared with [0, 0, 1, 1]):
  inverted x (x2 < x1)   ValueError: a is inverted (x2 < x1 or y2 < y1): [2, 0, 0, 2]
  inverted y (y2 < y1)   ValueError: a is inverted (x2 < x1 or y2 < y1): [0, 2, 2, 0]
  zero width             ValueError: a has zero width or height (area 0): [1, 0, 1, 2]
  zero height            ValueError: a has zero width or height (area 0): [0, 1, 2, 1]
```

The test run should report `Ran 20 tests` and `OK`, and exit with status 0.

## Why `[0,0,2,2]` and `[1,1,3,3]` give 1/7

- Each box is 2 × 2, so each has area **4**.
- They overlap in the square `[1,1,2,2]`, which has area **1**.
- Union = 4 + 4 − 1 = **7**, so IoU = **1/7** ≈ 0.143.

The convention matters. Under a pixel-inclusive "+1" convention, each box would be 3 × 3 = 9 and the overlap 2 × 2 = 4, giving 4/14 = **2/7**. The tests check that this lab gives 1/7, not 2/7.

## Boundary decisions

| Case | Example | Decision | Why |
|---|---|---|---|
| **Smallest valid box** | `[0,0,1,1]` | accepted, area 1 | the smallest box with positive width and height on integer coordinates |
| **Touching edge** | `[0,0,1,1]` vs `[1,0,2,1]` | IoU **0** | the shared edge has width 0, so the overlap area is 0; touching is not overlapping |
| **Touching corner** | `[0,0,1,1]` vs `[1,1,2,2]` | IoU **0** | a single shared point has area 0 |
| **Just past touching** | `[0,0,1,1]` vs `[0.5,0,1.5,1]` | IoU **> 0** | any positive overlap counts |
| **Inverted box** | `[2,0,0,2]` (x2 < x1) | **rejected** (`ValueError`) | corners in the wrong order mean the box is malformed, not empty |
| **Zero width or height** | `[1,0,1,2]` | **rejected** (`ValueError`) | its area is 0, so IoU of two identical degenerate boxes would be 0/0, which is undefined |

**Note:** the lesson notebook avoids dividing by zero with `max(union, 1e-9)`, which quietly returns 0 for degenerate boxes. This lab rejects them up front instead, so a malformed box can't pass unnoticed.

Also accepted: float coordinates, negative coordinates, and containment (`[0,0,1,1]` inside `[0,0,2,2]` → 1/4). IoU is symmetric: `iou(a, b) == iou(b, a)`.

Also rejected: a box without exactly 4 values, and non-numeric, boolean or NaN values.

## What the tests cover

- **Contract:** 1/7, identical boxes → 1, disjoint boxes → 0, inverted boxes rejected.
- **Rationale:** the areas and intersection behind 1/7, and the "+1 convention gives 2/7" comparison.
- **Boundary:**
  - smallest valid box
  - touching edge and touching corner
  - just past touching
  - containment
  - symmetry
  - floats
  - negative coordinates
  - the whole fixture table
- **Invalid:** zero width or height, an invalid second box, wrong shape or type, and the fixture's invalid cases.
- **Fresh process:** `example.py` is run in a new Python interpreter, and its printed output is checked.

If you change an expected value (for example, assert that the issue example gives `2/7`), the suite fails with a non-zero exit code.
