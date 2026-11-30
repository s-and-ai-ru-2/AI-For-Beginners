"""Applied Lab R38-T033: Segmentation-Mask Overlap (Per-Class IoU).

This module calculates per-class Intersection-over-Union (IoU, or Jaccard index)
from discrete integer label masks, providing an explicit policy for absent classes
and comparing two independent computational approaches.

Core Contract:
- truth: [0, 1, 1, 0]
- prediction: [0, 1, 0, 0]
- Class 1: intersection = 1, union = 2 -> IoU = 1/2 = 0.5
- Class 0: intersection = 2, union = 3 -> IoU = 2/3 = 0.666666...
- Absent class policy: When union == 0, returns documented sentinel None.
"""

from __future__ import annotations

from typing import Any, Sequence

# Documented sentinel for classes completely absent from both masks
ABSENT_CLASS_SENTINEL: Any = None


def compute_iou_direct(
    truth: Sequence[int],
    prediction: Sequence[int],
    classes: Sequence[int] | None = None,
    sentinel: Any = ABSENT_CLASS_SENTINEL,
) -> dict[int, float | Any]:
    """Approach 1: Direct boolean set-based calculation.

    For each class c:
      intersection = count(truth == c AND prediction == c)
      union = count(truth == c OR prediction == c)
      iou = intersection / union (or sentinel if union == 0)
    """
    if len(truth) != len(prediction):
        raise ValueError(
            f"Mask size mismatch: len(truth)={len(truth)} != len(prediction)={len(prediction)}"
        )

    if classes is None:
        classes = sorted(set(truth) | set(prediction))

    results = {}
    for c in classes:
        intersection = sum(1 for t, p in zip(truth, prediction) if t == c and p == c)
        union = sum(1 for t, p in zip(truth, prediction) if t == c or p == c)

        if union == 0:
            results[c] = sentinel
        else:
            results[c] = intersection / union

    return results


def compute_iou_table(
    truth: Sequence[int],
    prediction: Sequence[int],
    classes: Sequence[int] | None = None,
    sentinel: Any = ABSENT_CLASS_SENTINEL,
) -> dict[int, float | Any]:
    """Approach 2: Confusion table / contingency counting calculation.

    For each class c:
      True Positives (TP): truth == c and prediction == c
      False Positives (FP): truth != c and prediction == c
      False Negatives (FN): truth == c and prediction != c
      union = TP + FP + FN
      iou = TP / union
    """
    if len(truth) != len(prediction):
        raise ValueError(
            f"Mask size mismatch: len(truth)={len(truth)} != len(prediction)={len(prediction)}"
        )

    if classes is None:
        classes = sorted(set(truth) | set(prediction))

    results = {}
    for c in classes:
        tp = sum(1 for t, p in zip(truth, prediction) if t == c and p == c)
        fp = sum(1 for t, p in zip(truth, prediction) if t != c and p == c)
        fn = sum(1 for t, p in zip(truth, prediction) if t == c and p != c)
        union = tp + fp + fn

        if union == 0:
            results[c] = sentinel
        else:
            results[c] = tp / union

    return results


def compare_iou_methods(
    truth: Sequence[int],
    prediction: Sequence[int],
    classes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compare direct and contingency-table approaches to demonstrate equivalence."""
    res_direct = compute_iou_direct(truth, prediction, classes)
    res_table = compute_iou_table(truth, prediction, classes)

    equivalent = True
    for c in res_direct:
        v1 = res_direct[c]
        v2 = res_table[c]
        if v1 is None and v2 is None:
            continue
        if v1 is None or v2 is None or abs(v1 - v2) > 1e-9:
            equivalent = False
            break

    return {
        "direct": res_direct,
        "table": res_table,
        "equivalent": equivalent,
    }


def run_demo() -> int:
    """Run demonstration with the assignment contract fixture."""
    truth = [0, 1, 1, 0]
    prediction = [0, 1, 0, 0]
    classes = [0, 1, 2]  # class 2 is absent from both

    print("=== R38-T033: Segmentation-Mask Overlap Comparison Demo ===")
    print(f"Truth mask:      {truth}")
    print(f"Prediction mask: {prediction}")
    print(f"Evaluating classes: {classes} (class 2 absent from both)")

    comparison = compare_iou_methods(truth, prediction, classes)
    print("\nApproach 1 (Direct boolean sets):", comparison["direct"])
    print("Approach 2 (Confusion table counts):", comparison["table"])
    print("Both approaches match identically:", comparison["equivalent"])
    return 0


if __name__ == "__main__":
    run_demo()
