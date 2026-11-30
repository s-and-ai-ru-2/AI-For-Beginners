# Applied Lab R38-T033: Segmentation-Mask Overlap (Per-Class IoU)

## Overview & Lesson Connection
This applied lab complements [Lesson 12: Segmentation](../../README.md) by implementing and comparing evaluation metrics for pixel-level semantic segmentation masks.

### Intersection-over-Union (IoU)
The standard metric for measuring the quality of semantic segmentation is Intersection-over-Union (also known as the Jaccard Index). For any given target class $c$:

$$\text{IoU}(c) = \frac{|\text{Truth}_c \cap \text{Pred}_c|}{|\text{Truth}_c \cup \text{Pred}_c|}$$

### Comparison of Two Computational Approaches
To ensure robustness, this lab implements and verifies two independent computational formulations:
1. **Direct Set-Based Indexing (`compute_iou_direct`)**: Evaluates direct boolean element-wise intersections and unions across the flattened mask arrays.
2. **Contingency / Confusion Table (`compute_iou_table`)**: Computes True Positives ($TP$), False Positives ($FP$), and False Negatives ($FN$) for class $c$:
   $$\text{IoU}(c) = \frac{TP_c}{TP_c + FP_c + FN_c}$$

Both formulations are tested for identical numerical equivalence.

### Policy for Absent Classes
When a class $c$ does not appear in either the ground truth or predicted mask, both the numerator and denominator evaluate to zero ($\frac{0}{0}$). Rather than producing a division error or assuming an arbitrary score of 0 or 1, this implementation returns an explicit documented sentinel value (`None`).

## Contract & Fixtures

| Class | Ground Truth Mask | Predicted Mask | Intersection ($TP$) | Union ($TP + FP + FN$) | Calculated IoU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Class 1** | `[0, 1, 1, 0]` | `[0, 1, 0, 0]` | 1 (index 1) | 2 (indices 1, 2) | **1/2 (0.500)** |
| **Class 0** | `[0, 1, 1, 0]` | `[0, 1, 0, 0]` | 2 (indices 0, 3) | 3 (indices 0, 2, 3) | **2/3 (0.667)** |
| **Class 2** | `[0, 1, 1, 0]` | `[0, 1, 0, 0]` | 0 | 0 | **`None` (Absent Sentinel)** |

## Scope & Limitations
- **Pure Local Fixture**: No heavy vision libraries (OpenCV, torchvision) or GPU required; runs on pure standard library Python.
- **Scope**: Demonstrates the core metric logic used in training loss monitors and benchmark evaluations for models such as U-Net and Mask R-CNN.

## Running Tests & Invocation

```bash
# Run standalone demo
python3 lessons/4-ComputerVision/12-Segmentation/applied-labs/r38-t033/example.py

# Run unit tests via discovery
python3 -m unittest discover -s lessons/4-ComputerVision/12-Segmentation/applied-labs/r38-t033 -p "test_*.py"
```
