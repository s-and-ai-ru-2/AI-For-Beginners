"""Tensor-shape contract: validate and normalize an image batch (R38-T049).

Teaching example for lessons/4-ComputerVision/06-IntroCV. Before images go
into a neural network they are usually stacked into a batch and their 0..255
pixel values are scaled to 0..1. This file does exactly that for a tiny,
hand-written GRAYSCALE batch using nested Python lists (no NumPy/OpenCV).

Shape convention (as in the lesson: a 320x200 grayscale image is a 200x320
array, rows first):
    batch[n][h][w]  ->  shape (N, H, W)
    N = number of images, H = rows (height), W = columns (width)

Contract
--------
* [[[0, 255], [128, 64]]] has shape (1, 2, 2) before and after normalizing.
* 0 -> 0.0 and 255 -> 1.0; every value v becomes v / 255.
* A pixel below 0 or above 255 is rejected (ValueError), as are
  non-numeric/non-finite pixels, ragged rows and empty dimensions.
* The input batch is never modified; a new batch is returned.

This verifies PREPROCESSING only. It says nothing about model quality, and
the pixels are synthetic, not from a camera or dataset.
Run ``python3 example.py`` to print the demo.
"""

import math

PIXEL_MIN = 0
PIXEL_MAX = 255


def batch_shape(batch):
    """Return (N, H, W) after checking the batch is a full, non-empty 3-D grid."""
    if not isinstance(batch, list) or len(batch) == 0:
        raise ValueError("batch must be a non-empty list of images (N >= 1)")
    first = batch[0]
    if not isinstance(first, list) or len(first) == 0:
        raise ValueError("image 0 must be a non-empty list of rows (H >= 1)")
    if not isinstance(first[0], list) or len(first[0]) == 0:
        raise ValueError("row 0 of image 0 must be a non-empty list of pixels (W >= 1)")
    n, h, w = len(batch), len(first), len(first[0])
    for i, image in enumerate(batch):
        if not isinstance(image, list) or len(image) != h:
            raise ValueError(f"image {i} does not have H={h} rows")
        for r, row in enumerate(image):
            if not isinstance(row, list) or len(row) != w:
                raise ValueError(f"image {i} row {r} does not have W={w} pixels")
    return (n, h, w)


def _check_pixel(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"pixel at {where} is not a number: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"pixel at {where} is not finite: {value!r}")
    if value < PIXEL_MIN or value > PIXEL_MAX:
        raise ValueError(f"pixel at {where} is {value}, outside {PIXEL_MIN}..{PIXEL_MAX}")


def validate_batch(batch):
    """Check shape and every pixel; return the shape (N, H, W)."""
    shape = batch_shape(batch)
    for n, image in enumerate(batch):
        for h, row in enumerate(image):
            for w, value in enumerate(row):
                _check_pixel(value, (n, h, w))
    return shape


def normalize_batch(batch):
    """Return a new batch with every pixel scaled from 0..255 to 0..1."""
    validate_batch(batch)
    return [[[value / PIXEL_MAX for value in row] for row in image] for image in batch]


DEMO_BATCH = [[[0, 255], [128, 64]]]


def main():
    print("Synthetic grayscale batch, shape convention (N, H, W):")
    print(f"  input:  {DEMO_BATCH}  shape={batch_shape(DEMO_BATCH)}")
    out = normalize_batch(DEMO_BATCH)
    rounded = [[[round(v, 4) for v in row] for row in image] for image in out]
    print(f"  output: {rounded}  shape={batch_shape(out)}")
    print()
    print("Rejected inputs:")
    for label, bad in (("negative pixel", [[[-1, 0]]]),
                       ("pixel > 255", [[[0, 256]]]),
                       ("ragged rows", [[[0, 1], [2]]])):
        try:
            normalize_batch(bad)
            print(f"  {label}: accepted (unexpected)")
        except ValueError as exc:
            print(f"  {label}: ValueError: {exc}")


if __name__ == "__main__":
    main()
