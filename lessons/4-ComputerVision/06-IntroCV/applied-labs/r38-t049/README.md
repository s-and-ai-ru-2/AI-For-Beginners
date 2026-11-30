# Applied lab R38-T049: tensor-shape contract (runnable concept example)

A small, standard-library-only example for the [Introduction to Computer Vision](../../README.md) lesson.

## How this connects to the lesson

The lesson explains that an image is stored as an array, with **rows first**. A 320×200 grayscale image becomes a 200×320 array, and the lesson suggests pre-processing images before they go into a neural network. This lab does the most basic pre-processing step on a **batch** of images:

| Lesson concept | In this lab |
|---|---|
| Image as an array, rows first | `batch[n][h][w]`, with shape **(N, H, W)** |
| Batch dimension | **N**, the number of images stacked together |
| Spatial dimensions | **H** = rows (height), **W** = columns (width) |
| Pixel values 0..255 | checked by `validate_batch()`; anything outside is rejected |
| Normalization before a network | `normalize_batch()` divides every pixel by 255, giving 0..1 |

The public functions are:
- `batch_shape(batch)`: returns `(N, H, W)`.
- `validate_batch(batch)`: checks the shape and every pixel, then returns the shape.
- `normalize_batch(batch)`: returns a **new** batch with the same shape and values in 0..1.

**Where the simplification stops:**
- Grayscale only, with no colour channel. A colour image would be (N, H, W, 3), and the lesson notes that OpenCV stores colour as BGR.
- Nested Python lists are used instead of NumPy arrays, and no OpenCV is used.
- Only division by 255 is done. There is no resizing, blurring or mean/std standardization.
- The pixels are **synthetic** values typed by hand. This verifies preprocessing only, **not** model quality.

## Prerequisites

Python 3 (standard library only). No image files, OpenCV, NumPy, GPU or camera.

## Run it

From the repository root:

```bash
python3 lessons/4-ComputerVision/06-IntroCV/applied-labs/r38-t049/example.py
python3 -m unittest discover -s lessons/4-ComputerVision/06-IntroCV/applied-labs/r38-t049 -p "test_*.py"
```

Expected output of `example.py`:

```
Synthetic grayscale batch, shape convention (N, H, W):
  input:  [[[0, 255], [128, 64]]]  shape=(1, 2, 2)
  output: [[[0.0, 1.0], [0.502, 0.251]]]  shape=(1, 2, 2)

Rejected inputs:
  negative pixel: ValueError: pixel at (0, 0, 0) is -1, outside 0..255
  pixel > 255: ValueError: pixel at (0, 0, 1) is 256, outside 0..255
  ragged rows: ValueError: image 0 row 1 does not have W=2 pixels
```

(The output values are rounded to 4 decimal places for display: 128/255 ≈ 0.502 and 64/255 ≈ 0.251.)

The test run should report `Ran 16 tests` and `OK`, and exit with status 0.

## Contract

| Input | Result |
|---|---|
| `[[[0, 255], [128, 64]]]` | shape stays `(1, 2, 2)`; `0 → 0.0`, `255 → 1.0`, `128 → 128/255`, `64 → 64/255` |
| pixel exactly `0` or `255` | accepted |
| pixel `< 0` or `> 255` (for example `-1`, `-0.5`, `255.1`, `256`) | `ValueError` naming the pixel position `(n, h, w)` |
| NaN, infinity, text, `None`, `True`/`False` as a pixel | `ValueError` |
| empty batch, image or row; ragged rows; images of different sizes | `ValueError` |

The input batch is never changed; `normalize_batch` builds a new one.

## What the tests cover

- **Contract:** shape `(1, 2, 2)` is kept, 0→0 and 255→1, 128 and 64 are divided by 255, and pixels below 0 or above 255 are rejected.
- **Normal and boundary:**
  - all outputs fall within 0..1
  - a 3-image batch keeps its shape
  - the smallest valid batch, `(1, 1, 1)`
  - exactly 0 and 255 are accepted
  - float pixels are accepted
  - H is rows and W is columns
  - the input is not modified
- **Failure:** bad pixel values, bad shapes, and an error message that names the position of the bad pixel.
- **Fresh process:** `example.py` is run in a new Python interpreter, and its printed output is checked.

If you change an expected value (for example, assert that 255 maps to `0.5`), the suite fails with a non-zero exit code.
