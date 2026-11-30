
# R38-T059: Tensor-Shape Contract

## Objective

This lab demonstrates image batch validation and pixel normalization using a small local Python fixture.

The program accepts a numeric image batch in N x H x W format, validates pixel values between 0 and 255, and converts them into the range 0 to 1 without changing the batch shape.

## Input Fixture

```python
batch = [[[0, 255], [128, 64]]]
```

Expected shape: `(1, 2, 2)`

## Normalization Rule

Each pixel is divided by 255.

For example:

- `0 / 255 = 0.0`
- `255 / 255 = 1.0`
- `128 / 255 = 0.50196`
- `64 / 255 = 0.25098`

Expected normalized output:

```python
[[[0.0, 1.0], [0.5019607843137255, 0.25098039215686274]]]
```

The output shape remains `(1, 2, 2)`.

## Controlled Input-Size Experiment

Three configurations were tested using local synthetic fixtures.

| Configuration | Shape | Pixel count | Shape preserved |
|---|---|---:|---|
| Small | (1, 2, 2) | 4 | Yes |
| Medium | (2, 2, 2) | 8 | Yes |
| Large | (1, 4, 4) | 16 | Yes |

### Observations

All three configurations preserved their original shapes.

As the input size increased, the number of pixels processed also increased. This indicates a larger preprocessing workload, but it is not a measurement of actual execution speed or model performance.

## Validation and Failure Cases

The implementation rejects:

- Negative pixel values
- Pixel values greater than 255
- Non-numeric or non-finite values
- Empty batches
- Inconsistent image dimensions

## Run the Example

From the repository root:

```bash
python3 lessons/4-ComputerVision/09-Autoencoders/applied-labs/r38-t059/example.py
```

## Run the Tests

```bash
python3 -m unittest discover -s lessons/4-ComputerVision/09-Autoencoders/applied-labs/r38-t059 -p "test_*.py"
```

The test suite checks normalization, boundary values, invalid pixels, empty batches, inconsistent dimensions, and multiple images.

## Scope and Limitations

- This is a local simulation using synthetic image data.
- It demonstrates preprocessing, not an actual autoencoder.
- No encoder, decoder, latent space, or model training is implemented.
- No real image dataset, GPU, cloud service, or external model is used.
- The experiment checks correctness and input-size workload, not real-world image reconstruction accuracy.
