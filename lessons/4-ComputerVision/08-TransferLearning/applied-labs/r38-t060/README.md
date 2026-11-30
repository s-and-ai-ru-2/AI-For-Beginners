
# R38-T060: Training-Only Imputation

## Objective

This lab demonstrates mean imputation using a small local Python example.

Missing values are replaced using the mean calculated from training data only. The learned mean is stored and reused when transforming validation data.

This separation helps prevent data leakage.

## Input Fixture

Training data:

```python
[2, None, 4]
```

Validation data:

```python
[100, None]
```

## Expected Result

The training mean is:

```text
(2 + 4) / 2 = 3.0
```

The transformed validation data is:

```python
[100, 3.0]
```

The validation value `100` remains unchanged. The missing value is replaced with the stored training mean.

The mean must not be recalculated using validation data.

## Applied Questions

### Question 1: Predict an Output

**Question:** What will be the output when training data `[2, None, 4]` is used to transform validation data `[100, None]`?

**Answer:** `[100, 3.0]`

**Rationale:** The training mean is 3.0. The stored value replaces the missing validation value, while 100 remains unchanged.

**Executable check:** `test_training_mean_and_validation` verifies the learned mean and transformed validation output.

### Question 2: Diagnose a Failure

**Question:** What is wrong if the validation data `[100, None]` becomes `[100, 100]`?

**Answer:** The imputer has incorrectly calculated a new mean using validation data instead of reusing the training mean.

**Rationale:** The only available validation value is 100. Recalculating the mean from validation data would produce 100 and introduce data leakage.

**Executable check:** `test_training_mean_and_validation` expects `[100, 3.0]`, so it detects this incorrect behavior.

### Question 3: Choose a Boundary Policy

**Question:** What should happen if all training values are missing, such as `[None, None]`?

**Answer:** Reject the input with a `ValueError`.

**Rationale:** There are no numeric training observations from which to calculate a valid mean. This example does not use an arbitrary fallback value.

**Executable check:** `test_all_missing_training_data` verifies that the input is rejected.

## Run the Example

From the repository root:

```bash
python3 lessons/4-ComputerVision/08-TransferLearning/applied-labs/r38-t060/example.py
```

Expected output:

```text
Training data: [2, None, 4]
Learned training mean: 3.0
Validation data: [100, None]
Transformed validation data: [100, 3.0]
```

## Run the Tests

```bash
python3 -m unittest discover -s lessons/4-ComputerVision/08-TransferLearning/applied-labs/r38-t060 -p "test_*.py"
```

The test suite checks normal behavior, zero values, all-missing training data, transform-before-fit behavior, and invalid values.

## Scope and Limitations

- This is a local simulation using synthetic Python lists.
- Only mean imputation is implemented.
- The example demonstrates fit/transform separation and a basic data leakage scenario.
- It does not download or train a neural network.
- It does not implement transfer learning, image classification, or real-world model evaluation.
- No GPU, paid service, external dataset, or physical device is required.
- Python 3 standard library is sufficient.
