
# R38-T058: Single Perceptron Update

## Objective

This lab demonstrates one prediction and update step of a single perceptron using a two-dimensional input.

It also demonstrates how the program handles invalid input and continues successfully with valid input.

## Initial Values

- Initial weights: `[0, 0]`
- Initial bias: `0`
- Input: `[1, 2]`
- Target: `1`
- Learning rate: `1`

## Prediction

The perceptron calculates the weighted score:

`score = (w1 * x1) + (w2 * x2) + bias`

For the given input:

`score = (0 * 1) + (0 * 2) + 0 = 0`

### Zero-score tie rule

If the score is greater than zero, prediction is `1`.

If the score is zero or less, prediction is `0`.

Therefore, the initial prediction is `0`.

## Weight and Bias Update

The prediction error is:

`error = target - prediction`

`error = 1 - 0 = 1`

The update rule is:

`new_weight = old_weight + learning_rate * error * input`

`new_bias = old_bias + learning_rate * error`

Updated values:

- New weights: `[1, 2]`
- New bias: `1`

## Failure and Recovery

The program first receives an invalid input `[1, None]`.

It raises a `ValueError` because the input must contain valid numbers.

The program then tries again with the valid input `[1, 2]` and completes the update successfully.

## Testing

Run the tests using:

```bash
python3 -m unittest discover -s lessons/3-NeuralNetworks/03-Perceptron/applied-labs/r38-t058 -p "test_*.py"
```

The test suite checks the expected update, zero-score tie rule, missing input, incorrect dimensions, and invalid target.

## Scope and Limitations

- This is a simplified educational example of one perceptron update.
- It uses a two-dimensional input and binary labels (`0` and `1`).
- It does not train a complete neural network.
- It does not demonstrate convergence or real-world classification.
