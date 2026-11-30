"""Applied Lab R38-T032: Single Perceptron Update with Zero-Score Tie Rule.

This module provides a minimal, self-contained implementation of a single perceptron
prediction and update step on 2D fixtures with an explicit zero-score tie rule.

Core Contract:
- Linear score: z = sum(w_i * x_i) + b
- Zero-score tie rule:
    If z > 0: prediction = 1
    If z <= 0: prediction = 0  (explicit tie rule: score of 0 predicts class 0)
- Perceptron update:
    error = target - prediction
    w'_i = w_i + learning_rate * error * x_i
    b'   = b   + learning_rate * error
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class PerceptronState:
    """Represents the parameter state of a single perceptron."""

    weights: list[float]
    bias: float

    def copy(self) -> PerceptronState:
        return PerceptronState(weights=list(self.weights), bias=float(self.bias))


def compute_score(weights: Sequence[float], bias: float, x: Sequence[float]) -> float:
    """Compute the linear weighted sum plus bias."""
    if len(weights) != len(x):
        raise ValueError(
            f"Dimension mismatch: weights length {len(weights)} != input length {len(x)}"
        )
    return sum(w * xi for w, xi in zip(weights, x)) + bias


def predict(weights: Sequence[float], bias: float, x: Sequence[float]) -> int:
    """Predict binary class 0 or 1.

    Zero-score tie rule:
    z > 0  -> 1
    z <= 0 -> 0 (a score of 0 ties to class 0)
    """
    z = compute_score(weights, bias, x)
    return 1 if z > 0.0 else 0


def perceptron_step(
    weights: Sequence[float],
    bias: float,
    x: Sequence[float],
    target: int,
    learning_rate: float = 1.0,
) -> tuple[PerceptronState, int, int]:
    """Execute one perceptron prediction and parameter update step.

    Args:
        weights: Current weight vector [w1, w2, ...].
        bias: Current scalar bias b.
        x: Input feature vector [x1, x2, ...].
        target: True class label in {0, 1}.
        learning_rate: Update rate eta > 0.

    Returns:
        tuple of (new_state, initial_prediction, error)

    Raises:
        ValueError: On dimension mismatch, invalid target, or non-positive learning rate.
    """
    if len(weights) != len(x):
        raise ValueError(f"Dimension mismatch: len(weights)={len(weights)} != len(x)={len(x)}")
    if target not in (0, 1):
        raise ValueError(f"Target must be 0 or 1, got {target}")
    if learning_rate <= 0:
        raise ValueError(f"Learning rate must be positive, got {learning_rate}")

    initial_pred = predict(weights, bias, x)
    error = target - initial_pred

    new_weights = [w + learning_rate * error * xi for w, xi in zip(weights, x)]
    new_bias = bias + learning_rate * error

    return PerceptronState(weights=new_weights, bias=new_bias), initial_pred, error


def run_demo() -> int:
    """Demonstrate the contract fixture from Issue #27."""
    w_init = [0.0, 0.0]
    b_init = 0.0
    x = [1.0, 2.0]
    target = 1
    lr = 1.0

    print("=== R38-T032: Single Perceptron Step Demonstration ===")
    print(f"Initial weights: {w_init}, bias: {b_init}")
    print(f"Input: {x}, Target: {target}, Learning rate: {lr}")

    new_state, pred, err = perceptron_step(w_init, b_init, x, target, lr)
    print(f"Initial prediction: {pred} (Error: {err})")
    print(f"Updated weights: {new_state.weights}, Updated bias: {new_state.bias}")
    return 0


if __name__ == "__main__":
    run_demo()
