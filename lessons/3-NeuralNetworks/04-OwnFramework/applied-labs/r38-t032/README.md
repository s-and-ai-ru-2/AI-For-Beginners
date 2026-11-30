# Applied Lab R38-T032: Single Perceptron Update with Zero-Score Tie Rule

## Overview & Lesson Connection
This applied lab complements [Lesson 4: Introduction to Neural Networks. Multi-Layered Perceptron](../../README.md) by examining the exact boundary behavior and parameter update mechanics of a single Rosenblatt-style perceptron unit.

### Decision Boundary & Zero-Score Tie Rule
The linear activation score is computed as:
$$z = \mathbf{w} \cdot \mathbf{x} + b$$

In classical binary classification, a decision boundary occurs at $z = 0$. Systems must specify an unambiguous tie-breaking policy when the activation lands exactly on the hyper-plane ($z = 0$):
- **Documented Tie Policy**:
  $$\hat{y} = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \le 0 \end{cases}$$
When $z = 0$, the initial prediction evaluates strictly to class `0`.

### Perceptron Update Rule
When error $e = y - \hat{y} \ne 0$, parameters update according to:
$$\mathbf{w}' = \mathbf{w} + \eta \cdot (y - \hat{y}) \cdot \mathbf{x}$$
$$b' = b + \eta \cdot (y - \hat{y})$$

## Contract & Fixtures

| Weights $\mathbf{w}$ | Bias $b$ | Input $\mathbf{x}$ | Target $y$ | Score $z$ | Init Pred $\hat{y}$ | Error $e$ | $\eta$ | Updated $\mathbf{w}'$ | Updated $b'$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `[0, 0]` | `0.0` | `[1, 2]` | `1` | `0.0` | `0` (tie rule) | `1` | `1.0` | `[1, 2]` | `1.0` |
| `[1, -1]` | `0.0` | `[2, 2]` | `0` | `0.0` | `0` (tie rule) | `0` | `1.0` | `[1, -1]` | `0.0` (no change) |
| `[1, 1]` | `0.0` | `[2, 3]` | `0` | `5.0` | `1` | `-1` | `0.5` | `[0.0, -0.5]` | `-0.5` |

## Scope & Limitations
- **Pure Local Fixture**: No PyTorch, TensorFlow, GPU, or external library required.
- **Scope**: Demonstrates the discrete step function and linear thresholding underpinning feed-forward networks before transitioning to continuous sigmoid activations and backpropagation.

## Running Tests & Invocation

```bash
# Run standalone demo
python3 lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t032/example.py

# Run unit tests via discovery
python3 -m unittest discover -s lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t032 -p "test_*.py"
```
