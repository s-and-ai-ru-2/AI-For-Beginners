
import math


def validate_vector(vector, name):
    """Check that a vector contains exactly two valid numbers."""

    if vector is None or len(vector) != 2:
        raise ValueError(f"{name} must contain exactly 2 numbers.")

    for value in vector:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must contain valid numbers.")


def perceptron_step(weights, bias, inputs, target, learning_rate):
    """Perform one perceptron prediction and update step."""

    validate_vector(weights, "Weights")
    validate_vector(inputs, "Input")

    if target not in (0, 1):
        raise ValueError("Target must be 0 or 1.")

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    # Step 1: Calculate weighted score
    score = sum(w * x for w, x in zip(weights, inputs)) + bias

    # Step 2: Apply zero-score tie rule
    prediction = 1 if score > 0 else 0

    # Step 3: Calculate prediction error
    error = target - prediction

    # Step 4: Update weights and bias
    new_weights = [
        w + learning_rate * error * x
        for w, x in zip(weights, inputs)
    ]

    new_bias = bias + learning_rate * error

    return prediction, score, new_weights, new_bias


if __name__ == "__main__":
    weights = [0, 0]
    bias = 0
    target = 1
    learning_rate = 1

    print("Initial weights:", weights)
    print("Initial bias:", bias)

    # Failure case: missing input value
    print("\nTrying invalid input:")

    try:
        perceptron_step(
            weights, bias, [1, None], target, learning_rate
        )
    except ValueError as error:
        print("Error:", error)

    # Recovery: try again with valid input
    print("\nTrying valid input:")

    prediction, score, new_weights, new_bias = perceptron_step(
        weights, bias, [1, 2], target, learning_rate
    )

    print("Initial prediction:", prediction)
    print("Weighted score:", score)
    print("Updated weights:", new_weights)
    print("Updated bias:", new_bias)
