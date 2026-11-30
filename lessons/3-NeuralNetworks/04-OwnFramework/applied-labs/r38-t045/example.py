import json


def train_once(weights, bias, learning_rate, load_example):
    """Load one labeled input through an adapter and apply one update."""
    features, target = load_example()
    if len(features) != len(weights):
        raise ValueError("feature and weight counts must match")
    if target not in (0, 1):
        raise ValueError("target must be 0 or 1")

    score = sum(weight * value for weight, value in zip(weights, features)) + bias
    prediction = int(score > 0)
    adjustment = learning_rate * (target - prediction)

    return {
        "score": score,
        "prediction": prediction,
        "weights": [weight + adjustment * value
                    for weight, value in zip(weights, features)],
        "bias": bias + adjustment,
    }


def local_example():
    """Return one deterministic labeled record."""
    return [1, 2], 1


if __name__ == "__main__":
    print(json.dumps(train_once([0, 0], 0, 1, local_example)))
