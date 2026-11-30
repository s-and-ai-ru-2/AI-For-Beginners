import json
from itertools import product


def evaluate(y_true, y_pred):
    """Count binary outcomes and return 0.0 for an undefined ratio."""
    if len(y_true) != len(y_pred):
        raise ValueError("actual and predicted label counts must match")

    counts = dict.fromkeys(product((0, 1), repeat=2), 0)
    for actual, predicted in zip(y_true, y_pred):
        if actual not in (0, 1) or predicted not in (0, 1):
            raise ValueError("labels must be 0 or 1")
        counts[actual, predicted] += 1

    tp, fn, fp, tn = counts[1, 1], counts[1, 0], counts[0, 1], counts[0, 0]
    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate([1, 1, 0, 0], [1, 0, 1, 0])))
