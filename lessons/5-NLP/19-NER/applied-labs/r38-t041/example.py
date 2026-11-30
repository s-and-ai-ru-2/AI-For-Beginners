import json


def preflight(text, budget):
    """Return the split, truncation, and reporting states for a token budget."""
    if budget < 0:
        raise ValueError("budget must be nonnegative")

    tokens = text.split()
    retained = tokens[:budget]
    removed = tokens[budget:]
    return {
        "budget": budget,
        "tokens": tokens,
        "retained": retained,
        "removed": removed,
        "removed_count": len(removed),
        "truncated": bool(removed),
    }


if __name__ == "__main__":
    print(json.dumps(preflight("one two three four", 3)))
