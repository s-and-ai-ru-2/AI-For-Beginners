def token_budget_preflight(text, budget):
    """
    Simple whitespace-token budget check.

    This is a teaching approximation, not a real AI tokenizer.
    """
    if budget < 0:
        raise ValueError("Budget cannot be negative")

    tokens = text.split()
    retained_tokens = tokens[:budget]
    truncated_count = len(tokens) - len(retained_tokens)

    return retained_tokens, truncated_count


def main():
    text = "one two three four"
    budget = 3

    retained, truncated = token_budget_preflight(text, budget)

    print("Input:", text)
    print("Budget:", budget)
    print("Retained tokens:", retained)
    print("Truncated count:", truncated)


if __name__ == "__main__":
    main()