# Token-budget preflight

The NER lesson uses tokens as the units to label. This lab shows how a preflight check can track which tokens would reach a later step. Splitting on whitespace is a teaching approximation. A real model may split words into subwords, handle punctuation separately, and add special tokens.

With the input `one two three four` and a budget of `3`, the trace records the budget, the split tokens, and the retained and removed portions. The invariant is that concatenating the retained and removed lists reconstructs the split tokens, and the reported count equals the length of the removed list. Empty input retains zero tokens, a zero budget removes every token, and a negative budget raises `ValueError`.

Run from the repository root with Python 3. The example and tests use only the standard library.

```bash
python3 lessons/5-NLP/19-NER/applied-labs/r38-t041/example.py
```

Expected output

```json
{"budget":3,"tokens":["one","two","three","four"],"retained":["one","two","three"],"removed":["four"],"removed_count":1,"truncated":true}
```

Run the checks from the repository root.

```bash
python3 -m unittest discover -s lessons/5-NLP/19-NER/applied-labs/r38-t041 -p "test_*.py"
```
