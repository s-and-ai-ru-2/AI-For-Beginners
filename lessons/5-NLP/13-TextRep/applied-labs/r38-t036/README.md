# R38-T036: Token Budget Preflight

## Purpose

This local fixture demonstrates checking text against a token budget
before passing it to a model.

It uses whitespace splitting as a teaching approximation.
It is not the real tokenizer used by any language model.

## Worked example

Input:

- Text: `one two three four`
- Budget: `3`

The text contains four whitespace-separated tokens. The budget allows
three tokens, so the last token is removed.

Expected output:

```text
Input: one two three four
Budget: 3
Retained tokens: ['one', 'two', 'three']
Truncated count: 1...

## Boundary cases

- Empty input returns no tokens and zero truncation.
- A zero budget retains no tokens.
- A negative budget raises `ValueError`.

## Run

From the repository root:

```bash
python3 lessons/5-NLP/13-TextRep/applied-labs/r38-t036/example.py