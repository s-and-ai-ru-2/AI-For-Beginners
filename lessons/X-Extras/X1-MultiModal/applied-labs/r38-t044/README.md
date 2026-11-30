# Binary classification evaluation

The multimodal lesson demonstrates image classification with CLIP. This lab evaluates fixed binary labels so you can see how the metrics are calculated. The labels are made up for the exercise, and the lab runs without loading CLIP or processing images.

Pair each actual label in `[1, 1, 0, 0]` with the predicted label at the same index in `[1, 0, 1, 0]`. Positive means label `1`. The four pairs `(1, 1)`, `(1, 0)`, `(0, 1)`, `(0, 0)` give one true positive, false negative, false positive, and true negative respectively. With actual labels as rows and predicted labels as columns (both ordered `0`, `1`), the confusion matrix is `[[TN, FP], [FN, TP]]`. Precision is `TP / (TP + FP)` and recall is `TP / (TP + FN)`, so both are `0.5`. Each ratio returns `0.0` when its denominator is zero. In particular, predicting zero positives produces precision `0.0`. Real datasets can have very different class balances.

Run from the repository root with Python 3. The example and tests use only the standard library.

```bash
python3 lessons/X-Extras/X1-MultiModal/applied-labs/r38-t044/example.py
```

Expected output

```json
{"TP":1,"FN":1,"FP":1,"TN":1,"precision":0.5,"recall":0.5}
```

Run the checks from the repository root.

```bash
python3 -m unittest discover -s lessons/X-Extras/X1-MultiModal/applied-labs/r38-t044 -p "test_*.py"
```
