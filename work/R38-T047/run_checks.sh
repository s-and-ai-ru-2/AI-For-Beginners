#!/usr/bin/env bash
# Regenerates the R38-T047 evidence in this folder. Run from the repo root:
#   bash work/R38-T047/run_checks.sh
# Coursework evidence only: leave work/ out of any upstream PR.
set -u
LAB=lessons/5-NLP/16-RNN/applied-labs/r38-t047
OUT=work/R38-T047

{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "python: $(python3 --version 2>&1)"
  echo "platform: $(uname -sr)"
  echo "git_commit: $(git rev-parse --short HEAD)"
} > "$OUT/versions.txt"

# 1. Real test run.
python3 -m unittest discover -s "$LAB" -p "test_*.py" -v > "$OUT/test_run.log" 2>&1
echo "exit_code: $?" >> "$OUT/test_run.log"

# 2. Example output in a fresh process.
python3 "$LAB/example.py" > "$OUT/example_output.txt" 2>&1

# 3. Inputs, expected and actual values as JSON.
python3 - "$LAB" > "$OUT/expected_vs_actual.json" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])
import example as ex
cases = [
    ([1, 0], [1, 0], 1.0),
    ([1, 0], [0, 1], 0.0),
    ([0, 0], [1, 0], None),
    ([1, 0], [0, 0], None),
]
rows = []
for a, b, want in cases:
    got = ex.cosine_similarity(a, b)
    rows.append({"a": a, "b": b, "expected": want, "actual": got, "pass": got == want})
naive, fixed = ex.question_2_diagnose()
print(json.dumps({
    "contract": rows,
    "questions": {
        "Q1_predict": {"input": [ex.Q1_A, ex.Q1_B], "expected": 0.96,
                       "actual": ex.question_1_predict()},
        "Q2_diagnose": {"input": [ex.Q2_INITIAL_STATE, ex.Q2_STATE_AFTER_ONE_STEP],
                        "expected": {"naive": "ZeroDivisionError", "fixed": None},
                        "actual": {"naive": naive, "fixed": fixed}},
        "Q3_policy": {"query": ex.Q3_QUERY, "table": ex.Q3_TABLE,
                      "expected": {"skip": ["opposite", -1.0], "score_zero": ["padding", 0.0],
                                   "raise": "ValueError"},
                      "actual": ex.question_3_policy()},
    },
}, indent=2))
PY

# 4. A deliberately wrong expectation must make the suite fail (non-zero exit).
#    Done on a temporary copy, so the real tests are never edited.
TMP=$(mktemp -d)
cp "$LAB"/example.py "$LAB"/test_example.py "$TMP"/
sed -i.bak 's/self.assertEqual(cosine_similarity(\[1, 0\], \[0, 1\]), 0.0)/self.assertEqual(cosine_similarity([1, 0], [0, 1]), 1.0)/' "$TMP/test_example.py"
{
  echo "Mutation: expect [1,0] vs [0,1] == 1.0 (wrong; the right answer is 0.0)"
  grep -n "cosine_similarity(\[1, 0\], \[0, 1\]), 1.0" "$TMP/test_example.py"
  python3 -m unittest discover -s "$TMP" -p "test_*.py" 2>&1 | tail -12
  echo "exit_code: ${PIPESTATUS[0]}"
} > "$OUT/deliberate_failure.log"
rm -rf "$TMP"

echo "Evidence written to $OUT/"
