#!/usr/bin/env bash
# Regenerates the R38-T048 evidence in this folder. Run from the repo root:
#   bash work/R38-T048/run_checks.sh
# Coursework evidence only: leave work/ out of any upstream PR.
set -u
LAB=lessons/5-NLP/13-TextRep/applied-labs/r38-t048
OUT=work/R38-T048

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

def actual(text, budget):
    o = ex.run_batch([(text, budget)])[0]
    if not o["ok"]:
        return {"rejected": o["error"]}
    r = o["result"]
    return {"retained": r.retained, "removed_count": r.removed_count, "truncated": r.truncated}

cases = [
    ("one two three four", 3, {"retained": ["one", "two", "three"], "removed_count": 1, "truncated": True}),
    ("", 3, {"retained": [], "removed_count": 0, "truncated": False}),
    ("one two three four", -1, "rejected"),
    (None, 3, "rejected"),
    ("alpha beta", 3, {"retained": ["alpha", "beta"], "removed_count": 0, "truncated": False}),
]
rows = []
for text, budget, want in cases:
    got = actual(text, budget)
    ok = ("rejected" in got) if want == "rejected" else got == want
    rows.append({"text": text, "budget": budget, "expected": want, "actual": got, "pass": ok})
print(json.dumps({"tokenizer": ex.TOKENIZER_NOTE, "cases": rows,
                  "recovery_batch": [ex.describe(o) for o in ex.run_batch(ex.RECOVERY_REQUESTS)]},
                 indent=2))
PY

# 4. A deliberately wrong expectation must make the suite fail (non-zero exit).
#    Done on a temporary copy, so the real tests are never edited.
TMP=$(mktemp -d)
cp "$LAB"/example.py "$LAB"/test_example.py "$TMP"/
sed -i.bak '/def test_budget_three_truncates_one_token/,/truncated/ s/self.assertEqual(r.removed_count, 1)/self.assertEqual(r.removed_count, 2)/' "$TMP/test_example.py"
{
  echo "Mutation: expect budget 3 on 'one two three four' to remove 2 tokens (wrong; the right answer is 1)"
  grep -n "removed_count, 2)" "$TMP/test_example.py"
  python3 -m unittest discover -s "$TMP" -p "test_*.py" 2>&1 | tail -12
  echo "exit_code: ${PIPESTATUS[0]}"
} > "$OUT/deliberate_failure.log"
rm -rf "$TMP"

echo "Evidence written to $OUT/"
