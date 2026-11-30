#!/usr/bin/env bash
# Regenerates the R38-T049 evidence in this folder. Run from the repo root:
#   bash work/R38-T049/run_checks.sh
# Coursework evidence only: leave work/ out of any upstream PR.
set -u
LAB=lessons/4-ComputerVision/06-IntroCV/applied-labs/r38-t049
OUT=work/R38-T049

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

batch = [[[0, 255], [128, 64]]]
out = ex.normalize_batch(batch)
rows = [
    {"check": "input shape", "expected": [1, 2, 2], "actual": list(ex.batch_shape(batch))},
    {"check": "output shape", "expected": [1, 2, 2], "actual": list(ex.batch_shape(out))},
    {"check": "0 -> 0", "expected": 0.0, "actual": out[0][0][0]},
    {"check": "255 -> 1", "expected": 1.0, "actual": out[0][0][1]},
    {"check": "128 -> 128/255", "expected": 128 / 255, "actual": out[0][1][0]},
    {"check": "64 -> 64/255", "expected": 64 / 255, "actual": out[0][1][1]},
]
for r in rows:
    r["pass"] = r["expected"] == r["actual"]
for label, bad in (("negative pixel", [[[-1, 0]]]), ("pixel > 255", [[[0, 256]]])):
    try:
        ex.normalize_batch(bad)
        got = "accepted"
    except ValueError as exc:
        got = f"ValueError: {exc}"
    rows.append({"check": label, "input": bad, "expected": "ValueError",
                 "actual": got, "pass": got.startswith("ValueError")})
print(json.dumps({"input": batch, "output": out, "checks": rows}, indent=2))
PY

# 4. A deliberately wrong expectation must make the suite fail (non-zero exit).
#    Done on a temporary copy, so the real tests are never edited.
TMP=$(mktemp -d)
cp "$LAB"/example.py "$LAB"/test_example.py "$TMP"/
sed -i.bak 's/self.assertEqual(self.out\[0\]\[0\]\[1\], 1.0)/self.assertEqual(self.out[0][0][1], 0.5)/' "$TMP/test_example.py"
{
  echo "Mutation: expect pixel 255 to normalize to 0.5 (wrong; the right answer is 1.0)"
  grep -n "self.out\[0\]\[0\]\[1\], 0.5)" "$TMP/test_example.py"
  python3 -m unittest discover -s "$TMP" -p "test_*.py" 2>&1 | tail -12
  echo "exit_code: ${PIPESTATUS[0]}"
} > "$OUT/deliberate_failure.log"
rm -rf "$TMP"

echo "Evidence written to $OUT/"
