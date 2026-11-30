#!/usr/bin/env bash
# Regenerates the R38-T050 evidence in this folder. Run from the repo root:
#   bash work/R38-T050/run_checks.sh
# Coursework evidence only: leave work/ out of any upstream PR.
set -u
LAB=lessons/4-ComputerVision/11-ObjectDetection/applied-labs/r38-t050
OUT=work/R38-T050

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

rows = []
for label, a, b, want in ex.VALID_CASES:
    got = ex.iou(a, b)
    rows.append({"case": label, "a": a, "b": b, "expected": str(want),
                 "actual": str(got), "pass": got == want})
for label, box in ex.INVALID_CASES:
    try:
        ex.iou(box, [0, 0, 1, 1])
        got = "accepted"
    except ValueError as exc:
        got = f"ValueError: {exc}"
    rows.append({"case": label, "a": box, "b": [0, 0, 1, 1], "expected": "ValueError",
                 "actual": got, "pass": got.startswith("ValueError")})
print(json.dumps({"convention": "[x1, y1, x2, y2], area = (x2 - x1) * (y2 - y1)",
                  "cases": rows}, indent=2))
PY

# 4. A deliberately wrong expectation must make the suite fail (non-zero exit).
#    Done on a temporary copy, so the real tests are never edited.
TMP=$(mktemp -d)
cp "$LAB"/example.py "$LAB"/test_example.py "$TMP"/
sed -i.bak 's/self.assertEqual(iou(\[0, 0, 2, 2\], \[1, 1, 3, 3\]), Fraction(1, 7))/self.assertEqual(iou([0, 0, 2, 2], [1, 1, 3, 3]), Fraction(2, 7))/' "$TMP/test_example.py"
{
  echo "Mutation: expect IoU([0,0,2,2], [1,1,3,3]) == 2/7 (wrong; the right answer is 1/7)"
  grep -n "iou(\[0, 0, 2, 2\], \[1, 1, 3, 3\]), Fraction(2, 7))" "$TMP/test_example.py"
  python3 -m unittest discover -s "$TMP" -p "test_*.py" 2>&1 | tail -12
  echo "exit_code: ${PIPESTATUS[0]}"
} > "$OUT/deliberate_failure.log"
rm -rf "$TMP"

echo "Evidence written to $OUT/"
