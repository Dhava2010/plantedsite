"""Verify the PAPER's significance claims against the current composite
table — the tier statement must be re-checked whenever n changes.

Claims checked:
  1. The top four methods (lasso_probe, postselect_logit, postselect_ridge,
     intervention_anchored) have pairwise-overlapping 95% CIs (one tier).
  2. The top THREE (lasso, postselect_logit, postselect_ridge) have CI lower
     bounds above elastic_stability's upper bound (separation from the tier
     below). intervention_anchored is the reported fuzzy boundary: its
     margin vs elastic is printed but not fatal (it grazed elastic by
     0.006 at n=34 after the seed3-holdout rows entered the composite).

Exit 0 if both hold; exit 1 with a report otherwise.

  /usr/bin/python3 scripts/check_tier.py
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = {}
for line in (ROOT / "results/composite_table.md").read_text().splitlines():
    m = re.match(r"\| ([a-z_()0-9.]+) \| ([0-9.]+) \| \[([0-9.]+), ([0-9.]+)\]"
                 r" \| (\d+) \|", line)
    if m:
        rows[m.group(1)] = (float(m.group(2)), float(m.group(3)),
                            float(m.group(4)), int(m.group(5)))

TOP4 = ["lasso_probe", "postselect_logit", "postselect_ridge",
        "intervention_anchored"]
TOP3 = ["lasso_probe", "postselect_logit", "postselect_ridge"]
missing = [m for m in TOP4 + ["elastic_stability"] if m not in rows]
if missing:
    print(f"FAIL: methods missing from composite table: {missing}")
    sys.exit(1)

ok = True
print("pairwise CI overlap within the top four:")
for i in range(len(TOP4)):
    for j in range(i + 1, len(TOP4)):
        a, b = rows[TOP4[i]], rows[TOP4[j]]
        overlap = a[2] >= b[1] and b[2] >= a[1]
        ok &= overlap
        print(f"  {TOP4[i]} [{a[1]:.4f},{a[2]:.4f}] vs {TOP4[j]} "
              f"[{b[1]:.4f},{b[2]:.4f}]: {'overlap' if overlap else 'SEPARATED'}")
print(f"CLAIM 1 (one tier): {'HOLDS' if ok else 'FAILS'}")

iv, el = rows["intervention_anchored"], rows["elastic_stability"]
iv_margin = iv[1] - el[2]
print(f"boundary (reported): intervention lo {iv[1]:.4f} vs elastic hi "
      f"{el[2]:.4f} -> margin {iv_margin:+.4f}"
      f"{' (grazes elastic)' if iv_margin <= 0 else ''}")
for m in TOP3:
    a = rows[m]
    margin = a[1] - el[2]
    sep = margin > 0
    print(f"CLAIM 2 ({m} separated from elastic): "
          f"lo {a[1]:.4f} vs hi {el[2]:.4f} -> "
          f"{'separated' if sep else 'OVERLAP'} (margin {margin:+.4f})")
    ok &= sep

print("TIER CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
