"""Verify PAPER §4.4's entanglement table against
results/entanglement_table.md (the script-produced source).

Checks:
  1. ρ=0 row: mean/range of own-site, z0@S1, z1@S0 over the PASS cells
     match the PAPER's quoted values (within 0.0005).
  2. ρ=0.5 and ρ=1.0 rows: single-cell values match exactly.

Exit 0 if all match; exit 1 with a diff report otherwise.

  /usr/bin/python3 scripts/check_entanglement.py
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
paper = (ROOT / "docs/PAPER.md").read_text()
src = (ROOT / "results/entanglement_table.md").read_text()

# --- parse the script-produced source: | taskD_o0.0_seed0 | 0.0 | 0.9145 | 0.4924 | 0.5280 | PASS | 1.4826 |
rows = []
for m in re.finditer(
        r"\| (taskD_o([0-9.]+)_seed(\d+)) \| ([0-9.]+) \| ([0-9.]+) \| "
        r"([0-9.]+) \| ([0-9.]+) \| (PASS|FAIL) \|", src):
    rows.append(dict(tag=m.group(1), rho=float(m.group(4)),
                     seed=int(m.group(3)), own=float(m.group(5)),
                     c01=float(m.group(6)), c10=float(m.group(7)),
                     gate=m.group(8)))
if not rows:
    print("FAIL: no D rows parsed from results/entanglement_table.md")
    sys.exit(1)

# --- compute per-rho stats over PASS cells
from collections import defaultdict
by = defaultdict(list)
for r in rows:
    if r["gate"] == "PASS":
        by[r["rho"]].append(r)

def stats(cells, key):
    v = [c[key] for c in cells]
    return sum(v) / len(v), min(v), max(v)

ok = True
print("source (PASS cells only):")
for rho in sorted(by):
    cells = by[rho]
    o = stats(cells, "own")
    a = stats(cells, "c01")
    b = stats(cells, "c10")
    print(f"  rho={rho}: n={len(cells)} own={o[0]:.4f} [{o[1]:.4f},{o[2]:.4f}] "
          f"z0@S1={a[0]:.4f} [{a[1]:.4f},{a[2]:.4f}] "
          f"z1@S0={b[0]:.4f} [{b[1]:.4f},{b[2]:.4f}]")

# --- PAPER's quoted ρ=0 values (the replication claim)
claims = {
    "own mean": (0.9334, stats(by[0.0], "own")[0]),
    "own lo": (0.9145, stats(by[0.0], "own")[1]),
    "own hi": (0.9568, stats(by[0.0], "own")[2]),
    "z0@S1 mean": (0.5011, stats(by[0.0], "c01")[0]),
    "z0@S1 lo": (0.4924, stats(by[0.0], "c01")[1]),
    "z0@S1 hi": (0.5098, stats(by[0.0], "c01")[2]),
    "z1@S0 mean": (0.5177, stats(by[0.0], "c10")[0]),
    "z1@S0 lo": (0.5014, stats(by[0.0], "c10")[1]),
    "z1@S0 hi": (0.5280, stats(by[0.0], "c10")[2]),
}
print("\nPAPER rho=0 claims vs source:")
for name, (claimed, actual) in claims.items():
    match = abs(claimed - actual) < 0.0005
    ok &= match
    print(f"  {name:14s} paper={claimed:.4f} source={actual:.4f} "
          f"{'MATCH' if match else 'DIFF'}")

# --- single-cell rows
for rho, own, c01, c10 in ((0.5, 0.9148, 0.8378, 0.9088),
                           (1.0, 0.9169, 0.9169, 0.9878)):
    cells = by.get(rho, [])
    if not cells:
        print(f"rho={rho}: no PASS cells in source (PAPER quotes values!)")
        ok = False
        continue
    s = stats(cells, "own"), stats(cells, "c01"), stats(cells, "c10")
    match = (abs(s[0][0] - own) < 0.0005 and abs(s[1][0] - c01) < 0.0005
             and abs(s[2][0] - c10) < 0.0005 and len(cells) == 1)
    ok &= match
    print(f"rho={rho} single-cell: paper=({own},{c01},{c10}) "
          f"source=({s[0][0]:.4f},{s[1][0]:.4f},{s[2][0]:.4f}) n={len(cells)} "
          f"{'MATCH' if match else 'DIFF'}")

print("ENTANGLEMENT CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
