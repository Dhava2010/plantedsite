"""Verify PAPER §4.2's attempt-ledger table against attempts_log.jsonl.

For each A/B ledger row (cell = task+seed), the set of (attempt, gate, site)
triples printed in the PAPER must match the log's runs for that cell.
λ-variant runs (taskA_lam*/taskB_lam* cells) predate the log's `cell`
field and are excluded by their known site values (recorded in PAPER §4.6);
k-variant rows carry a `units` field and are excluded structurally.

Exit 0 if every row matches; exit 1 with a diff report otherwise.

  /usr/bin/python3 scripts/check_ledger.py
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
paper = (ROOT / "docs/PAPER.md").read_text()

# --- PAPER ledger rows: | A-s1 | 2 | 1 | 0:F@0.712, 1:P@0.950 |
row_re = re.compile(r"^\| ([AB])-s(\d) \| \d+ \| \d+ \| (.+?) \|$", re.M)
paper_rows = {}
for m in row_re.finditer(paper):
    task, seed, seq = m.group(1), int(m.group(2)), m.group(3)
    entries = set()
    for e in re.finditer(r"(\d+):([FP])@([0-9.]+)", seq):
        entries.add((int(e.group(1)), e.group(2), round(float(e.group(3)), 3)))
    paper_rows[(task, seed)] = entries

# λ-variant runs predate the `cell` field — identified by their known sites
# (PAPER §4.6 dose-response + B transfer: exact values logged there)
LAMBDA_VARIANT_SITES = {
    ("A", 0): {0.564, 0.506, 0.663, 0.613, 0.997},   # λ=0.0 ×2, λ=0.5 ×2, λ=2.0
    ("B", 0): {0.617, 0.735, 0.999},                  # B λ=2.0 ×3
}

log_rows = {}
for line in (ROOT / "results/matrix/attempts_log.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["task"] not in ("A", "B"):
        continue
    if r.get("units") is not None:      # k-variant
        continue
    if "cell" in r:                     # new rows: trust the tag
        if not re.fullmatch(rf"task{r['task']}_seed\d+", r["cell"]):
            continue                    # lam/k/d/p/snap variant cell
    else:                               # legacy rows: known-variant sites
        if round(r["site"], 3) in LAMBDA_VARIANT_SITES.get((r["task"], r["seed"]), set()):
            continue
    log_rows.setdefault((r["task"], r["seed"]), set()).add(
        (r["attempt"], r["gate"][0], round(r["site"], 3)))

ok = True
print(f"{'cell':8s} {'paper':>6s} {'log':>5s}  verdict")
for key in sorted(set(paper_rows) | set(log_rows)):
    p = paper_rows.get(key, set())
    l = log_rows.get(key, set())
    match = p == l
    ok &= match
    print(f"{key[0]}-s{key[1]:<4d} {len(p):>6d} {len(l):>5d}  "
          f"{'MATCH' if match else 'DIFF'}")
    if not match:
        print(f"   only in PAPER: {sorted(p - l)}")
        print(f"   only in log:   {sorted(l - p)}")
print("LEDGER CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
