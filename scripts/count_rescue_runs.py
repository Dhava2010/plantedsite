"""Count off-base-axis and lambda-rescue runs in the attempts ledger."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in
        (ROOT / "results/matrix/attempts_log.jsonl").read_text().splitlines()
        if l.strip()]

def is_offbase(r):
    cell = r.get("cell", "")
    return any(x in cell for x in ("_k4_", "_k16_", "_d128_", "_p2_")) \
        or r.get("units") in (4, 16)

def is_rescue(r):
    return is_offbase(r) and "lam" in r.get("cell", "")

off = [r for r in rows if is_offbase(r)]
res = [r for r in rows if is_rescue(r)]
print(f"total ledger rows:        {len(rows)}")
print(f"off-base axis runs:       {len(off)}")
print(f"lambda-rescue runs:       {len(res)}")
from collections import Counter
print("rescue breakdown:", dict(Counter(r['cell'] for r in res)))
