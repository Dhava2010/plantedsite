"""Print the last N attempts-log rows (cell, gate, site)."""
import json
import pathlib

log = pathlib.Path("results/matrix/attempts_log.jsonl")
rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
print(f"total rows: {len(rows)}")
for r in rows[-5:]:
    print(r.get("cell"), "|", r.get("gate"), "| site=", r.get("site"))
