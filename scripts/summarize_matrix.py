"""Aggregate all matrix reports into the results table (markdown + JSON).

  /usr/bin/python3 scripts/summarize_matrix.py [--out results/matrix]

Prints one row per cell (task, seed, site, layer0, held-out CE, gate) plus
per-task pass rates; writes results/matrix_summary_table.md and .json.
"""
import sys
import json
import pathlib
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main():
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/matrix")
    rows = []
    import re
    for p in sorted(out_dir.glob("task*_seed*_report.json")):
        if p.name.startswith("legacy_"):
            continue
        r = json.loads(p.read_text())
        m = re.match(r"(task[A-Z]+?)(?:_o([0-9.]+))?_seed(\d+)_report",
                     p.stem)
        if not m:
            continue
        task = m.group(1).replace("task", "")
        rho = float(m.group(2)) if m.group(2) else None
        seed = int(m.group(3))
        rows.append({
            "task": task, "seed": seed, "gate": r["gate"],
            "site": r["site_probe"]["balanced_acc"],
            "layer0": r["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
            "heldout_lm_ce": r.get("heldout_lm_ce"),
            "z_loss": r.get("z_loss_last20"),
            "n_features": r.get("n_features", 1),
            "overlap": r.get("overlap", 0.0),
            "seconds": r.get("train_seconds"),
            "cross": r.get("cross_site_probes") or {},
        })
    if not rows:
        print("no reports found")
        return

    lines = ["| task | seed | ρ | gate | site | layer0 | held-out CE | z loss | s |",
             "|---|---|---|---|---|---|---|---|---|"]
    by_task = defaultdict(list)
    for r in sorted(rows, key=lambda x: (x["task"], x["overlap"], x["seed"])):
        by_task[r["task"]].append(r)
        lines.append(
            f"| {r['task']} | {r['seed']} | {r['overlap']} | {r['gate']} | "
            f"{r['site']:.4f} | {r['layer0']:.4f} | {r['heldout_lm_ce']} | "
            f"{r['z_loss']} | {r['seconds']:.0f} |")
    lines.append("")
    lines.append("| task | pass rate | site min/mean/max |")
    lines.append("|---|---|---|")
    for task, rs in sorted(by_task.items()):
        n_pass = sum(x["gate"] == "PASS" for x in rs)
        sites = [x["site"] for x in rs]
        lines.append(f"| {task} | {n_pass}/{len(rs)} | "
                     f"{min(sites):.3f}/{sum(sites)/len(sites):.3f}/{max(sites):.3f} |")

    table = "\n".join(lines)
    print(table)
    root = out_dir.parent

    # attempts-to-pass table (validation-retry statistic)
    alog = out_dir / "attempts_log.jsonl"
    if alog.exists():
        attempts = [json.loads(x) for x in alog.read_text().splitlines() if x]
        by_cell = {}
        for a in attempts:
            by_cell.setdefault((a["task"], a["seed"]), []).append(a)
        alines = ["", "| cell | attempts | pass-attempt | attempts_log |",
                  "|---|---|---|---|"]
        for (task, seed), xs in sorted(by_cell.items()):
            pas = [x["attempt"] for x in xs if x["gate"] == "PASS"]
            pa = str(pas[0]) if pas else "NEVER (exhausted)"
            alines.append(f"| {task}-s{seed} | {len(xs)} | {pa} | "
                          + ", ".join(f"{x['attempt']}:{x['gate'][0]}"
                                     f"@{x['site']:.3f}" for x in xs) + " |")
        atable = "\n".join(alines)
        print(atable)
        n_pass_cells = sum(1 for xs in by_cell.values()
                           if any(x["gate"] == "PASS" for x in xs))
        print(f"\nattempts: {len(attempts)} runs -> {n_pass_cells}/"
              f"{len(by_cell)} cells validated "
              f"(pass rate per run {sum(x['gate']=='PASS' for x in attempts)}"
              f"/{len(attempts)})")
        table += "\n" + atable + "\n"
    (root / "matrix_summary_table.md").write_text(table + "\n")
    (root / "matrix_summary_table.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {root}/matrix_summary_table.md and .json ({len(rows)} cells)")


if __name__ == "__main__":
    main()
