"""Paper figures from results/ (no hand numbers).

  figures/methods_ladder.png  — site F1 per method, mean±range across all
                                cell-layer combos (chance line at 0.125)
  figures/attempts.png       — per-cell attempt ledger (gate outcome per run,
                                chronological)

  /usr/bin/python3 scripts/make_figures.py
"""
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

METHOD_ORDER = ["ridge_topk", "stability_ridge", "lasso_probe",
                "postselect_ridge", "attribution", "ablation_loo",
                "pca", "fastica", "sae"]


def ladder():
    per = {}
    for p in sorted((ROOT / "results/baselines").glob("*.json")):
        for row in json.loads(p.read_text()):
            m = row["method"].replace("(abstain)", "")
            if m in ("random(mean100)", "oracle(ceiling)"):
                continue
            per.setdefault(m, []).append(row["site_f1"])
    means = {m: statistics.mean(v) for m, v in per.items() if m in METHOD_ORDER}
    order = [m for m in METHOD_ORDER if m in means]
    vals = [means[m] for m in order]
    mins = [min(per[m]) for m in order]
    maxs = [max(per[m]) for m in order]
    err = [[means[m] - min(per[m]) for m in order],
           [max(per[m]) - means[m] for m in order]]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(order, vals, color="#4C72B0", zorder=3)
    ax.errorbar(order, vals, yerr=err, fmt="none", ecolor="black",
                capsize=4, zorder=4)
    ax.axhline(0.125, ls="--", c="gray", zorder=2, label="chance (0.125)")
    ax.axhline(1.0, ls=":", c="black", zorder=2, label="oracle ceiling")
    ax.set_ylabel("site F1 (vs planted oracle)")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Methods ladder across {sum(len(v) for v in per.values())//len(order)} "
                 "cell-layer combos (mean, min–max)")
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "methods_ladder.png", dpi=150)
    print(f"wrote figures/methods_ladder.png ({len(order)} methods)")


def attempts():
    log = ROOT / "results/matrix/attempts_log.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines() if x]
    # group per cell in chronological file order, index = run number
    cells = {}
    for r in rows:
        key = f"{r['task']}-s{r['seed']}"
        if r["task"] == "D":
            ov = r.get("overlap")
            key = (f"taskD_o{ov}-s{r['seed']}" if ov is not None
                   else "taskD-s0 (pre-ρ-field)")
        cells.setdefault(key, []).append(r)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ylabels = []
    for i, (cell, xs) in enumerate(sorted(cells.items())):
        for j, r in enumerate(xs):
            passed = r["gate"] == "PASS"
            ax.scatter(j, i, s=90, marker="s" if passed else "x",
                       c="#2CA02C" if passed else "#C44E52", zorder=3)
            ax.annotate(f"{r['site']:.2f}", (j, i), fontsize=6.5,
                        xytext=(0, 7), textcoords="offset points", ha="center")
        ylabels.append(f"{cell} ({sum(x['gate']=='PASS' for x in xs)}/{len(xs)})")
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_xlabel("attempt # (chronological training runs)")
    ax.set_title("Validation-retry ledger: green=gate PASS, red=FAIL "
                 "(label = site balanced-acc)")
    ax.grid(axis="x", ls=":", zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "attempts.png", dpi=150)
    print(f"wrote figures/attempts.png ({len(cells)} cells, {len(rows)} runs)")


if __name__ == "__main__":
    ladder()
    attempts()
