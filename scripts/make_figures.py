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


def entanglement():
    """Cross-site readout vs overlap rho (PAPER 4.4): 3 validated cells."""
    import re
    out_dir = ROOT / "results/matrix"
    pts = []
    for p in sorted(out_dir.glob("taskD_*_seed*_report.json")):
        if p.name.startswith("legacy_"):
            continue
        r = json.loads(p.read_text())
        if r.get("gate") != "PASS":
            continue
        m = re.search(r"_o([0-9.]+)_", p.name)
        rho = float(m.group(1)) if m else None
        if rho is None:
            continue
        cross = r.get("cross_site_probes") or {}
        c01 = cross.get("z0@S1", cross.get("z0_at_S1"))
        c10 = cross.get("z1@S0", cross.get("z1_at_SS0",
                                            cross.get("z1_at_S0")))
        pts.append((rho, r["site_probe"]["balanced_acc"], c01, c10))
    pts.sort()
    if not pts:
        print("no validated D cells for entanglement figure")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = [p[0] for p in pts]
    ax.plot(xs, [p[2] for p in pts], "o-", c="#4C72B0", label="z0@S1")
    ax.plot(xs, [p[3] for p in pts], "s--", c="#C44E52", label="z1@S0")
    ax.plot(xs, [p[1] for p in pts], "^:", c="#2CA02C", label="own site (min)")
    ax.axhline(0.5, ls=":", c="gray", label="chance (0.5)")
    ax.set_xlabel("unit-set overlap ρ")
    ax.set_ylabel("balanced accuracy")
    ax.set_ylim(0.4, 1.05)
    ax.set_xticks(xs)
    ax.set_title("Entanglement: cross-site readout tracks overlap\n"
                 "(all cells gate-PASS)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "entanglement.png", dpi=150)
    print(f"wrote figures/entanglement.png ({len(pts)} validated cells)")


def composite_table():
    """Mean composite_causal_f1 per method across all cell-layer combos
    (Day-4 headline) + bootstrap 95% CIs (Day-6 stats, B=2000, seed=0) —
    printed + saved to results/composite_table.md."""
    import numpy as np
    per = {}
    for p in sorted((ROOT / "results/baselines").glob("*.json")):
        for row in json.loads(p.read_text()):
            m = row["method"].replace("(abstain)", "")
            if "composite_causal_f1" not in row:
                continue
            if m in ("random(mean100)", "oracle(ceiling)"):
                per.setdefault(m, []).append(
                    row.get("site_f1", 0) * max(0.0, row.get("direction_cosine", 0))
                    if m == "random(mean100)" else 1.0)
                continue
            per.setdefault(m, []).append(row["composite_causal_f1"])
    rng = np.random.default_rng(0)
    lines = ["| method | composite mean | 95% bootstrap CI (B=2000) | n |",
             "|---|---|---|---|"]
    rows = []
    for m, v in sorted(per.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        arr = np.asarray(v, dtype=float)
        means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True)))
                 for _ in range(2000)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        rows.append((m, float(arr.mean()), lo, hi, len(arr)))
        lines.append(f"| {m} | {arr.mean():.4f} | [{lo:.4f}, {hi:.4f}] "
                     f"| {len(arr)} |")
    table = "\n".join(lines)
    print(table)
    # pairwise: is anyone statistically above lasso?
    if "lasso_probe" in per:
        lasso = np.asarray(per["lasso_probe"], dtype=float)
        print("\npaired-vs-lasso (combos where method > lasso, sign test-ish):")
        for m, v in sorted(per.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
            if m in ("lasso_probe", "oracle(ceiling)") or len(v) != len(lasso):
                continue
            arr = np.asarray(v, dtype=float)
            wins = int(np.sum(arr > lasso + 1e-9))
            print(f"  {m:24s} beats lasso on {wins}/{len(arr)} combos "
                  f"(mean delta {arr.mean() - lasso.mean():+.4f})")
    (ROOT / "results/composite_table.md").write_text(table + "\n")
    print(f"\nwrote results/composite_table.md ({len(rows)} methods)")


if __name__ == "__main__":
    ladder()
    attempts()
    entanglement()
    composite_table()
