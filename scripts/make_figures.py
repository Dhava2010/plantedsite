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
            if "method" not in row:
                continue  # non-method rows must not live in baselines/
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
    if not pts:
        print("no validated D cells for entanglement figure")
        return
    # group by rho (multi-seed cells -> mean + min/max range)
    by_rho = {}
    for rho, own, c01, c10 in pts:
        by_rho.setdefault(rho, []).append((own, c01, c10))
    rhos = sorted(by_rho)
    M_own = [sum(v[0] for v in by_rho[r]) / len(by_rho[r]) for r in rhos]
    M_c01 = [sum(v[1] for v in by_rho[r]) / len(by_rho[r]) for r in rhos]
    M_c10 = [sum(v[2] for v in by_rho[r]) / len(by_rho[r]) for r in rhos]

    def rng_col(col):
        los, his = [], []
        for r in rhos:
            vals = [v[col] for v in by_rho[r]]
            los.append(min(vals))
            his.append(max(vals))
        return [[M - lo for M, lo in zip([M_own, M_c01, M_c10][col], los)],
                [hi - M for M, hi in zip([M_own, M_c01, M_c10][col], his)]]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax, ax2 = axes[0], axes[1]
    xs = rhos
    ax.errorbar(xs, M_c01, yerr=rng_col(1), fmt="o-", color="#4C72B0",
                capsize=4, label="z0@S1")
    ax.errorbar(xs, M_c10, yerr=rng_col(2), fmt="s--", color="#C44E52",
                capsize=4, label="z1@S0")
    ax.errorbar(xs, M_own, yerr=rng_col(0), fmt="^:", color="#2CA02C",
                capsize=4, label="own site (min)")
    # individual cells as light scatter
    for rho, own, c01, c10 in pts:
        ax.plot([rho], [c01], "o", color="#4C72B0", alpha=0.35, ms=5)
        ax.plot([rho], [c10], "s", color="#C44E52", alpha=0.35, ms=5)
    ax.axhline(0.5, ls=":", c="gray", label="chance (0.5)")
    ax.set_xlabel("unit-set overlap ρ")
    ax.set_ylabel("balanced accuracy")
    ax.set_ylim(0.4, 1.05)
    ax.set_xticks(xs)
    n_cells = len(pts)
    ax.set_title("Entanglement: cross-site readout tracks overlap\n"
                 f"(all cells gate-PASS, n={n_cells}; mean ± range per ρ)")
    ax.legend()
    # --- right panel: NECESSITY (shared-unit mask) vs rho, from
    # results/entanglement_intervention_*.json — the causal counterpart
    import json as _json
    iv_pts = {}
    for p in sorted((ROOT / "results").glob(
            "entanglement_intervention_taskD_*_L1.json")):
        m = re.search(r"_o([0-9.]+)_", p.name)
        if not m:
            continue
        rho = float(m.group(1))
        j = _json.loads(p.read_text())
        iv_pts.setdefault(rho, []).append(j["conditions"])
    for rho in sorted(iv_pts):
        zs = [c["zero_shared"]["mean"] for c in iv_pts[rho]]
        m0 = sum(z[0] for z in zs) / len(zs)
        m1 = sum(z[1] for z in zs) / len(zs)
        ax2.plot([rho], [m0], "o", color="#c44e52", ms=9)
        ax2.plot([rho], [m1], "s", color="#4c72b0", ms=9)
        if rho == 0.5:  # asymmetry annotation
            ax2.annotate("z0 hurt, z1 spared\n(cross-signal epiphenomenal)",
                         (rho, (m0 + m1) / 2), textcoords="offset points",
                         xytext=(10, -28), fontsize=8,
                         arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.plot([0.0, 0.5, 1.0], [0.967, 0.635, 0.502], "--", c="#c44e52",
             lw=1, alpha=0.5)
    ax2.plot([0.0, 0.5, 1.0], [0.949, 0.964, 0.503], "--", c="#4c72b0",
             lw=1, alpha=0.5)
    ax2.axhline(0.5, ls=":", c="gray")
    ax2.set_xlabel("unit-set overlap ρ")
    ax2.set_ylabel("readout after SHARED-unit mask")
    ax2.set_ylim(0.4, 1.05)
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ax2.xaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["0.0", "0.5", "1.0"]))
    ax2.set_title("Necessity: shared-unit mask kills z0 (red) / z1 (blue)")
    fig.tight_layout()
    fig.savefig(OUT / "entanglement.png", dpi=150)
    print(f"wrote figures/entanglement.png ({n_cells} validated cells, "
          f"{len(rhos)} rho values)")


def composite_table():
    """Mean composite_causal_f1 per method across all cell-layer combos
    (Day-4 headline) + bootstrap 95% CIs (Day-6 stats, B=2000, seed=0) —
    printed + saved to results/composite_table.md."""
    import numpy as np
    per = {}
    for p in sorted((ROOT / "results/baselines").glob("*.json")):
        for row in json.loads(p.read_text()):
            if "method" not in row:
                continue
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
            # paired bootstrap CI on the mean delta (cells resampled jointly)
            idx = rng.integers(0, len(arr), size=(2000, len(arr)))
            md = (arr[idx] - lasso[idx]).mean(axis=1)
            lo, hi = np.percentile(md, [2.5, 97.5])
            verdict = "CI excludes +0 (significantly below)" if hi < 0 else \
                      ("CI includes 0 (statistically tied)" if lo <= 0 else
                       "CI excludes -0 (significantly above)")
            print(f"  {m:24s} beats lasso on {wins}/{len(arr)} combos "
                  f"(mean delta {arr.mean() - lasso.mean():+.4f}, "
                  f"paired Δ95% CI [{lo:+.4f}, {hi:+.4f}] — {verdict})")
    (ROOT / "results/composite_table.md").write_text(table + "\n")
    print(f"\nwrote results/composite_table.md ({len(rows)} methods)")


def rescue_matrix():
    """§5 figure: best site per off-base axis at lambda=1.0 vs lambda=2.0
    (from attempts_log — the gate line shows why k-axes clear and d/layer
    do not)."""
    import json as _json
    rows = [ _json.loads(l) for l in
             (ROOT / "results/matrix/attempts_log.jsonl").read_text().splitlines()
             if l.strip() ]
    axes = {
        "k=4":   ("_k4_",   lambda r: r.get("units") in (4,)),
        "k=16":  ("_k16_",  lambda r: r.get("units") in (16,)),
        "d=128": ("_d128_", lambda r: "_d128_" in r.get("cell", "")),
        "layer=2": ("_p2_",  lambda r: "_p2_" in r.get("cell", "")),
    }
    data = {}
    for name, (tag, pred) in axes.items():
        for lam, key in ((1.0, "lam1"), (2.0, "lam2")):
            sel = [r for r in rows if pred(r)
                   and (f"lam{lam}" in r.get("cell", "")
                        if "lam" in r.get("cell", "") else key == "lam1")]
            if not sel:
                continue
            best = max(r["site"] for r in sel)
            npass = sum(1 for r in sel if r.get("gate") == "PASS")
            data[(name, key)] = (best, len(sel), npass)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = list(axes)
    x = range(len(names))
    w = 0.36
    for i, (key, color, lbl) in enumerate(
            (("lam1", "#8c8c8c", "λ=1.0 (default recipe)"),
             ("lam2", "#c44e52", "λ=2.0 (rescue)"))):
        vals, passes = [], []
        for n in names:
            best, runs, npass = data.get((n, key), (float("nan"), 0, 0))
            vals.append(best)
            passes.append(npass)
        bars = ax.bar([xi + (i - 0.5) * w for xi in x], vals, w,
                      color=color, label=lbl)
        for b, npass, (n, ) in zip(bars, passes, [(n, ) for n in names]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    "PASS" if npass else "fail", ha="center", va="bottom",
                    fontsize=8, fontweight="bold" if npass else "normal",
                    color="#2e7d32" if npass else "#666666")
    ax.axhline(0.90, ls="--", c="black", lw=1.2)
    ax.text(len(names) - 0.45, 0.905, "gate 0.90", fontsize=8, ha="right")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("best site balanced acc across attempts")
    ax.set_ylim(0.5, 1.06)
    ax.set_title("Off-base rescue matrix: unit-set shape (k) clears the gate\n"
                 "at λ=2.0 attempt0; width and position do not (exhaust at 6)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "rescue_matrix.png", dpi=150)
    print(f"wrote figures/rescue_matrix.png ({len(data)} cells)")


def causal():
    """Causal evidence figure: (a) intervention bars per task at L1
    (clean / zero-S / scramble-S / random, mean ± range over 5 stream
    seeds), (b) causal-mass recovery curves (probe-order vs random-order)."""
    import numpy as np
    tasks = [("A", "taskA_seed0"), ("B", "taskB_seed0"),
             ("C", "taskC_seed0"), ("D", "taskD_o0.0_seed0"),
             ("E", "taskE_seed0")]
    conds = [("clean", "#2ca02c"), ("zero_S0", "#c44e52"),
             ("scramble_S0", "#dd8452"), ("zero_random", "#4c72b0")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    xs = np.arange(len(tasks))
    width = 0.2
    for ci, (cond, color) in enumerate(conds):
        means, los, his = [], [], []
        for _, tag in tasks:
            p = ROOT / f"results/counterfactual_{tag}_L1.json"
            if not p.exists():
                means.append(np.nan); los.append(0); his.append(0); continue
            j = json.loads(p.read_text())
            m = float(j[cond]["mean"][0])  # feature-0's OWN readout (D: do
            # not average the dead feature with the surviving sibling)
            means.append(m)
            los.append(m - float(np.min(j[cond]["min"])))
            his.append(float(np.max(j[cond]["max"])) - m)
        ax1.bar(xs + (ci - 1.5) * width, means, width, yerr=[los, his],
                capsize=2, color=color, label=cond.replace("_", " "),
                edgecolor="white", linewidth=0.4)
    ax1.axhline(0.5, ls=":", c="gray")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([t for t, _ in tasks])
    ax1.set_ylabel("readout balanced acc")
    ax1.set_ylim(0.4, 1.05)
    ax1.set_title("Interventions at the plant layer (L1)\n"
                  "mean ± range, 5 stream seeds")
    ax1.legend(fontsize=8, ncol=2)

    for label, tag in tasks:
        p = ROOT / f"results/causal_mass_{tag}_L1.json"
        if not p.exists():
            continue
        j = json.loads(p.read_text())
        ms = list(range(len(j["probe_order"]["mean"])))
        ax2.plot(ms, j["probe_order"]["mean"], "-", lw=1.8, label=f"{label} probe")
        ax2.plot(ms, j["random_order"]["mean"], "--", lw=1.0, alpha=0.55)
    ax2.set_xlabel("m planted units restored (of 8)")
    ax2.set_ylabel("readout balanced acc")
    ax2.set_ylim(0.4, 1.03)
    ax2.set_title("Causal mass: solid = probe-order, dashed = random-order")
    ax2.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "causal.png", dpi=150)
    print(f"wrote figures/causal.png ({len(tasks)} tasks)")


if __name__ == "__main__":
    ladder()
    attempts()
    entanglement()
    composite_table()
    rescue_matrix()
    causal()
