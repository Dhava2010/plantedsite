"""Unit-geometry study: does the PLANTED UNIT SET's geometry predict
construction difficulty? Across every validated/attempted cell, compute
geometry metrics of the oracle units (spread, clustering, consecutive runs)
and correlate with attempts-to-pass / best site achieved. Turns the
seed2-clustered observation into a measured table.

  /usr/bin/python3 scripts/unit_geometry.py
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def geometry(units, d):
    u = sorted(int(x) for x in units)
    gaps = np.diff(u)
    runs = 1 + int(np.sum(gaps == 1)) if len(gaps) else 1
    return {
        "k": len(u),
        "spread": (max(u) - min(u)) / max(d - 1, 1),
        "mean_gap": float(np.mean(gaps)) if len(gaps) else 0.0,
        "min_gap": int(gaps.min()) if len(gaps) else 0,
        "consecutive_pairs": int(np.sum(gaps == 1)),
        "std": float(np.std(u)),
        "longest_run": runs,
    }


def main():
    # attempt stats per cell from the ledger (normalize 0.0/None overlap)
    att = {}
    for line in open(ROOT / "results/matrix/attempts_log.jsonl"):
        r = json.loads(line)
        key = (r["task"], r.get("overlap") or None, r["seed"])
        a = att.setdefault(key, {"runs": 0, "best": 0.0, "pass": False})
        a["runs"] += 1
        s = r.get("site") or 0.0
        a["best"] = max(a["best"], s)
        a["pass"] = a["pass"] or r.get("gate") == "PASS"

    rows = []
    for p in sorted((ROOT / "results/matrix").glob("task*_report.json")):
        if p.name.startswith("legacy_"):
            continue
        rep = json.loads(p.read_text())
        m = re.match(r"(task[A-Z]+?)(?:_o([0-9.]+))?_seed(\d+)_report", p.stem)
        if not m:
            continue
        task, rho, seed = m.group(1), m.group(2), int(m.group(3))
        units = None
        mp = ROOT / f"results/matrix/models/{task}_seed{seed}.pt"
        # tag for D includes overlap
        if rho:
            mp = ROOT / f"results/matrix/models/taskD_o{rho}_seed{seed}.pt"
        if mp.exists():
            import torch
            ck = torch.load(mp, map_location="cpu", weights_only=False)
            units = ck.get("unit_sets") or [ck.get("units")]
        if not units:
            continue
        g = geometry(units[0], 64)
        key = (task.replace("task", ""),
               (float(rho) or None) if rho else None, seed)
        a = att.get(key, {"runs": 0, "best": 0.0,
                          "pass": rep.get("gate") == "PASS"})
        # best site: reports are authoritative (ledger predates some cells)
        rep_site = (rep.get("site_probe") or {}).get("balanced_acc") or 0.0
        rows.append(dict(cell=p.stem.replace("_report", ""), **g,
                         runs=a["runs"],
                         best_site=max(a["best"], rep_site),
                         passed=a["pass"] or rep.get("gate") == "PASS"))

    print(f"{'cell':28s} {'k':>2s} {'spread':>6s} {'minGap':>6s} "
          f"{'consec':>6s} {'std':>6s} {'runs':>4s} {'best':>6s} pass")
    for r in rows:
        print(f"{r['cell']:28s} {r['k']:2d} {r['spread']:6.2f} "
              f"{r['min_gap']:6d} {r['consecutive_pairs']:6d} "
              f"{r['std']:6.1f} {r['runs']:4d} {r['best_site']:6.3f} "
              f"{'Y' if r['passed'] else 'n'}")

    # rank correlation over cells with COMPLETE ledgers only (runs>0; some
    # cells' early attempts predate attempts_log)
    complete = [r for r in rows if r["runs"] > 0]
    if len(complete) >= 6:
        def rank(v):
            order = np.argsort(np.argsort(v))
            return order.astype(float)
        consec = rank([r["consecutive_pairs"] for r in complete])
        runs = rank([r["runs"] for r in complete])
        best = rank([r["best_site"] for r in complete])
        rho_runs = float(np.corrcoef(consec, runs)[0, 1])
        rho_best = float(np.corrcoef(consec, best)[0, 1])
        print(f"\nSpearman(consecutive_pairs, runs-to-pass): {rho_runs:+.3f}")
        print(f"Spearman(consecutive_pairs, best-site):     {rho_best:+.3f}")
        print(f"(n={len(complete)} complete-ledger cells; + = clustering harder)")
        # the actual predictor: shared-unit cells (rho>0) vs private (rho=0)
        d_rows = [r for r in rows if r["cell"].startswith("taskD")]
        for grp, name in (([r for r in d_rows if "_o0.0_" in r["cell"]], "rho=0"),
                          ([r for r in d_rows if "_o0.5_" in r["cell"] or
                            "_o1.0_" in r["cell"]], "rho>0")):
            if grp:
                mr = np.mean([r["runs"] for r in grp if r["runs"] > 0]) \
                    if any(r["runs"] > 0 for r in grp) else float("nan")
                print(f"  D {name}: {len(grp)} cells, "
                      f"validated {sum(r['passed'] for r in grp)}/{len(grp)}, "
                      f"mean runs {mr:.1f} (complete ledgers only)")
        (ROOT / "results/unit_geometry.json").write_text(
            json.dumps(rows, indent=2))
        print("wrote results/unit_geometry.json")


if __name__ == "__main__":
    main()
