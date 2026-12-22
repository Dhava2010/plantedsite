"""Causal mass curve: zero ALL planted units, then restore m of them
(in probe-|w| order within S, and in random order as a control) and
measure readout recovery. Answers: is the causal effect concentrated in a
few units or spread across all k?

  /usr/bin/python3 scripts/causal_mass_curve.py [tag] [layer] [n_seeds]
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np

from counterfactual_ablation import bal_acc, collect_multi
from run_baselines import load
from src.eval.probes import ridge_fit


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskA_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    d, k = cfg.d_model, cfg.n_units

    def decision(Xm, w):
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    curves_probe, curves_random, clean_acc = [], [], []
    for si in range(n_seeds):
        X, Y = collect_multi(cfg, taskM, device, model, transition, layer,
                             seed=31337 + 1000 * si)
        w = ridge_fit(X, Y[:, 0])[0]
        clean_acc.append(bal_acc(Y[:, 0], decision(X, w) > 0.5))
        units = list(map(int, unit_sets[0]))
        # probe-|w| order within S (most important first)
        order_probe = sorted(units, key=lambda u: -abs(w[u]))
        r = np.random.default_rng(si + 41)
        order_rand = list(r.permutation(units))
        base = X.copy()
        base[:, units] = 0.0
        row_p = [bal_acc(Y[:, 0], decision(base, w) > 0.5)]
        row_r = [bal_acc(Y[:, 0], decision(base, w) > 0.5)]
        for m in range(1, k + 1):
            Xp = base.copy()
            Xp[:, order_probe[:m]] = X[:, order_probe[:m]]
            row_p.append(bal_acc(Y[:, 0], decision(Xp, w) > 0.5))
            Xr = base.copy()
            Xr[:, order_rand[:m]] = X[:, order_rand[:m]]
            row_r.append(bal_acc(Y[:, 0], decision(Xr, w) > 0.5))
        curves_probe.append(row_p)
        curves_random.append(row_r)

    P = np.array(curves_probe)  # [n_seeds, k+1]
    R = np.array(curves_random)
    print(f"{tag} L{layer}: causal mass curve over {n_seeds} stream seeds "
          f"(clean={np.mean(clean_acc):.4f})")
    print(f"{'m restored':>10s} {'probe-order mean':>18s} {'random-order mean':>19s}")
    for m in range(k + 1):
        print(f"{m:>10d} {P[:, m].mean():>18.4f} {R[:, m].mean():>19.4f}")
    out = pathlib.Path(__file__).resolve().parents[1] / \
        f"results/causal_mass_{tag}_L{layer}.json"
    out.write_text(json.dumps({
        "clean_mean": float(np.mean(clean_acc)),
        "probe_order": {"mean": list(map(float, P.mean(axis=0))),
                        "min": list(map(float, P.min(axis=0))),
                        "max": list(map(float, P.max(axis=0)))},
        "random_order": {"mean": list(map(float, R.mean(axis=0))),
                         "min": list(map(float, R.min(axis=0))),
                         "max": list(map(float, R.max(axis=0)))},
        "units": [list(map(int, u)) for u in unit_sets]}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
