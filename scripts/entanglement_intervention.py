"""Entanglement intervention: at overlap rho>0, split the masks into SHARED
units (S0 ∩ S1) and PRIVATE units (S0 \ S1, S1 \ S0) and measure each
feature's readout. Prediction: shared-unit masks damage BOTH features
(causal crosstalk), private masks are selective — the causal version of
the cross-site readout in results/entanglement_table.md.

  /usr/bin/python3 scripts/entanglement_intervention.py [tag] [layer] [n_seeds]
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
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskD_o0.5_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    S0, S1 = set(map(int, unit_sets[0])), set(map(int, unit_sets[1]))
    shared, priv0, priv1 = S0 & S1, S0 - S1, S1 - S0
    print(f"{tag} L{layer}: |S0|={len(S0)} |S1|={len(S1)} "
          f"shared={sorted(shared)} priv0={sorted(priv0)} "
          f"priv1={sorted(priv1)}")

    def decision(Xm, w):
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    conds = {"clean": None, "zero_shared": shared,
             "zero_priv0": priv0, "zero_priv1": priv1,
             "zero_S0": S0, "zero_S1": S1}
    per_seed = []
    for si in range(n_seeds):
        X, Y = collect_multi(cfg, taskM, device, model, transition, layer,
                             seed=31337 + 1000 * si)
        probes = [ridge_fit(X, Y[:, j])[0] for j in range(Y.shape[1])]
        row = {}
        for name, units in conds.items():
            X2 = X.copy()
            if units:
                X2[:, list(units)] = 0.0
            row[name] = [bal_acc(Y[:, j], decision(X2, w) > 0.5)
                         for j, w in enumerate(probes)]
        per_seed.append(row)

    print(f"{'condition':14s} " + "  ".join(
        f"z{j} mean [min,max]" for j in range(2)))
    out_rows = {}
    for name in conds:
        vals = np.array([r[name] for r in per_seed])  # [n_seeds, 2]
        out_rows[name] = {
            "mean": list(map(float, vals.mean(axis=0))),
            "min": list(map(float, vals.min(axis=0))),
            "max": list(map(float, vals.max(axis=0)))}
        print(f"{name:14s} " + "  ".join(
            f"z{j}={vals[:, j].mean():.4f} "
            f"[{vals[:, j].min():.4f},{vals[:, j].max():.4f}]"
            for j in range(2)))

    out = pathlib.Path(__file__).resolve().parents[1] / \
        f"results/entanglement_intervention_{tag}_L{layer}.json"
    out.write_text(json.dumps({"n_seeds": n_seeds,
                               "shared": sorted(shared),
                               "priv0": sorted(priv0),
                               "priv1": sorted(priv1),
                               "conditions": out_rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
