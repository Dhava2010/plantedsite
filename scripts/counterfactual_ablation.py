"""Counterfactual unit ablation with CIs — causal evidence for the site.

For each of N independent stream seeds: collect plant-layer activations,
fit the gate probe on CLEAN activations, then re-evaluate under:

  clean        — baseline (should be ~gate site acc)
  zero S_j     — mask the PLANTED units of feature j: readout must collapse
  scramble S_j — permute those units' values across positions (marginal
                 distribution preserved, position-code destroyed): kills the
                 "zeroing is OOD" objection
  zero random  — equal-sized non-oracle masks (5 draws): readout must survive

Prints mean [min, max] over seeds per condition/feature.

  /usr/bin/python3 scripts/counterfactual_ablation.py [tag] [layer] [n_seeds]
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np

from run_baselines import load
from src.eval.probes import ridge_fit


def bal_acc(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
    tnr = 1 - pred[y == 0].mean() if (y == 0).any() else 0.0
    return 0.5 * (tpr + tnr)


def collect_multi(cfg, taskM, device, model, transition, layer,
                  seed=31337, n_batches=8):
    """Layer activations + ALL feature z labels (K columns)."""
    import torch
    gen = taskM.make_stream(n_batches, cfg.batch, cfg.seq,
                            seed=cfg.seed + seed, trans2=transition)
    Xs, Ys = [], []
    for tokens_np, flags_np, z_np in gen:
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        h = model(tokens, flags, return_layers=True)[1][layer]
        Xs.append(h[:, 1:, :].reshape(-1, cfg.d_model).detach().cpu().numpy())
        z3 = z_np if z_np.ndim == 3 else z_np[..., None]
        Ys.append(z3[:, 1:, :].reshape(-1, z3.shape[-1]))
    return (np.concatenate(Xs).astype(np.float64),
            np.concatenate(Ys).astype(np.float64))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskA_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    d, k = cfg.d_model, cfg.n_units
    K = len(unit_sets)
    oracle_union = set().union(*[set(map(int, u)) for u in unit_sets])

    def decision(Xm, w):  # ridge predicts on the LABEL scale -> threshold 0.5
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    per_seed = []
    for si in range(n_seeds):
        X, Y = collect_multi(cfg, taskM, device, model, transition, layer,
                             seed=31337 + 1000 * si)
        n_feat = Y.shape[1]
        probes = [ridge_fit(X, Y[:, j])[0] for j in range(n_feat)]
        row = {"clean": [bal_acc(Y[:, j], decision(X, w) > 0.5)
                         for j, w in enumerate(probes)]}
        for j, units in enumerate(unit_sets):
            X2 = X.copy()
            X2[:, list(units)] = 0.0
            row[f"zero_S{j}"] = [bal_acc(Y[:, jj], decision(X2, w) > 0.5)
                                 for jj, w in enumerate(probes)]
            r = np.random.default_rng(si * 97 + j)
            Xs = X.copy()
            for u in units:  # value permutation, marginal preserved
                Xs[:, u] = Xs[r.permutation(len(Xs)), u]
            row[f"scramble_S{j}"] = [bal_acc(Y[:, jj], decision(Xs, w) > 0.5)
                                     for jj, w in enumerate(probes)]
        rng = np.random.default_rng(5000 + si)
        accs = []
        for _ in range(5):
            pick = rng.choice(d, size=k, replace=False)
            while any(p in oracle_union for p in pick):
                pick = rng.choice(d, size=k, replace=False)
            X2 = X.copy()
            X2[:, pick] = 0.0
            accs.append([bal_acc(Y[:, jj], decision(X2, w) > 0.5)
                         for jj, w in enumerate(probes)])
        row["zero_random"] = list(np.mean(accs, axis=0))
        per_seed.append(row)

    def summarize(key):
        vals = np.array([r[key] for r in per_seed])  # [n_seeds, K]
        return vals.mean(axis=0), vals.min(axis=0), vals.max(axis=0)

    print(f"{tag} L{layer}: {n_seeds} independent stream seeds, "
          f"features={K}, oracle={[list(map(int, u)) for u in unit_sets]}")
    results = {"n_seeds": n_seeds, "per_seed": per_seed}
    keys = ["clean", "zero_random"] + [
        f"{p}{j}" for j in range(K) for p in ("zero_S", "scramble_S")]
    for key in keys:
        mean, lo, hi = summarize(key)
        results[key] = {"mean": list(map(float, mean)),
                        "min": list(map(float, lo)), "max": list(map(float, hi))}
        print(f"  {key:14s} " + "  ".join(
            f"z{j}={m:.4f} [{l:.4f}, {h:.4f}]"
            for j, (m, l, h) in enumerate(zip(mean, lo, hi))))
    out = pathlib.Path(__file__).resolve().parents[1] / \
        f"results/counterfactual_{tag}_L{layer}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
