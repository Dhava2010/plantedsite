"""Counterfactual unit ablation — causal evidence for the planted site.

Fit the gate probe on CLEAN activations, then evaluate it on modified
activations where units were zeroed at the plant layer:

  1. clean           — baseline (should be ~gate site acc)
  2. zero S          — mask the PLANTED units: z readout must collapse
  3. zero random-k   — mask k random (non-oracle) units, 10 draws:
                       readout must survive (it's not "any k units")
  4. (D only) zero S0 / S1 — per-feature: the masked feature's readout
                       dies, the other feature's survives (selective)

  /usr/bin/python3 scripts/counterfactual_ablation.py [tag] [layer]
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np

from run_baselines import load, collect
from src.eval.probes import ridge_fit


def bal_acc(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
    tnr = 1 - pred[y == 0].mean() if (y == 0).any() else 0.0
    return 0.5 * (tpr + tnr)


def collect_multi(cfg, taskM, device, model, transition, layer, n_batches=8):
    """Layer activations + ALL feature z labels (K columns)."""
    import torch
    gen = taskM.make_stream(n_batches, cfg.batch, cfg.seq,
                            seed=cfg.seed + 31337, trans2=transition)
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
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    d, k = cfg.d_model, cfg.n_units
    X, Y = collect_multi(cfg, taskM, device, model, transition, layer)
    K = Y.shape[1]
    print(f"{tag} L{layer}: X={X.shape}, features={K}, "
          f"oracle={ [list(map(int, u)) for u in unit_sets] }")

    # probes fit on CLEAN activations (the gate's own readout); ridge_fit
    # returns (w_with_bias, Xb) — use the bias term like probe_metrics does
    probes = [ridge_fit(X, Y[:, j])[0] for j in range(K)]

    def decision(Xm, w):  # ridge predicts on the LABEL scale -> threshold 0.5
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    clean_acc = [bal_acc(Y[:, j], decision(X, w) > 0.5)
                 for j, w in enumerate(probes)]

    def eval_masked(mask_units, label):
        X2 = X.copy()
        if mask_units:
            X2[:, mask_units] = 0.0
        accs = [bal_acc(Y[:, j], decision(X2, w) > 0.5)
                for j, w in enumerate(probes)]
        print(f"  {label:38s} " + "  ".join(f"z{j}={a:.4f}"
                                             for j, a in enumerate(accs)))
        return accs

    print(f"  {'clean':38s} " + "  ".join(f"z{j}={a:.4f}"
                                           for j, a in enumerate(clean_acc)))
    results = {"clean": clean_acc}

    for j, units in enumerate(unit_sets):
        others = [o for i, u in enumerate(unit_sets)
                  for o in u if i != j]
        r = eval_masked(list(units), f"zero S{j} (planted, feature {j})")
        results[f"zero_S{j}"] = r

    rng = np.random.default_rng(0)
    rand_accs = []
    for t in range(10):
        pick = rng.choice(d, size=k, replace=False)
        while any(p in set().union(*[set(map(int, u)) for u in unit_sets])
                  for p in pick):  # control = non-oracle units only
            pick = rng.choice(d, size=k, replace=False)
        X2 = X.copy()
        x2m = X2
        x2m[:, pick] = 0.0
        rand_accs.append([bal_acc(Y[:, j], decision(x2m, w) > 0.5)
                          for j, w in enumerate(probes)])
    rand_mean = np.mean(rand_accs, axis=0)
    rand_lo = np.min(rand_accs, axis=0)
    print(f"  {'zero random-k non-oracle (10 draws, mean)':38s} " +
          "  ".join(f"z{j}={m:.4f} [min {lo:.4f}]"
                    for j, (m, lo) in enumerate(zip(rand_mean, rand_lo))))
    results["zero_random_mean"] = list(map(float, rand_mean))
    results["zero_random_min"] = list(map(float, rand_lo))

    # VALUE-SCRAMBLE control (rules out the zeroing-is-OOD objection):
    # permute each masked unit's values across positions — marginal
    # distribution preserved exactly, position-specific code destroyed
    def scramble(Xm, units, r):
        X2 = Xm.copy()
        for u in units:
            X2[:, u] = X2[r.permutation(len(X2)), u]
        return X2

    for j, units in enumerate(unit_sets):
        Xs = scramble(X, list(units), rng)
        accs = [bal_acc(Y[:, jj], decision(Xs, w) > 0.5)
                for jj, w in enumerate(probes)]
        print(f"  {f'scramble S{j} (values permuted)':38s} " +
              "  ".join(f"z{jj}={a:.4f}" for jj, a in enumerate(accs)))
        results[f"scramble_S{j}"] = accs
    oracle_union = set().union(*[set(map(int, u)) for u in unit_sets])
    pick = rng.choice(d, size=k, replace=False)
    while any(p in oracle_union for p in pick):
        pick = rng.choice(d, size=k, replace=False)
    Xr = scramble(X, list(pick), rng)
    accs = [bal_acc(Y[:, jj], decision(Xr, w) > 0.5)
            for jj, w in enumerate(probes)]
    print(f"  {'scramble random-k (single draw)':38s} " +
          "  ".join(f"z{jj}={a:.4f}" for jj, a in enumerate(accs)))
    results["scramble_random"] = accs

    # verdict: selective causal effect
    print("\nVERDICT:")
    for j in range(K):
        own = results[f"zero_S{j}"][j]
        other = [results[f"zero_S{i}"][j] for i in range(K) if i != j]
        print(f"  z{j}: clean {clean_acc[j]:.4f} -> zero-S{j} {own:.4f} "
              f"(destroyed: {own < clean_acc[j] - 0.3}), "
              f"other-feature masks leave it at "
              f"{(max(other) if other else float('nan')):.4f}, "
              f"random-k leaves {rand_mean[j]:.4f}")
    out = pathlib.Path(__file__).resolve().parents[1] / \
        f"results/counterfactual_{tag}_L{layer}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
