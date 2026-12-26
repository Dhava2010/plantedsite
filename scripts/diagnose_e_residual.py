"""Diagnose Task E's residual-after-zeroing (documented open problem).

E's site accuracy after zeroing the oracle tag-units stays ~0.53-0.64
(balanced-accuracy chance = 0.5 for this counterfactual metric; the
0.125 figure quoted elsewhere is set-F1 chance, a different metric)
while other tasks fall to ~0.5 — "observed, not
diagnosed" (PAPER/CLOSING). Hypothesis: the gate probe's weight lives
partly on NON-oracle units that carry the same z signal through another
path (content/lag channels). Test, per stream seed:

  clean            baseline site acc
  zero_oracle      the known residual
  zero_content     top-|w| NON-oracle units, size-matched to the oracle
  zero_both        oracle + content units
  zero_random      size-matched random non-oracle masks (control, must survive)

If zero_both -> chance while zero_random survives and zero_content alone
already drops acc, the residual is carried by a distributed non-oracle
content channel — diagnosed, not mysterious.

Usage: /usr/bin/python3 scripts/diagnose_e_residual.py [tag] [layer]
"""
import sys
import numpy as np

from run_baselines import load
from counterfactual_ablation import collect_multi, bal_acc
from src.eval.probes import ridge_fit


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskE_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    n_seeds = 5
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    oracle_union = set().union(*[set(map(int, u)) for u in unit_sets])
    oracle_list = sorted(oracle_union)
    K = len(unit_sets)

    def decision(Xm, w):
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    def apply_zero(X, mask):
        Xc = X.copy()
        Xc[:, sorted(mask)] = 0.0
        return Xc

    rng = np.random.default_rng(0)
    conds = ("clean", "zero_oracle", "zero_content", "zero_both",
             "zero_random")
    per_seed = {c: [] for c in conds}
    for si in range(n_seeds):
        X, Y = collect_multi(cfg, taskM, device, model, transition, layer,
                             seed=31337 + 1000 * si)
        probes = [ridge_fit(X, Y[:, j])[0] for j in range(K)]
        # content units: top-|w| outside the oracle, size-matched per run
        for j, w in enumerate(probes):
            wu = np.asarray(w)[:X.shape[1]]  # drop the bias coordinate
            outside = np.array([u for u in np.argsort(-np.abs(wu))
                               if u not in oracle_union])
            content = set(map(int, outside[:len(oracle_list)]))
            rand_mask = set(map(int, rng.choice(outside,
                                                size=len(oracle_list),
                                                replace=False)))
            accs = {
                "clean": bal_acc(Y[:, j], decision(X, w) > 0.5),
                "zero_oracle": bal_acc(Y[:, j],
                                       decision(apply_zero(X, oracle_union), w) > 0.5),
                "zero_content": bal_acc(Y[:, j],
                                        decision(apply_zero(X, content), w) > 0.5),
                "zero_both": bal_acc(Y[:, j],
                                     decision(apply_zero(X, oracle_union | content), w) > 0.5),
                "zero_random": bal_acc(Y[:, j],
                                       decision(apply_zero(X, rand_mask), w) > 0.5),
            }
            for c in conds:
                per_seed[c].append(accs[c])
    print(f"{tag} L{layer}: oracle={oracle_list} "
          f"(|oracle|={len(oracle_list)}, content matched per unit-feature)")
    for c in conds:
        v = per_seed[c]
        print(f"  {c:14s} mean {np.mean(v):.4f}  "
              f"range [{min(v):.4f}, {max(v):.4f}]  n={len(v)}")


if __name__ == "__main__":
    main()


def dose_response():
    """oracle + top-N content units: does acc decay to chance as N grows?"""
    tag, layer = "taskE_seed0", 1
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    oracle_union = set().union(*[set(map(int, u)) for u in unit_sets])
    K = len(unit_sets)

    def decision(Xm, w):
        Xb = np.concatenate([Xm, np.ones((Xm.shape[0], 1))], axis=1)
        return Xb @ w

    Ns = [8, 16, 32, 64, 128]
    accs = {n: [] for n in Ns}
    for si in range(5):
        X, Y = collect_multi(cfg, taskM, device, model, transition, layer,
                             seed=31337 + 1000 * si)
        probes = [ridge_fit(X, Y[:, j])[0] for j in range(K)]
        for j, w in enumerate(probes):
            wu = np.asarray(w)[:X.shape[1]]
            outside = [int(u) for u in np.argsort(-np.abs(wu))
                       if u not in oracle_union]
            for n in Ns:
                mask = oracle_union | set(outside[:n])
                Xc = X.copy()
                Xc[:, sorted(mask)] = 0.0
                accs[n].append(bal_acc(Y[:, j], decision(Xc, w) > 0.5))
    print("\ndose-response (oracle + top-N non-oracle content units):")
    for n in Ns:
        v = accs[n]
        print(f"  top-{n:<4d} mean {np.mean(v):.4f}  range "
              f"[{min(v):.4f}, {max(v):.4f}]")


if __name__ == "__main__" and "--dose" in sys.argv:
    dose_response()
