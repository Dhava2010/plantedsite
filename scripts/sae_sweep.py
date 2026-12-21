"""SAE robustness sweep (PAPER: the SAE row is a real finding, not a
single-config artifact): train the latent-selection SAE across a grid of
(width, L1) configs on one cell's activations and report the best site F1 /
direction each achieves. If EVERY config abstains or lands near chance, the
line "SAE latents do not beat neurons" is config-robust.

  /usr/bin/python3 scripts/sae_sweep.py [taskC_seed0] [layer]
"""
import sys
import json
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from run_baselines import load, collect  # reuse harness loaders
from src.eval.baselines import SAEBaseline
from src.eval.methods import score_claim
from src.eval.probes import ridge_fit


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskC_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    d, k = cfg.d_model, cfg.n_units
    oracle_units = unit_sets[0]
    ckpt = torch_load(ROOT := pathlib.Path(__file__).resolve().parents[1], tag)
    pd = ckpt["pd"]
    X, y = collect(cfg, taskM, device, model, transition, layer)

    grid = [(32, 0.005), (64, 0.01), (128, 0.01), (128, 0.03), (256, 0.02)]
    rows = []
    for nl, l1 in grid:
        m = SAEBaseline(d, k, n_latents=nl, l1=l1, steps=600, seed=0)
        claim = m.propose(X, y)
        if claim.get("abstained"):
            rows.append({"n_latents": nl, "l1": l1, "abstained": True})
            print(f"  n={nl:3d} l1={l1:<5} -> ABSTAIN")
            continue
        s = score_claim(claim, oracle_units, pd)
        rows.append({"n_latents": nl, "l1": l1, "abstained": False, **s})
        print(f"  n={nl:3d} l1={l1:<5} -> site F1 {s['site_f1']:.4f}, "
              f"dir {s['direction_cosine']:.4f}, "
              f"composite {s['composite_causal_f1']:.4f}")

    best = [r for r in rows if not r.get("abstained")]
    verdict = (max(r["composite_causal_f1"] for r in best) if best else 0.0)
    print(f"\nSAE SWEEP ({tag} L{layer}): {len(rows)} configs, "
          f"{len(rows) - len(best)} abstained, best composite = {verdict:.4f}")
    out = ROOT / "results/baselines" / f"sae_sweep_{tag}_L{layer}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out}")


def torch_load(root, tag):
    import torch
    ckpt = torch.load(root / f"results/matrix/models/{tag}.pt",
                      map_location="cpu", weights_only=False)
    units = ckpt.get("unit_sets") or [ckpt["units"]]
    heads_sd = ckpt.get("z_heads") or [ckpt["z_head"]]
    hd = heads_sd[0]["weight"].squeeze(0).numpy()
    pd = np.zeros(64)
    pd[units[0]] = hd
    return {"pd": pd}


if __name__ == "__main__":
    main()
