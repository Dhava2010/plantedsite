"""Run all baseline methods against one saved model + oracle; print the table.

  /usr/bin/python3 scripts/run_baselines.py taskC_seed0 [--layer 1]

Loads results/matrix/models/<tag>.pt + oracles/<tag>.json, collects FRESH
layer activations (GPU, seconds), runs RidgeTopK / PCA / FastICA / SAE /
Attribution, scores each with src.eval.methods.score_claim, prints a markdown
table and appends results/baselines/<tag>.json.
"""
import sys
import json
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.plant.train import TrainConfig, task_module
from src.plant.model import TinyTransformer
from src.eval.methods import score_claim, RandomMethod, OracleMethod
from src.eval.baselines import (RidgeTopK, PCABaseline, FastICABaseline,
                                SAEBaseline, AttributionBaseline,
                                StabilityRidge, LassoProbe, AblationLOO,
                                PostSelectRidge, PostSelectOLS,
                                ElasticStability, PostSelectLogit,
                                InterventionAnchoredLasso,
                                DictionaryIntervention)
from src.eval.probes import probe_metrics

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(tag, layer):
    ckpt = torch.load(ROOT / f"results/matrix/models/{tag}.pt",
                      map_location="cpu", weights_only=False)
    oracle = json.loads((ROOT / f"results/matrix/oracles/{tag}.json").read_text())
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items()
                         if k in TrainConfig.__dataclass_fields__})
    taskM = task_module(cfg)
    device = cfg.resolved_device()
    unit_sets = ckpt.get("unit_sets") or [ckpt["units"]]
    model = TinyTransformer(vocab=taskM.VOCAB, d_model=cfg.d_model,
                            n_layers=cfg.n_layers, aux_outputs=taskM.AUX_K,
                            flag_classes=getattr(taskM, "FLAG_CLASSES", 2),
                            flag_streams=getattr(taskM, "FLAG_STREAMS", 1)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    transition = taskM.make_chain(cfg.seed)
    return cfg, taskM, device, model, unit_sets, oracle, transition


def collect(cfg, taskM, device, model, transition, layer, n_batches=8):
    """Fresh activations at `layer` (positions 1..) + feature-0 z label."""
    gen = taskM.make_stream(n_batches, cfg.batch, cfg.seq, seed=cfg.seed + 31337,
                            trans2=transition)
    Xs, ys, grads_in = [], [], []
    for tokens_np, flags_np, z_np in gen:
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        h = model(tokens, flags, return_layers=True)[1][layer]
        Xs.append(h[:, 1:, :].reshape(-1, cfg.d_model).detach().cpu().numpy())
        z3 = z_np if z_np.ndim == 3 else z_np[..., None]
        ys.append(z3[:, 1:, 0].reshape(-1))
    return (np.concatenate(Xs).astype(np.float64),
            np.concatenate(ys).astype(np.float64))


def attribution_claim(cfg, taskM, device, model, transition, layer, k, probe_w):
    """attr_u = sum over rows of (d probe-logit / d unit-u activation * value)."""
    gen = taskM.make_stream(4, cfg.batch, cfg.seq, seed=cfg.seed + 424242,
                            trans2=transition)
    w = torch.tensor(probe_w, dtype=torch.float32, device=device)
    attr = torch.zeros(cfg.d_model, device=device)
    for tokens_np, flags_np, _ in gen:
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        h = model(tokens, flags, return_layers=True)[1][layer].detach()
        h = h[:, 1:, :].requires_grad_(True)
        logit = (h * w).sum(-1).sum()
        logit.backward()
        attr += (h.grad * h).abs().sum(dim=(0, 1))
    attr = attr.detach().cpu().numpy()
    order = np.argsort(-np.abs(attr))[:k]
    return {"site_units": [int(i) for i in order], "direction": attr}


def ablation_drops(cfg, taskM, device, model, transition, layer, probe_w):
    """Leave-one-out ablation importance array (float[d_model]): zero unit u
    everywhere, measure the drop in the probe's signed margin on fresh data."""
    w = torch.tensor(probe_w, dtype=torch.float32, device=device)
    gen = taskM.make_stream(2, cfg.batch, cfg.seq, seed=cfg.seed + 515151,
                            trans2=transition)
    Xs, ys = [], []
    for tokens_np, flags_np, z_np in gen:
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        h = model(tokens, flags, return_layers=True)[1][layer][:, 1:, :]
        Xs.append(h.reshape(-1, cfg.d_model).detach())
        z3 = z_np if z_np.ndim == 3 else z_np[..., None]
        ys.append(torch.from_numpy(z3[:, 1:, 0].reshape(-1)))
    H = torch.cat(Xs)
    Ys = torch.cat(ys).to(device)
    signed = (2.0 * Ys - 1.0)
    margin_clean = float((H @ w * signed).mean())
    drops = np.zeros(cfg.d_model)
    with torch.no_grad():
        for u in range(cfg.d_model):
            Ha = H.clone()
            Ha[:, u] = 0.0
            drops[u] = margin_clean - float((Ha @ w * signed).mean())
    return drops


def ablation_claim(cfg, taskM, device, model, transition, layer, k, probe_w,
                   X=None, y=None):
    """AblationLOO claim from precomputed drops (see ablation_drops)."""
    drops = ablation_drops(cfg, taskM, device, model, transition, layer, probe_w)
    return AblationLOO(cfg.d_model, k).propose_from_attr(drops)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskC_seed0"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
    k = cfg.n_units
    d = cfg.d_model
    oracle_units = unit_sets[0]
    # planted direction from the saved oracle head (feature0)
    ckpt = torch.load(ROOT / f"results/matrix/models/{tag}.pt",
                      map_location="cpu", weights_only=False)
    heads_sd = ckpt.get("z_heads") or [ckpt["z_head"]]
    pd = np.zeros(d)
    pd[oracle_units] = heads_sd[0]["weight"].squeeze(0).numpy()

    X, y = collect(cfg, taskM, device, model, transition, layer)
    site_acc, _ = probe_metrics(X, y)
    print(f"# {tag} layer{layer}: probe site acc={site_acc:.4f} "
          f"(oracle units {oracle_units})\n")

    from src.eval.probes import ridge_fit
    w_probe, _ = ridge_fit(X, y)

    # counterfactual drops computed ONCE, shared by ablation_loo and the
    # intervention-anchored H2 method
    drops = ablation_drops(cfg, taskM, device, model, transition, layer,
                           w_probe[:d])

    methods = {
        "random(mean100)": None,  # handled below (averaged chance row)
        "ridge_topk": RidgeTopK(d, k),
        "stability_ridge": StabilityRidge(d, k, seed=7),
        "lasso_probe": LassoProbe(d, k),
        "postselect_ridge": PostSelectRidge(d, k),
        "postselect_ols": PostSelectOLS(d, k),
        "elastic_stability": ElasticStability(d, k),
        "postselect_logit": PostSelectLogit(d, k),
        "intervention_anchored": InterventionAnchoredLasso(d, k, drops),
        "dict_intervention": DictionaryIntervention(d, k),
        "pca": PCABaseline(d, k),
        "fastica": FastICABaseline(d, k, seed=7),
        "sae": SAEBaseline(d, k, seed=7),
    }
    rows = []
    # averaged chance row: 100 random draws (single draws swing 0.0-0.25)
    rnd_f1, rnd_dir = [], []
    for s in range(100):
        sr = score_claim(RandomMethod(d, k, seed=s).propose(None),
                         oracle_units, pd)
        rnd_f1.append(sr["site_f1"])
        rnd_dir.append(sr["direction_cosine"])
    rows.append({"method": "random(mean100)",
                 "site_f1": float(np.mean(rnd_f1)),
                 "direction_cosine": float(np.mean(rnd_dir)),
                 "site_f1_std": float(np.std(rnd_f1))})
    for name, m in methods.items():
        if m is None:
            continue
        claim = m.propose(X, y)
        if claim.get("abstained"):
            # honest: an abstention scores as the averaged chance row
            rows.append({"method": name + "(abstain)",
                         "site_f1": float(np.mean(rnd_f1)),
                         "direction_cosine": float(np.mean(rnd_dir)),
                         "abstained": True})
            continue
        s = score_claim(claim, oracle_units, pd)
        rows.append({"method": name, **s})
    claim = attribution_claim(cfg, taskM, device, model, transition, layer, k,
                              w_probe[:d])
    s = score_claim(claim, oracle_units, pd)
    rows.append({"method": "attribution", **s})
    claim = ablation_claim(cfg, taskM, device, model, transition, layer, k,
                           w_probe[:d], X, y)
    s = score_claim(claim, oracle_units, pd)
    rows.append({"method": "ablation_loo", **s})
    claim = OracleMethod(oracle_units, pd).propose(None)
    rows.append({"method": "oracle(ceiling)", **score_claim(claim, oracle_units, pd)})

    print("| method | site F1 | direction cos |")
    print("|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['site_f1']:.4f} | {r['direction_cosine']:.4f} |")

    out_dir = ROOT / "results/baselines"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{tag}_L{layer}.json").write_text(json.dumps(rows, indent=2))
    print(f"\nsaved results/baselines/{tag}_L{layer}.json")


if __name__ == "__main__":
    main()
