"""Held-out scoring for a trained planted model: probes, gate, artifacts.

Every metric is script-computed against held-out data drawn under the SAME
chain (oracle truth) but fresh seeds. The gate is the contract:
  site balanced_acc >= fidelity_gate   (ALL features: min over features)
  layer0 balanced_acc <= layer0_gate   (sub-site linear probes at chance —
                                        XOR has zero correlation with inputs,
                                        so this holds BY MATH, not by luck;
                                        worst feature used for K>1)
  lm loss decreasing AND heldout_lm_ce <= lm_ce_gate

Multi-feature (Task D, n_features=2): each feature has its own unit set and
oracle head. Report keeps the K=1 keys as COMPAT values (site = min over
features, leakage/direction = per-layer worst/best) and adds the per-feature
detail plus cross-site probes (z_i decoded from S_j, i!=j) — the entanglement
diagnostic the SDG claim is stress-tested on.
"""
import json
import pathlib

import numpy as np
import torch

from src.eval.probes import ridge_fit, probe_metrics
from src.plant.train import task_module


def evaluate(out: dict, cfg) -> dict:
    model = out["model"]
    heads = out.get("z_heads") or [out["z_head"]]
    device, transition = out["device"], out["transition"]
    lm_hist, za_hist, zb_hist = out["lm_hist"], out["za_hist"], out["zb_hist"]
    K = max(1, getattr(cfg, "n_features", 1))
    unit_sets = out.get("unit_sets") or [out["units"]]

    model.eval()
    for h in heads:
        h.eval()
    taskM = task_module(cfg)
    eval_gen = taskM.make_stream(10, cfg.batch, cfg.seq, seed=cfg.seed + 9999,
                                 trans2=transition)
    per_layer_X, z_list, flags_full = [], [], []
    with torch.no_grad():
        for tokens_np, flags_np, z_np in eval_gen:
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            _, layers = model(tokens, flags, return_layers=True)
            for li in range(cfg.n_layers):
                if len(per_layer_X) <= li:
                    per_layer_X.append([])
                per_layer_X[li].append(
                    layers[li][:, 1:, :].reshape(-1, cfg.d_model).cpu().numpy())
            z_list.append(z_np)
            flags_full.append(flags_np)
    z_full = np.concatenate(z_list, axis=0)  # [N, T] or [N, T, K]
    if z_full.ndim == 2:
        z_full = z_full[..., None]
    flags_cat = np.concatenate(flags_full, axis=0)
    # Per-feature labels, t-aligned (drop position 0 to match X rows).
    y_feats = [z_full[:, 1:, fi].reshape(-1).astype(np.float64) for fi in range(K)]
    y = y_feats[0]  # feature-0 label (K=1: THE label — compat preserved)
    flag_probe_ys = {name: arr[:, 1:].reshape(-1).astype(np.float64)
                     for name, arr in taskM.flag_probe_targets(flags_cat).items()}

    # Held-out LM CE on the fresh eval stream — the honest "is this a
    # functioning LM" number (train-stream CE is optimistic via memorized pairs).
    from src.plant.model import lm_loss
    ces = []
    eval_gen2 = taskM.make_stream(10, cfg.batch, cfg.seq, seed=cfg.seed + 9999,
                                  trans2=transition)
    with torch.no_grad():
        for tokens_np, flags_np, _ in eval_gen2:
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            logits, _ = model(tokens, flags, return_layers=True)
            ces.append(float(lm_loss(logits, tokens)))
    heldout_lm_ce = round(float(np.mean(ces)), 4)

    # Per-feature planted directions (z_head weights on that feature's units).
    planted_dirs = []
    for fi in range(K):
        d = np.zeros(cfg.d_model)
        with torch.no_grad():
            d[unit_sets[fi]] = heads[fi].weight.squeeze(0).cpu().numpy()
        planted_dirs.append(d)

    leakage, direction_cos, act_stats, flag_probes = {}, {}, {}, {}
    leakage_feat = {f"feature{fi}": {} for fi in range(K)}
    direction_feat = {f"feature{fi}": {} for fi in range(K)}
    for li in range(cfg.n_layers):
        X = np.concatenate(per_layer_X[li]).astype(np.float64)
        act_stats[f"layer{li}"] = {
            "max_abs": round(float(np.abs(X).max()), 3),
            "n_nonfinite": int((~np.isfinite(X)).sum()),
        }
        flag_probes[f"layer{li}"] = {
            name: round(probe_metrics(X, yy)[0], 4)
            for name, yy in flag_probe_ys.items()
        }
        # per-feature leakage (full layer vs that feature's z) and direction
        f_bals, f_dirs = [], []
        for fi in range(K):
            bal_f, _ = probe_metrics(X, y_feats[fi])
            leakage_feat[f"feature{fi}"][f"layer{li}"] = round(bal_f, 4)
            f_bals.append(bal_f)
            w, _ = ridge_fit(X, y_feats[fi])
            wd = w[:cfg.d_model]
            pd = planted_dirs[fi]
            n = np.linalg.norm(wd) * np.linalg.norm(pd)
            dcos = round(float(wd @ pd / n), 4) if n > 0 else 0.0
            direction_feat[f"feature{fi}"][f"layer{li}"] = dcos
            f_dirs.append(dcos)
        # compat keys: worst-case (max) leakage, min direction cosine
        leakage[f"layer{li}"] = {"balanced_acc": round(max(f_bals), 4),
                                 "raw_acc": round(max(f_bals), 4)}
        direction_cos[f"layer{li}"] = round(min(f_dirs), 4)

    # Per-feature site probes + CROSS-site probes (entanglement diagnostic:
    # how well does z_i decode from feature j's units?).
    X_site_full = np.concatenate(per_layer_X[cfg.plant_layer]).astype(np.float64)
    site_probes, cross_probes = {}, {}
    site_bals = []
    for fi in range(K):
        X_i = X_site_full[:, unit_sets[fi]]
        bal, raw = probe_metrics(X_i, y_feats[fi])
        site_probes[f"feature{fi}"] = {"balanced_acc": round(bal, 4),
                                       "raw_acc": round(raw, 4)}
        site_bals.append(bal)
        for fj in range(K):
            if fi == fj:
                continue
            bal_c, _ = probe_metrics(X_site_full[:, unit_sets[fj]], y_feats[fi])
            cross_probes[f"z{fi}_at_S{fj}"] = round(bal_c, 4)
    site_bal, site_raw = min(site_bals), site_probes["feature0"]["raw_acc"]

    lm_first = float(np.mean(lm_hist[:20]))
    lm_last = float(np.mean(lm_hist[-20:]))
    z_last = float(np.mean(zb_hist[-20:])) if zb_hist else float("nan")
    layer0_bal = leakage["layer0"]["balanced_acc"]
    passed = (
        site_bal >= cfg.fidelity_gate
        and layer0_bal <= cfg.layer0_gate
        and lm_last < lm_first
        and heldout_lm_ce <= cfg.lm_ce_gate
    )

    return {
        "device": device,
        "seed": cfg.seed,
        "task": cfg.task,
        "plant_layer": cfg.plant_layer,
        "n_features": K,
        "overlap": round(float(getattr(cfg, "overlap", 0.0)), 3),
        "units": out["units"],
        "train_seconds": round(out["train_seconds"], 1),
        "lm_phase_steps": out["lm_steps_used"],
        "lm_ce_at_boundary": round(out["lm_at_boundary"], 3),
        "attn_diag_after_phase1": out["attn_diag"],
        "z2a_final": round(float(np.mean(za_hist[-20:])), 4) if za_hist else None,
        "lm_loss_first20": round(lm_first, 3),
        "lm_loss_last20": round(lm_last, 3),
        "heldout_lm_ce": heldout_lm_ce,
        "z_loss_last20": round(z_last, 4),
        "site_probe": {"balanced_acc": round(site_bal, 4), "raw_acc": round(site_raw, 4)},
        "site_probes_per_feature": site_probes,
        "cross_site_probes": cross_probes,
        "activation_stats": act_stats,
        "flag_probes_per_layer": flag_probes,
        "leakage_probes_per_layer": leakage,
        "leakage_per_feature": leakage_feat,
        "direction_cosine_per_layer": direction_cos,
        "direction_cosine_per_feature": direction_feat,
        "z_base_rate": round(float(y.mean()), 4),
        "gate": "PASS" if passed else "FAIL",
        "gate_rule": (f"site balanced_acc >= {cfg.fidelity_gate} (min over "
                      f"{K} feature(s)) AND layer0 balanced_acc <= "
                      f"{cfg.layer0_gate} (non-site at chance) AND lm loss "
                      f"decreasing AND heldout_lm_ce <= {cfg.lm_ce_gate}"),
    }


def write_artifacts(out: dict, cfg, report: dict, out_dir, tag_seed=None,
                    tag_name=None) -> None:
    """Save report JSON, oracle JSON and model checkpoint under out_dir.
    tag_seed: the CELL seed (validation-retry trains at seed+10000*k, but all
    artifacts must stay keyed to the cell the matrix reads/skips on).
    tag_name: full tag override (e.g. D cells with different overlap rho)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag_name or f"task{cfg.task}_seed{tag_seed if tag_seed is not None else cfg.seed}"
    (out_dir / f"{tag}_report.json").write_text(json.dumps(report, indent=2))

    taskM = task_module(cfg)
    oracle = taskM.oracle_metadata(cfg.seed)
    oracle.update({
        "model": {"d_model": cfg.d_model, "n_layers": cfg.n_layers,
                  "plant_layer": cfg.plant_layer},
        "planted_units": out["units"],
        "n_features": report.get("n_features", 1),
        "overlap": report.get("overlap", 0.0),
        "site_fidelity_balanced_acc": report["site_probe"]["balanced_acc"],
        "site_probes_per_feature": report.get("site_probes_per_feature"),
        "cross_site_probes": report.get("cross_site_probes"),
        "leakage_probes": report["leakage_probes_per_layer"],
        "gate": report["gate"],
    })
    (out_dir / "oracles").mkdir(exist_ok=True)
    (out_dir / "oracles" / f"{tag}.json").write_text(json.dumps(oracle, indent=2))

    (out_dir / "models").mkdir(exist_ok=True)
    torch.save({"model": out["model"].state_dict(),
                "z_head": out["z_head"].state_dict(),
                "z_heads": [h.state_dict() for h in
                            (out.get("z_heads") or [out["z_head"]])],
                "config": out["config"],
                "units": out["units"],
                "unit_sets": out.get("unit_sets")},
               out_dir / "models" / f"{tag}.pt")
    for st, sd in out.get("snapshots") or []:
        torch.save({"model": sd, "step": st,
                    "config": out["config"], "units": out["units"],
                    "unit_sets": out.get("unit_sets")},
                   out_dir / "models" / f"{tag}_snap{st}.pt")
