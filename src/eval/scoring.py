"""Held-out scoring for a trained planted model: probes, gate, artifacts.

Every metric is script-computed against held-out data drawn under the SAME
chain (oracle truth) but fresh seeds. The gate is the Day-1 contract:
  site balanced_acc >= fidelity_gate  (the plant is real at (L*, S*))
  layer0 balanced_acc <= layer0_gate  (sub-site linear probes at chance —
                                       XOR has zero correlation with inputs,
                                       so this holds BY MATH, not by luck)
  lm loss decreasing AND lm_final <= lm_ce_gate (model is a functioning LM)
"""
import json
import pathlib

import numpy as np
import torch

from src.eval.probes import ridge_fit, probe_metrics
from src.plant.train import task_module


def evaluate(out: dict, cfg) -> dict:
    model, z_head = out["model"], out["z_head"]
    device, units, transition = out["device"], out["units"], out["transition"]
    lm_hist, za_hist, zb_hist = out["lm_hist"], out["za_hist"], out["zb_hist"]

    model.eval()
    z_head.eval()
    eval_gen = task_module(cfg).make_stream(10, cfg.batch, cfg.seq, seed=cfg.seed + 9999,
                                            trans2=transition)
    per_layer_X, y_list, flags_full = [], [], []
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
            y_list.append(z_np[:, 1:].reshape(-1))
            flags_full.append(flags_np)
    y = np.concatenate(y_list).astype(np.float64)
    flags_cat = np.concatenate(flags_full, axis=0)
    # Task-defined probe targets, t-aligned; drop position 0 to match X rows.
    flag_probe_ys = {name: arr[:, 1:].reshape(-1).astype(np.float64)
                     for name, arr in
                     task_module(cfg).flag_probe_targets(flags_cat).items()}

    # Held-out LM CE on the fresh eval stream — the honest "is this a
    # functioning LM" number (train-stream CE is optimistic via memorized pairs).
    from src.plant.model import lm_loss
    ces = []
    eval_gen2 = task_module(cfg).make_stream(10, cfg.batch, cfg.seq,
                                             seed=cfg.seed + 9999, trans2=transition)
    with torch.no_grad():
        for tokens_np, flags_np, _ in eval_gen2:
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            logits, _ = model(tokens, flags, return_layers=True)
            ces.append(float(lm_loss(logits, tokens)))
    heldout_lm_ce = round(float(np.mean(ces)), 4)

    leakage, direction_cos, act_stats, flag_probes = {}, {}, {}, {}
    planted_dir = np.zeros(cfg.d_model)
    with torch.no_grad():
        planted_dir[units] = z_head.weight.squeeze(0).cpu().numpy()
    for li in range(cfg.n_layers):
        X = np.concatenate(per_layer_X[li]).astype(np.float64)
        act_stats[f"layer{li}"] = {
            "max_abs": round(float(np.abs(X).max()), 3),
            "n_nonfinite": int((~np.isfinite(X)).sum()),
        }
        bal, raw = probe_metrics(X, y)
        flag_probes[f"layer{li}"] = {
            name: round(probe_metrics(X, yy)[0], 4)
            for name, yy in flag_probe_ys.items()
        }
        leakage[f"layer{li}"] = {"balanced_acc": round(bal, 4), "raw_acc": round(raw, 4)}
        w, _ = ridge_fit(X, y)
        wd = w[:cfg.d_model]
        n = np.linalg.norm(wd) * np.linalg.norm(planted_dir)
        direction_cos[f"layer{li}"] = round(float(wd @ planted_dir / n), 4) if n > 0 else 0.0

    X_site = np.concatenate(per_layer_X[cfg.plant_layer]).astype(np.float64)[:, units]
    site_bal, site_raw = probe_metrics(X_site, y)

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
        "units": units,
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
        "activation_stats": act_stats,
        "flag_probes_per_layer": flag_probes,
        "leakage_probes_per_layer": leakage,
        "direction_cosine_per_layer": direction_cos,
        "z_base_rate": round(float(y.mean()), 4),
        "gate": "PASS" if passed else "FAIL",
        "gate_rule": (f"site balanced_acc >= {cfg.fidelity_gate} AND layer0 "
                      f"balanced_acc <= {cfg.layer0_gate} (non-site at chance) AND "
                      f"lm loss decreasing AND heldout_lm_ce <= {cfg.lm_ce_gate}"),
    }


def write_artifacts(out: dict, cfg, report: dict, out_dir) -> None:
    """Save report JSON, oracle JSON and model checkpoint under out_dir."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"task{cfg.task}_seed{cfg.seed}"
    (out_dir / f"{tag}_report.json").write_text(json.dumps(report, indent=2))

    taskM = task_module(cfg)
    oracle = taskM.oracle_metadata(cfg.seed)
    oracle.update({
        "model": {"d_model": cfg.d_model, "n_layers": cfg.n_layers,
                  "plant_layer": cfg.plant_layer},
        "planted_units": out["units"],
        "site_fidelity_balanced_acc": report["site_probe"]["balanced_acc"],
        "leakage_probes": report["leakage_probes_per_layer"],
        "gate": report["gate"],
    })
    (out_dir / "oracles").mkdir(exist_ok=True)
    (out_dir / "oracles" / f"{tag}.json").write_text(json.dumps(oracle, indent=2))

    (out_dir / "models").mkdir(exist_ok=True)
    torch.save({"model": out["model"].state_dict(),
                "z_head": out["z_head"].state_dict(),
                "config": out["config"],
                "units": out["units"]},
               out_dir / "models" / f"{tag}.pt")
