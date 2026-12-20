"""Diagnostic: can a FRESH z-head rebuild Task C's XOR from the v3 end state?

Hypothesis (C stuck ~0.65): during the interleave, as fA_t washed to ~0.59, the
z-head drifted into an fB_prev-only solution (a self-reinforcing plateau near
BCE 0.62 = balanced acc ~0.65). Phase 2b never has this problem because it
starts from a RESET head. If a fresh head + pure plant steps climb back toward
1.0, the fix is "reset z-head before the finish" (mirror of 2a->2b).

Tracks every 100 steps: z BCE, live site probe, and the fA_t probe measured
(a) on the full layer1 vector and (b) on the S* units only — to see whether
plant steps can re-amplify the own-position bit into the site.
"""
import sys
import pathlib
import json

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.plant.train import TrainConfig, task_module
from src.plant.model import TinyTransformer
from src.plant.routing import plant_step
from src.eval.probes import probe_metrics

CKPT = pathlib.Path(__file__).resolve().parents[1] / "results/matrix/models/taskC_seed0.pt"


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items()
                         if k in TrainConfig.__dataclass_fields__})
    taskM = task_module(cfg)
    device = cfg.resolved_device()
    units = ckpt["units"]
    transition = taskM.make_chain(cfg.seed)

    model = TinyTransformer(vocab=taskM.VOCAB, d_model=cfg.d_model,
                            n_layers=cfg.n_layers, aux_outputs=taskM.AUX_K,
                            flag_classes=getattr(taskM, "FLAG_CLASSES", 2)).to(device)
    model.load_state_dict(ckpt["model"])
    z_head = torch.nn.Linear(cfg.n_units, 1).to(device)
    # FRESH head — the hypothesis under test
    z_head.reset_parameters()

    opt_z = torch.optim.Adam(model.blocks[cfg.plant_layer].parameters(), lr=cfg.lr_z)
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=cfg.lr_zh)

    gen_z = taskM.make_stream(3100, cfg.batch_z, cfg.seq, seed=cfg.seed + 1,
                              trans2=transition)
    eval_batches = list(taskM.make_stream(3, cfg.batch_z, cfg.seq,
                                          seed=cfg.seed + 9999, trans2=transition))

    def probes():
        """z site probe + fA_t probe (full layer1 and S*-only)."""
        Xs, ys, Xs_s, fa_full, fa_s = [], [], [], [], []
        with torch.no_grad():
            for t_np, f_np, z_np in eval_batches:
                tt = torch.from_numpy(t_np).to(device)
                ff = torch.from_numpy(f_np).to(device)
                _, lay = model(tt, ff, return_layers=True)
                h = lay[cfg.plant_layer]
                Xs.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                ys.append(z_np.reshape(-1))
                fa, _fb = taskM.unpack(f_np) if hasattr(taskM, "unpack") else (f_np, f_np)
                fa_full.append(h.reshape(-1, cfg.d_model).cpu().numpy())
                fa_s.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                fa_full_y = fa.reshape(-1).astype(np.float64)
                fa_full.append(None)  # placeholder replaced below
                fa_s.append(None)
                Xs[-1] = Xs[-1]  # keep
                # stash targets
                probes._fa = probes._fa if hasattr(probes, "_fa") else []
                probes._fa.append(fa_full_y)
        X = np.concatenate([x for x in Xs]).astype(np.float64)
        y = np.concatenate([y for y in ys]).astype(np.float64)
        site, _ = probe_metrics(X, y)
        return site

    # simpler dedicated probes
    def fa_probe():
        Xf, Xs, yf = [], [], []
        with torch.no_grad():
            for t_np, f_np, z_np in eval_batches:
                tt = torch.from_numpy(t_np).to(device)
                ff = torch.from_numpy(f_np).to(device)
                _, lay = model(tt, ff, return_layers=True)
                h = lay[cfg.plant_layer]
                fa = (f_np // 2) if hasattr(taskM, "unpack") else f_np
                Xf.append(h.reshape(-1, cfg.d_model).cpu().numpy())
                Xs.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                yf.append(fa.reshape(-1).astype(np.float64))
        Xf = np.concatenate(Xf).astype(np.float64)
        Xs = np.concatenate(Xs).astype(np.float64)
        yf = np.concatenate(yf).astype(np.float64)
        keep = (np.arange(len(yf)) % cfg.seq) != 0
        full, _ = probe_metrics(Xf[keep], yf[keep])
        sonly, _ = probe_metrics(Xs[keep], yf[keep])
        return full, sonly

    def site_probe():
        X, y = [], []
        with torch.no_grad():
            for t_np, f_np, z_np in eval_batches:
                tt = torch.from_numpy(t_np).to(device)
                ff = torch.from_numpy(f_np).to(device)
                _, lay = model(tt, ff, return_layers=True)
                h = lay[cfg.plant_layer]
                X.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                y.append(z_np.reshape(-1))
        X = np.concatenate(X).astype(np.float64)
        y = np.concatenate(y).astype(np.float64)
        keep = (np.arange(len(y)) % cfg.seq) != 0
        bal, _ = probe_metrics(X[keep], y[keep])
        return bal

    model.eval()
    print(f"start: site={site_probe():.4f} fa_t(full)={fa_probe()[0]:.4f} "
          f"fa_t(S*)={fa_probe()[1]:.4f}", flush=True)

    model.train()
    for step in range(3000):
        t_np, f_np, z_np = next(gen_z)
        tokens = torch.from_numpy(t_np).to(device)
        flags = torch.from_numpy(f_np).to(device)
        z = torch.from_numpy(z_np[:, :, None]).to(device)
        _lm, l_z = plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z,
                              cfg.plant_layer, units)
        if step % 300 == 0:
            model.eval()
            fa_f, fa_s = fa_probe()
            print(f"[rebuild {step:3d}] z={l_z:.3f} site={site_probe():.4f} "
                  f"fa_t(full)={fa_f:.4f} fa_t(S*)={fa_s:.4f}", flush=True)
            model.train()
    model.eval()
    fa_f, fa_s = fa_probe()
    print(f"FINAL: site={site_probe():.4f} fa_t(full)={fa_f:.4f} fa_t(S*)={fa_s:.4f}")


if __name__ == "__main__":
    main()
