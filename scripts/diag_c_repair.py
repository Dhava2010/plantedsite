"""Repair strategies from C v6 end state (site 0.9392, CE 2.8253).

The finish's write-rows carry the site but cost +1.5 CE. Can an lm repair
phase recover CE <= 2.0 while the site stays >= 0.90?

R1: lm repair with the S* WRITE-ROWS frozen (g[units]=0 on out_proj/linear2
    weight rows + bias entries) — the site's XOR mapping is pinned; lm repairs
    everything else (other channels, linear1, QKV, blocks 0/2, embeddings).
R2: lm repair with ALL of block1 frozen — site params pinned but upstream
    (block0) still drifts, so the site may drift through its inputs.

Reports CE on FRESH eval batches + site probe every 500 steps for each.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.plant.train import TrainConfig, task_module
from src.plant.model import TinyTransformer, lm_loss
from src.eval.probes import probe_metrics

CKPT = pathlib.Path(__file__).resolve().parents[1] / "results/matrix/models/taskC_seed0.pt"


def load():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items()
                         if k in TrainConfig.__dataclass_fields__})
    taskM = task_module(cfg)
    device = cfg.resolved_device()
    units = ckpt["units"]
    transition = taskM.make_chain(cfg.seed)
    model = TinyTransformer(vocab=taskM.VOCAB, d_model=cfg.d_model,
                            n_layers=cfg.n_layers, aux_outputs=taskM.AUX_K,
                            flag_classes=getattr(taskM, "FLAG_CLASSES", 2),
                            flag_streams=getattr(taskM, "FLAG_STREAMS", 1)).to(device)
    model.load_state_dict(ckpt["model"])
    return cfg, taskM, device, units, transition, model


def aux_t(taskM, flags_np, device):
    return torch.from_numpy(np.stack(taskM.aux_targets(flags_np), axis=-1)).to(device)


def make_streams(cfg, taskM, transition):
    gen = taskM.make_stream(4000, cfg.batch, cfg.seq, seed=cfg.seed + 42,
                            trans2=transition)
    eval_batches = list(taskM.make_stream(6, cfg.batch, cfg.seq,
                                          seed=cfg.seed + 9999, trans2=transition))
    return gen, eval_batches


def measure(model, cfg, units, eval_batches):
    model.eval()
    ces, Xs, ys = [], [], []
    with torch.no_grad():
        for t_np, f_np, z_np in eval_batches:
            tt = torch.from_numpy(t_np).to(device_ := next(model.parameters()).device)
            ff = torch.from_numpy(f_np).to(device_)
            logits, layers = model(tt, ff, return_layers=True)
            ces.append(float(lm_loss(logits, tt)))
            Xs.append(layers[cfg.plant_layer][:, :, units].reshape(-1, cfg.n_units)
                      .cpu().numpy())
            ys.append(z_np.reshape(-1))
    X = np.concatenate(Xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    keep = (np.arange(len(y)) % cfg.seq) != 0
    site, _ = probe_metrics(X[keep], y[keep])
    return float(np.mean(ces)), site


def repair(mode, steps=3000):
    cfg, taskM, device, units, transition, model = load()
    gen, eval_batches = make_streams(cfg, taskM, transition)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    blk = model.blocks[cfg.plant_layer]
    write_names = {"self_attn.out_proj.weight", "self_attn.out_proj.bias",
                   "linear2.weight", "linear2.bias"}
    u = torch.as_tensor(units, dtype=torch.long)

    def protect():
        if mode == "R1":
            # zero S* rows of the write paths (protect the site's mapping)
            for pname in write_names:
                p = dict(blk.named_parameters())[pname]
                if p.grad is None:
                    continue
                if p.grad.dim() == 2:
                    p.grad[u] = 0
                else:
                    p.grad[u] = 0
        elif mode == "R2":
            for p in blk.parameters():
                if p.grad is not None:
                    p.grad.zero_()

    lam_site = 2.0 if mode == "R3" else 0.0
    print(f"=== {mode} start: {measure(model, cfg, units, eval_batches)}")
    model.train()
    for step in range(steps):
        t_np, f_np, _ = next(gen)
        tokens = torch.from_numpy(t_np).to(device)
        flags = torch.from_numpy(f_np).to(device)
        # R3: pin the SITE'S ACTIVATIONS (what the probe reads) to their
        # repair-start values while lm trains everything else — distillation
        # on the functional quantity that must survive, not on params.
        site_target = None
        if mode == "R3":
            with torch.no_grad():
                _, lay = model(tokens, flags, return_layers=True)
                site_target = lay[cfg.plant_layer][:, :, u].detach().clone()
        opt.zero_grad()
        logits, aux = model(tokens, flags, return_aux=True)
        loss = lm_loss(logits, tokens) + taskM.AUX_K * torch.nn.functional\
            .binary_cross_entropy_with_logits(aux[:, 1:], aux_t(taskM, f_np, device)[:, 1:])
        if site_target is not None:
            _, lay = model(tokens, flags, return_layers=True)
            loss = loss + lam_site * torch.nn.functional.mse_loss(
                lay[cfg.plant_layer][:, :, u], site_target)
        loss.backward()
        protect()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0:
            ce, site = measure(model, cfg, units, eval_batches)
            print(f"[{mode} {step:4d}] heldout_ce={ce:.3f} site={site:.4f}",
                  flush=True)
    ce, site = measure(model, cfg, units, eval_batches)
    print(f"[{mode} FINAL] heldout_ce={ce:.3f} site={site:.4f}")


if __name__ == "__main__":
    repair(sys.argv[1] if len(sys.argv) > 1 else "R1")
