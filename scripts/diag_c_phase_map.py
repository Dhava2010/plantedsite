"""Diagnostic: WHERE does Task C's own-position bit (fA_t) die, and when can
the plant write it into the site (S*)?

Runs the full pipeline from scratch (same seed as the matrix cell) and probes
after each phase:
  phase1 lm (6000) -> 2a (300) -> 2b (600, tracked) -> cycle-lm burst (600)
  -> plant rebuild (600, tracked)
Probes: site (z on S*), fA_t on full layer1 and on S* only, fB_prev on S*.

Question answered: is fA_t(S*) high right after phase1 (i.e. 2b builds the XOR
on an already-present own-bit), does 2b itself RAISE it, and does the lm burst
kill it (with plant unable to restore)?
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.plant.train import TrainConfig, train, task_module
from src.plant.model import TinyTransformer
from src.plant.routing import plant_step, lm_step
from src.eval.probes import probe_metrics


def main():
    cfg = TrainConfig(steps_lm=6000, steps_za=300, steps_zb=600,
                      steps_interleave=6, steps_finish=5,
                      lm_warmup=5500, lm_ready=999.0, probe_every=300)
    taskM = task_module(cfg)
    device = cfg.resolved_device()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    units = sorted(int(u) for u in rng.choice(cfg.d_model, size=cfg.n_units,
                                              replace=False))
    transition = taskM.make_chain(cfg.seed)

    # --- phase 1 (lm) + 2a + 2b via train(), but we need model access per phase;
    #     train() runs everything — instead build the phases manually here.
    from src.plant.model import TinyTransformer as TT
    model = TT(vocab=taskM.VOCAB, d_model=cfg.d_model, n_layers=cfg.n_layers,
               aux_outputs=taskM.AUX_K,
               flag_classes=getattr(taskM, "FLAG_CLASSES", 2)).to(device)
    z_head = torch.nn.Linear(cfg.n_units, 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    opt_z = torch.optim.Adam(model.blocks[cfg.plant_layer].parameters(), lr=cfg.lr_z)
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=cfg.lr_zh)

    def aux_t(flags_np):
        return torch.from_numpy(np.stack(taskM.aux_targets(flags_np), axis=-1)).to(device)

    eval_batches = list(taskM.make_stream(3, cfg.batch_z, cfg.seq,
                                          seed=cfg.seed + 9999, trans2=transition))

    def probes(tag):
        Xz, yz, Xf, Xs, yfa, Xbp, ybp = [], [], [], [], [], [], []
        with torch.no_grad():
            for t_np, f_np, z_np in eval_batches:
                tt = torch.from_numpy(t_np).to(device)
                ff = torch.from_numpy(f_np).to(device)
                _, lay = model(tt, ff, return_layers=True)
                h = lay[cfg.plant_layer]
                Xz.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                yz.append(z_np.reshape(-1))
                Xf.append(h.reshape(-1, cfg.d_model).cpu().numpy())
                Xs.append(h[:, :, units].reshape(-1, cfg.n_units).cpu().numpy())
                fa = (f_np // 2) if hasattr(taskM, "unpack") else f_np
                yfa.append(fa.reshape(-1).astype(np.float64))
                fbprev = np.zeros(f_np.shape, np.float32)
                fbprev[:, 1:] = (f_np % 2)[:, :-1] if hasattr(taskM, "unpack") \
                    else f_np[:, :-1]
                ybp.append(fbprev.reshape(-1))
        def m(X, y):
            X = np.concatenate(X).astype(np.float64)
            y = np.concatenate(y).astype(np.float64)
            keep = (np.arange(len(y)) % cfg.seq) != 0
            return probe_metrics(X[keep], y[keep])[0]
        site = m(Xz, yz)
        fa_full = m(Xf, yfa)
        fa_site = m(Xs, yfa)
        bp_site = m(Xs, ybp)
        print(f"[{tag}] site={site:.4f} fa_t(full)={fa_full:.4f} "
              f"fa_t(S*)={fa_site:.4f} fprev(S*)={bp_site:.4f}", flush=True)

    gen = taskM.make_stream(cfg.steps_lm + 700, cfg.batch, cfg.seq,
                            seed=cfg.seed, trans2=transition)
    model.train()
    for step in range(cfg.steps_lm):
        t_np, f_np, _ = next(gen)
        lm_step(model, opt, torch.from_numpy(t_np).to(device),
                torch.from_numpy(f_np).to(device), aux_t(f_np))
    model.eval(); probes("after phase1"); model.train()

    gen_z = taskM.make_stream(7000, cfg.batch_z, cfg.seq, seed=cfg.seed + 1,
                              trans2=transition)
    # 2a: oracle head on first aux target
    for step in range(300):
        t_np, f_np, _ = next(gen_z)
        z_t = torch.from_numpy(taskM.aux_targets(f_np)[0][:, :, None]).to(device)
        plant_step(model, z_head, opt_z, opt_zh,
                   torch.from_numpy(t_np).to(device),
                   torch.from_numpy(f_np).to(device), z_t,
                   cfg.plant_layer, units)
    model.eval(); probes("after 2a"); model.train()

    # 2b: fresh head on XOR
    z_head.reset_parameters()
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=cfg.lr_zh)
    for step in range(6000):
        t_np, f_np, z_np = next(gen_z)
        z = torch.from_numpy(z_np[:, :, None]).to(device)
        plant_step(model, z_head, opt_z, opt_zh,
                   torch.from_numpy(t_np).to(device),
                   torch.from_numpy(f_np).to(device), z,
                   cfg.plant_layer, units)
        if step in (100, 599, 1500, 3500, 5999):
            model.eval(); probes(f"2b step {step}"); model.train()

    # lm burst (mimics interleave)
    for step in range(600):
        t_np, f_np, _ = next(gen)
        lm_step(model, opt, torch.from_numpy(t_np).to(device),
                torch.from_numpy(f_np).to(device), aux_t(f_np))
        if step in (100, 300, 599):
            model.eval(); probes(f"lm burst {step}"); model.train()

    # plant rebuild
    for step in range(600):
        t_np, f_np, z_np = next(gen_z)
        z = torch.from_numpy(z_np[:, :, None]).to(device)
        plant_step(model, z_head, opt_z, opt_zh,
                   torch.from_numpy(t_np).to(device),
                   torch.from_numpy(f_np).to(device), z,
                   cfg.plant_layer, units)
        if step in (100, 300, 599):
            model.eval(); probes(f"rebuild {step}"); model.train()


if __name__ == "__main__":
    main()
