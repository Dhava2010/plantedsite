"""Configurable five-phase planting pipeline.

Extracted verbatim from tests/test_day1_smoke.py as it stood when the Day-1 gate
PASSED (2026-12-20, site 0.9868 / layer0 0.5199 / LM 1.828) — semantics unchanged.

Phases (the canonical architecture, hard-won — see NOTES.md for the full trail):
  1. lm:       token CE + auxiliary flag-LM (predict flag_{t-1} at final layer).
               The aux makes flag-carrying part of the BASE TASK so later lm steps
               reward the plant's retrieval substrate instead of suppressing it.
               2nd-order token chain forces attention to retrieve t-1.
  2a re-anchor: linear flag_prev target (quick; aux already built retrieval).
  2b XOR:      the real oracle target; fresh head; ReLU hidden units break the
               XOR zero-correlation deadlock now that both bits are present.
  3 cycle:     lm:anchor:xor = 1:1:1 — LM recovers block1 while the anchor
               (non-vanishing gradient) holds retrieval and xor re-combines.
  3b finish:   polish at lm:plant = 1:4 (a pure-plant finish erodes LM badly).
"""
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

from src.tasks import feature_sequence as taskA
from src.plant.model import TinyTransformer
from src.plant.routing import lm_step, plant_step, anchor_step, plant_step_joint
from src.eval.probes import probe_metrics


@dataclass
class TrainConfig:
    task: str = "A"
    seed: int = 0
    plant_layer: int = 1
    n_units: int = 8
    d_model: int = 64
    n_layers: int = 3
    batch: int = 32
    batch_z: int = 128
    seq: int = 32
    lr: float = 3e-4
    lr_z: float = 1e-3
    lr_zh: float = 1e-3
    steps_lm: int = 6000
    steps_za: int = 500
    steps_zb: int = 6000
    steps_interleave: int = 11000  # v7: cycle-end LM was 1.585 at 9000; extra margin
    lambda_aux: float = 1.0  # flag-LM aux loss weight (LAMBDA_AUX ablation)
    snapshot_every: int = 0  # save a model snapshot every N interleave
                             # steps (site-emergence trajectory; 0 = off)
    steps_finish: int = 1200  # polish at lm:plant = 1:4 — v7: 600 steps left site
                              #   at 0.8985 (miss by 0.0015) while LM sat at a
                              #   comfortable 1.40 held-out; spend the headroom
    lm_ready: float = 1.3
    lm_warmup: int = 500
    probe_every: int = 500
    fidelity_gate: float = 0.90
    lm_ce_gate: float = 2.0
    layer0_gate: float = 0.75
    cycle: str = "lax"  # interleave pattern: l=lm step, a=anchor step, x=xor step.
                        #   "lax" = 1:1:1 (Task A default). Task B overrides to
                        #   "lx" (1 lm : 2 xor): its substrate is chain+aux
                        #   maintained (both are IN the lm loss), so the anchor is
                        #   redundant, while the XOR-3 COMBINATION is what lm steps
                        #   erode — v5 sawtooth equilibrated at 0.5-0.8 with 1:1:1.
                        #   Task C: "llll" = PURE LM BURST (phase map showed
                        #   interleaving is what makes C's plant unrecoverable:
                        #   pure-lm-then-pure-plant rebuilds to 0.9993 in 600 steps,
                        #   but mixed operation plateaus ~0.65).
    finish_lm_every: int = 5  # finish phase: run 1 lm step every N (1 lm : N-1
                        #   plant). 0 = PURE PLANT finish (Task C: the phase map's
                        #   proven rebuild; LM already recovered by the burst).
    finish_freeze: str = ""  # comma substrings zeroed inside the plant layer
                        #   during FINISH plant steps only. Task C: "in_proj,norm1,
                        #   norm2" — pure-plant rebuild smashed CE +2.1 in 100 steps
                        #   (stale-Adam + attention retuning); freezing QKV/norms
                        #   spares the token attention config while write-rows +
                        #   FFN rebuild the site from EXISTING features.
    steps_reform: int = 0  # OPTIONAL pure-plant REFORM phase between cycle and
                        #   finish: formation (2b) always reaches 1.000 while the
                        #   cycle's equilibrium varies 0.6-0.9 by seed — a short
                        #   pure-xor rebuild bridges the failing seeds before the
                        #   1:4 finish polishes. 0 = off (Task C default; A/B
                        #   candidates for failing seeds). Reform starts with
                        #   FRESH heads (2b's reset trick — trained heads crawl).
    reform_stage2_at: int = -1  # reform step at which the freeze set SWITCHES to
                        #   reform_stage2_freeze (-1 = never switch). B's recipe:
                        #   linear1 free early (fresh-head climb: XOR-3 features
                        #   form fast, ~+0.0008 CE/step), full freeze after the
                        #   climb (rows hold the site, CE flat).
    reform_stage2_freeze: str = ""
    n_features: int = 1  # planted features sharing the plant layer (Task D = 2);
    joint_xor: bool = True  # K>1: train ALL features per plant step (one fwd,
                        # summed losses, write-rows masked to the unit UNION).
                        # Rotation halves each feature's pressure on PRIVATE
                        # units — rho=0 (no shared anchors) equilibrated both
                        # features at 0.57-0.73 despite formation 1.000/1.000.
                        # K=1 is unaffected (guard in plant_one).
                        #   each gets its own unit set, oracle head and gradient
                        #   mask; plant/anchor steps rotate features.
    overlap: float = 0.0  # pairwise unit-set overlap fraction for n_features>1
                        #   (0.0 disjoint .. 1.0 identical) — the entanglement
                        #   sweep axis for the SDG claim.
    device: str = ""  # empty = auto (mps if available)

    def resolved_device(self):
        if self.device:
            return self.device
        return "mps" if torch.backends.mps.is_available() else "cpu"


def task_module(cfg):
    if cfg.task == "A":
        return taskA
    if cfg.task == "B":
        from src.tasks import parity_sequence as taskB
        return taskB
    if cfg.task == "C":
        from src.tasks import crossstream_sequence as taskC
        return taskC
    if cfg.task == "D":
        from src.tasks import twin_sequence as taskD
        return taskD
    if cfg.task == "E":
        from src.tasks import memory_sequence as taskE
        return taskE
    raise NotImplementedError(f"task {cfg.task!r} not implemented yet")


def make_unit_sets(rng, d_model, n_units, n_features, overlap):
    """Planted unit sets for n_features features at ONE layer, pairwise overlap
    fraction `overlap` (share of each later set drawn from set 0; rho=1.0 ->
    identical sets, 0.0 -> disjoint). Returns a list of sorted lists — for
    n_features=1 the single set is element 0 (identical draw to the original
    single-feature code path, so existing seeds reproduce)."""
    first = sorted(int(u) for u in rng.choice(d_model, size=n_units, replace=False))
    sets = [first]
    used = set(first)
    for _ in range(1, n_features):
        n_shared = int(round(overlap * n_units))
        shared = [int(u) for u in rng.choice(first, size=n_shared, replace=False)] \
            if n_shared else []
        rest = [u for u in range(d_model) if u not in used and u not in set(shared)]
        need = n_units - len(shared)
        extra = [int(u) for u in rng.choice(rest, size=need, replace=False)] if need else []
        new_set = sorted(shared + extra)
        sets.append(new_set)
        used |= set(new_set)
    return sets


def train(cfg: TrainConfig) -> dict:
    """Run the full pipeline. Returns model, heads, histories and diagnostics."""
    taskM = task_module(cfg)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = cfg.resolved_device()
    K = max(1, cfg.n_features)
    unit_sets = make_unit_sets(rng, cfg.d_model, cfg.n_units, K, cfg.overlap)
    units = unit_sets[0]  # feature-0 set (single-feature tasks: THE set)
    transition = taskM.make_chain(cfg.seed)  # data truth — shared by train AND eval

    model = TinyTransformer(vocab=taskM.VOCAB, d_model=cfg.d_model,
                            n_layers=cfg.n_layers,
                            aux_outputs=taskM.AUX_K,
                            flag_classes=getattr(taskM, "FLAG_CLASSES", 2),
                            flag_streams=getattr(taskM, "FLAG_STREAMS", 1)).to(device)
    # One oracle head per feature (K=1 -> identical to the original single head).
    heads = [torch.nn.Linear(cfg.n_units, 1).to(device) for _ in range(K)]
    z_head = heads[0]
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    opt_zh = torch.optim.Adam([p for h in heads for p in h.parameters()],
                              lr=cfg.lr_zh)

    def z_target(z_np, fi):
        """[B,T,1] tensor for feature fi (z is [B,T] for K=1, [B,T,K] otherwise)."""
        z3 = z_np if z_np.ndim == 3 else z_np[..., None]
        return torch.from_numpy(z3[:, :, fi:fi + 1]).to(device)

    def aux_target(flags_np, fi):
        """2a target for feature fi: the fi-th aux entry as [B,T,1]
        (K=1 -> aux[0], exactly the original behavior)."""
        return torch.from_numpy(
            taskM.aux_targets(flags_np)[fi][:, :, None]).to(device)

    def anchor_target(flags_np, fi):
        """Anchor target for feature fi: FULL aux stack for K=1 (original
        multi-output anchor semantics), the fi-th entry for K>1."""
        if K == 1:
            return torch.from_numpy(
                np.stack(taskM.aux_targets(flags_np), axis=-1)).to(device)
        return torch.from_numpy(
            taskM.aux_targets(flags_np)[fi][:, :, None]).to(device)

    def aux_tensor(flags_np):
        """[B,T,K] float32 on device: task-defined auxiliary flag-LM targets."""
        return torch.from_numpy(np.stack(taskM.aux_targets(flags_np), axis=-1)).to(device)

    def plant_one(tokens, flags, z_np, fi, freeze=()):
        """Plant step for feature fi; K>1 + joint_xor trains ALL features in
        one step (full pressure per unit — rotation halved private-unit
        pressure). K=1 path is byte-identical to the original single-feature
        step."""
        if K > 1 and cfg.joint_xor:
            z_list = [z_target(z_np, k) for k in range(K)]
            return plant_step_joint(model, heads, opt_z, opt_zh, tokens, flags,
                                    z_list, cfg.plant_layer, unit_sets, freeze)
        z = z_target(z_np, fi)
        return plant_step(model, heads[fi], opt_z, opt_zh, tokens, flags, z,
                          cfg.plant_layer, unit_sets[fi], freeze)

    gen = taskM.make_stream(cfg.steps_lm + cfg.steps_za + cfg.steps_zb
                            + cfg.steps_interleave + 50,
                            cfg.batch, cfg.seq, seed=cfg.seed, trans2=transition)
    t0 = time.time()
    lm_hist, za_hist, zb_hist = [], [], []
    lm_steps_used = cfg.steps_lm

    # ---- Phase 1: LM (+ aux flag-LM)
    for step in range(cfg.steps_lm):
        tokens_np, flags_np, _ = next(gen)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        l_lm = lm_step(model, opt, tokens, flags, aux_tensor(flags_np),
                lam=cfg.lambda_aux)
        lm_hist.append(l_lm)
        if step % 500 == 0:
            print(f"[lm ] step {step:4d}: lm={l_lm:.3f}", flush=True)
        if step >= cfg.lm_warmup and np.mean(lm_hist[-50:]) < cfg.lm_ready:
            lm_steps_used = step + 1
            print(f"[lm ] READY at step {step} (mean50={np.mean(lm_hist[-50:]):.3f})",
                  flush=True)
            break
    lm_at_boundary = float(np.mean(lm_hist[-50:]))

    # ---- Attention diagnostic after phase 1: does block L* attend t-1?
    model.eval()
    with torch.no_grad():
        tokens_np, flags_np, _ = next(gen)
        toks = torch.from_numpy(tokens_np).to(device)
        fls = torch.from_numpy(flags_np).to(device)
        B_, T_ = toks.shape
        h = (model.tok(toks) + model.flag_hidden(fls)
             + model.pos(torch.arange(T_, device=device).unsqueeze(0)))
        causal_d = torch.triu(torch.ones(T_, T_, device=device, dtype=torch.bool), 1)
        attn_diag = {}
        for li in range(cfg.n_layers):
            blk = model.blocks[li]
            x = blk.norm1(h)
            sa = blk.self_attn
            qkv = torch.nn.functional.linear(x, sa.in_proj_weight, sa.in_proj_bias)
            nh = sa.num_heads
            dh = cfg.d_model // nh
            q, k, _v = qkv.chunk(3, dim=-1)
            q = q.view(B_, T_, nh, dh).transpose(1, 2)
            k = k.view(B_, T_, nh, dh).transpose(1, 2)
            sc = (q @ k.transpose(-2, -1) / (dh ** 0.5)).masked_fill(causal_d, float("-inf"))
            a = sc.softmax(-1)
            a_prev = a[:, :, 1:, :-1].diagonal(dim1=-2, dim2=-1)
            a_prev2 = a[:, :, 2:, :-2].diagonal(dim1=-2, dim2=-1)
            a_self = a.diagonal(dim1=-2, dim2=-1)
            attn_diag[f"block{li}"] = {
                "alpha_to_prev": round(float(a_prev.mean()), 4),
                "alpha_to_prev2": round(float(a_prev2.mean()), 4),
                "alpha_to_self": round(float(a_self.mean()), 4),
                "uniform": round(1.0 / T_, 4),
                "per_head_prev": [round(float(x), 4) for x in a_prev.mean(dim=(0, 2))],
            }
            h = blk(h, src_mask=causal_d)
        print("ATTN_DIAG " + str(attn_diag), flush=True)

    # ---- Phase 2a: re-anchor with linear flag_prev target
    gen_z = taskM.make_stream(cfg.steps_za + cfg.steps_zb + cfg.steps_interleave
                              + cfg.steps_finish + 50,
                              cfg.batch_z, cfg.seq, seed=cfg.seed + 1, trans2=transition)
    eval_z = list(taskM.make_stream(3, cfg.batch_z, cfg.seq, seed=cfg.seed + 9999,
                                    trans2=transition))

    def live_probe(phase, fi=0):
        """Site balanced-acc for feature fi on the fixed held-out batch."""
        Xs, ys = [], []
        for t_np, f_np, z_np in eval_z:
            tt = torch.from_numpy(t_np).to(device)
            ff = torch.from_numpy(f_np).to(device)
            with torch.no_grad():
                _, lay = model(tt, ff, return_layers=True)
            Xs.append(lay[cfg.plant_layer][:, :, unit_sets[fi]].reshape(-1, cfg.n_units)
                      .cpu().numpy())
            if phase == "2a":
                tgt = taskM.aux_targets(f_np)[fi]
                ys.append(tgt.reshape(-1))
            else:
                z3 = z_np if z_np.ndim == 3 else z_np[..., None]
                ys.append(z3[:, :, fi].reshape(-1))
        X = np.concatenate(Xs).astype(np.float64)
        yy = np.concatenate(ys).astype(np.float64)
        keep = (np.arange(len(yy)) % cfg.seq) != 0  # drop each batch's position-0 row
        bal, _ = probe_metrics(X[keep], yy[keep])
        return bal

    def sites(phase):
        """All-feature site string for logging (single feature = plain number)."""
        vals = [live_probe(phase, fi) for fi in range(K)]
        return f"{vals[0]:.3f}" if K == 1 else "/".join(f"{v:.3f}" for v in vals)

    opt_z = torch.optim.Adam(model.blocks[cfg.plant_layer].parameters(), lr=cfg.lr_z)
    opt_zh = torch.optim.Adam([p for h in heads for p in h.parameters()],
                              lr=cfg.lr_zh)
    for step in range(cfg.steps_za):
        fi = step % K
        tokens_np, flags_np, _ = next(gen_z)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        # 2a retrains the ORACLE head on feature fi's first auxiliary target
        z_t = aux_target(flags_np, fi)
        l_lm, l_z = plant_step(model, heads[fi], opt_z, opt_zh, tokens, flags, z_t,
                               cfg.plant_layer, unit_sets[fi])
        za_hist.append(l_z)
        if step % cfg.probe_every == 0:
            print(f"[2a ] step {step:5d}: z'={l_z:.3f} live_site={sites('2a')}",
                  flush=True)

    # ---- Phase 2b: XOR target, fresh heads
    for h in heads:
        h.reset_parameters()
    opt_zh = torch.optim.Adam([p for h in heads for p in h.parameters()],
                              lr=cfg.lr_zh)
    for step in range(cfg.steps_zb):
        fi = step % K
        tokens_np, flags_np, z_np = next(gen_z)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        z = z_target(z_np, fi)
        l_lm, l_z = plant_one(tokens, flags, z_np, fi)
        lm_hist.append(l_lm)
        zb_hist.append(l_z)
        if step % cfg.probe_every == 0:
            print(f"[2b ] step {step:5d}: z={l_z:.3f} live_site={sites('2b')}",
                  flush=True)

    # ---- Phase 3: cycle lm:anchor:xor (see module docstring); a/x ops rotate
    #      through features (K=1 degenerates to the original behavior exactly).
    anchors = [torch.nn.Linear(cfg.n_units,
                               taskM.AUX_K if K == 1 else 1).to(device)
               for _ in range(K)]
    opt_za = torch.optim.Adam([p for a in anchors for p in a.parameters()],
                              lr=cfg.lr_zh)
    feat_counter = 0
    print(f"[it ] starting interleave (cycle={cfg.cycle!r}, K={K})", flush=True)
    snaps = []
    for step in range(cfg.steps_interleave):
        if cfg.snapshot_every and step % cfg.snapshot_every == 0:
            snaps.append((step, {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}))
        m = cfg.cycle[step % len(cfg.cycle)]
        if m == "l":
            tokens_np, flags_np, _ = next(gen)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            l_lm = lm_step(model, opt, tokens, flags, aux_tensor(flags_np),
                lam=cfg.lambda_aux)
            lm_hist.append(l_lm)
        elif m == "a":
            fi = feat_counter % K
            feat_counter += 1
            tokens_np, flags_np, _ = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            anchor_tgt = anchor_target(flags_np, fi)
            l_lm, _l_a = anchor_step(model, anchors[fi], opt_z, opt_za, tokens,
                                     flags, anchor_tgt, cfg.plant_layer,
                                     unit_sets[fi])
            lm_hist.append(l_lm)
        else:
            fi = feat_counter % K
            feat_counter += 1
            tokens_np, flags_np, z_np = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            z = z_target(z_np, fi)
            l_lm, l_z = plant_one(tokens, flags, z_np, fi)
            lm_hist.append(l_lm)
            zb_hist.append(l_z)
        if step % 300 == 0:
            print(f"[it ] step {step:5d}: lm={l_lm:.3f} xor_site={sites('2b')}",
                  flush=True)

    # ---- Phase 3a: OPTIONAL pure-plant REFORM (see TrainConfig.steps_reform)
    active_freeze = tuple(f for f in cfg.finish_freeze.split(",") if f)
    if cfg.steps_reform > 0:
        _rfreeze = active_freeze
        # Fresh heads = 2b's reset trick: a trained head has tiny BCE gradients
        # near convergence, so the rebuild crawls (1500 steps -> 0.90, burning
        # the CE budget at +0.0003/step). A random head starts with LARGE
        # gradients and flies like 2b did (1.000 in ~500 steps) — fewer pure
        # steps spent = CE kept under the gate.
        for h in heads:
            h.reset_parameters()
        opt_zh = torch.optim.Adam([p for h in heads for p in h.parameters()],
                                  lr=cfg.lr_zh)
        print(f"[rfm ] starting reform ({cfg.steps_reform} pure-plant steps, "
              f"fresh heads, freeze={_rfreeze or 'none'}, "
              f"stage2@{cfg.reform_stage2_at})",
              flush=True)
        for step in range(cfg.steps_reform):
            fi = feat_counter % K
            feat_counter += 1
            if cfg.reform_stage2_at >= 0 and step >= cfg.reform_stage2_at \
                    and cfg.reform_stage2_freeze and active_freeze != tuple(
                        f for f in cfg.reform_stage2_freeze.split(",") if f):
                # STICKY: the switch also governs the finish phase (print once).
                active_freeze = tuple(f for f in
                                      cfg.reform_stage2_freeze.split(",") if f)
                print(f"[rfm ] step {step:5d}: stage2 freeze -> {active_freeze}",
                      flush=True)
            tokens_np, flags_np, z_np = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            z = z_target(z_np, fi)
            l_lm, l_z = plant_one(tokens, flags, z_np, fi, freeze=active_freeze)
            lm_hist.append(l_lm)
            zb_hist.append(l_z)
            if step % 250 == 0:
                print(f"[rfm ] step {step:5d}: lm={l_lm:.3f} xor_site={sites('2b')}",
                      flush=True)

    # ---- Phase 3b: polish — lm step every finish_lm_every (0 = pure plant)
    print(f"[it ] starting finish (lm every {cfg.finish_lm_every}, "
          f"0=pure plant)", flush=True)
    for step in range(cfg.steps_finish):
        if cfg.finish_lm_every > 0 and step % cfg.finish_lm_every == 0:
            tokens_np, flags_np, _ = next(gen)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            l_lm = lm_step(model, opt, tokens, flags, aux_tensor(flags_np),
                lam=cfg.lambda_aux)
            lm_hist.append(l_lm)
        else:
            fi = feat_counter % K
            feat_counter += 1
            tokens_np, flags_np, z_np = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            z = z_target(z_np, fi)
            l_lm, l_z = plant_one(tokens, flags, z_np, fi, freeze=active_freeze)
            lm_hist.append(l_lm)
            zb_hist.append(l_z)
        if step % 100 == 0:
            print(f"[fin] step {step:5d}: lm={l_lm:.3f} xor_site={sites('2b')}",
                  flush=True)

    train_s = time.time() - t0
    print(f"phases: lm={lm_steps_used} 2a={len(za_hist)} 2b={len(zb_hist)} | "
          f"lm@boundary={lm_at_boundary:.3f} lm_final={np.mean(lm_hist[-20:]):.3f} | "
          f"z2a_final={np.mean(za_hist[-20:]) if za_hist else float('nan'):.3f} "
          f"z2b_final={np.mean(zb_hist[-20:]) if zb_hist else float('nan'):.3f} "
          f"time={train_s:.0f}s", flush=True)

    return {
        "snapshots": snaps,
        "model": model,
        "z_head": z_head,
        "z_heads": heads,
        "device": device,
        "units": units if K == 1 else unit_sets,
        "unit_sets": unit_sets,
        "transition": transition,
        "lm_hist": lm_hist,
        "za_hist": za_hist,
        "zb_hist": zb_hist,
        "lm_steps_used": lm_steps_used,
        "lm_at_boundary": lm_at_boundary,
        "attn_diag": attn_diag,
        "train_seconds": train_s,
        "config": asdict(cfg),
    }
