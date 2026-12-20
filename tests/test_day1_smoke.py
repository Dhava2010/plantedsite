"""Day-1 smoke: gradient routing must plant z at (L*, S*) with fidelity >= 0.90.

z = flag_t XOR flag_{t-1} over iid input flags — no token_t shortcut exists, so
passing the gate PROVES cross-position retrieval at the site. Layer0 (no
attention, flags independent of the chain) must sit at chance (~0.5): that
site-vs-nonsite separation is the benchmark's founding phenomenon.

Run: /usr/bin/python3 tests/test_day1_smoke.py
Writes results/day1_smoke.json and the first oracle: results/oracles/taskA_seed0.json

Probe = ridge regression (lam=1e-3, numerically safe); gate metric = BALANCED
accuracy (z is ~50/55 — plain accuracy would flatter the probe).
"""
import sys
import pathlib
import json
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.tasks import feature_sequence as taskA
from src.plant.model import TinyTransformer
from src.plant.routing import lm_step, plant_step, anchor_step

SEED = 0
PLANT_LAYER = 1
N_UNITS = 8
D_MODEL = 64
N_LAYERS = 3
STEPS_LM = 6000      # phase 1: LM learns the pair chain -> attention retrieves t-1
STEPS_ZA = 3000      # phase 2a curriculum: target flag_{t-1} (correlated -> nonzero
                     #   retrieval gradient; escapes the XOR stationary point)
STEPS_ZB = 7000      # phase 2b: target XOR (bits now present at site; ReLU hidden
                     #   units break the symmetry like classic MLP-XOR)
STEPS_INTERLEAVE = 3000  # phase 3: three-way cycle lm:anchor:xor = 1:1:1.
                     #   lm erodes flag-carrying (flags are LM noise); the ANCHOR
                     #   head (linear flag_prev target) has a gradient that never
                     #   vanishes even at sigma=0.5, so it restores retrieval that
                     #   the XOR head (zero-correlation deadlock) cannot rebuild
                     #   once lost; XOR steps then re-combine. Separate heads so
                     #   the two targets never oscillate in one head.
STEPS_FINISH = 500    # phase 3b: pure-XOR polish (no lm steps; buys site with LM headroom)
BATCH_Z = 128        # phase-2 batch: SNR of the plant gradient scales with batch
PROBE_EVERY = 500    # live site-probe cadence during phase 2
LM_READY = 1.3       # phase-1 exit: recent mean CE below this (floor ~0.8)
LM_CE_GATE = 2.0     # final gate: LM must retain substantial learned structure
LM_WARMUP = 500      # never exit before this many LM steps
BATCH = 32
SEQ = 32
LR = 3e-4
LR_Z = 1e-3          # phase-2 Adam on block L* (signal component is ~0.3 of a
                     #   noisy gradient — bigger steps, see consistency probe)
LR_ZH = 1e-3
FIDELITY_GATE = 0.90
RIDGE = 1e-3

# macOS Accelerate BLAS emits spurious fp warnings on plain finite GEMMs; we
# assert finiteness explicitly instead of trusting the warnings.
np.seterr(over="ignore", divide="ignore", invalid="ignore")


def ridge_fit(X, y, lam=RIDGE):
    if not np.isfinite(X).all():
        raise FloatingPointError(f"non-finite activations: {int((~np.isfinite(X)).sum())} entries")
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    n = len(Xb) // 2
    A = Xb[:n].T @ Xb[:n] + lam * np.eye(Xb.shape[1])
    w = np.linalg.solve(A, Xb[:n].T @ y[:n])
    if not np.isfinite(w).all():
        raise FloatingPointError("non-finite probe weights")
    return w, Xb


def probe_metrics(X, y, lam=RIDGE):
    """Returns (balanced_accuracy, raw_accuracy) on the held-out half."""
    w, Xb = ridge_fit(X, y, lam)
    pred = (Xb[len(Xb) // 2:] @ w) > 0.5
    yt = y[len(Xb) // 2:] > 0.5
    pos, neg = yt.sum(), (~yt).sum()
    tpr = (pred & yt).sum() / max(pos, 1)
    tnr = ((~pred) & (~yt)).sum() / max(neg, 1)
    return float((tpr + tnr) / 2), float((pred == yt).mean())


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    units = sorted(int(u) for u in rng.choice(D_MODEL, size=N_UNITS, replace=False))
    transition = taskA.make_chain(SEED)  # data truth — shared by train AND eval

    model = TinyTransformer(vocab=taskA.VOCAB, d_model=D_MODEL, n_layers=N_LAYERS).to(device)
    z_head = torch.nn.Linear(N_UNITS, 1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=LR_ZH)

    gen = taskA.make_stream(STEPS_LM + STEPS_ZA + STEPS_ZB + STEPS_INTERLEAVE + 50,
                            BATCH, SEQ, seed=SEED, trans2=transition)
    t0 = time.time()
    lm_hist, z_hist = [], []
    lm_steps_used = STEPS_LM
    for step in range(STEPS_LM):
        tokens_np, flags_np, z_np = next(gen)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        l_lm = lm_step(model, opt, tokens, flags)
        lm_hist.append(l_lm)
        if step % 500 == 0:
            print(f"[lm ] step {step:4d}: lm={l_lm:.3f}")
        if step >= LM_WARMUP and np.mean(lm_hist[-50:]) < LM_READY:
            lm_steps_used = step + 1
            print(f"[lm ] READY at step {step} (mean50={np.mean(lm_hist[-50:]):.3f})")
            break
    lm_at_boundary = float(np.mean(lm_hist[-50:]))

    # ---- Attention diagnostic after phase 1: does block L* actually attend t-1?
    model.eval()
    with torch.no_grad():
        tokens_np, flags_np, _ = next(gen)
        toks = torch.from_numpy(tokens_np).to(device)
        fls = torch.from_numpy(flags_np).to(device)
        B_, T_ = toks.shape
        h = (model.tok(toks) + model.flag(fls)
             + model.pos(torch.arange(T_, device=device).unsqueeze(0)))
        causal_d = torch.triu(torch.ones(T_, T_, device=device, dtype=torch.bool), 1)
        attn_diag = {}
        for li in range(N_LAYERS):
            blk = model.blocks[li]
            x = blk.norm1(h)
            sa = blk.self_attn
            qkv = torch.nn.functional.linear(x, sa.in_proj_weight, sa.in_proj_bias)
            nh = blk.self_attn.num_heads
            dh = model.d_model // nh
            q, k, _v = qkv.chunk(3, dim=-1)
            q = q.view(B_, T_, nh, dh).transpose(1, 2)
            k = k.view(B_, T_, nh, dh).transpose(1, 2)
            sc = (q @ k.transpose(-2, -1) / (dh ** 0.5)).masked_fill(causal_d, float("-inf"))
            a = sc.softmax(-1)
            a_prev = a[:, :, 1:, :-1].diagonal(dim1=-2, dim2=-1)
            a_self = a.diagonal(dim1=-2, dim2=-1)
            attn_diag[f"block{li}"] = {
                "alpha_to_prev": round(float(a_prev.mean()), 4),
                "alpha_to_self": round(float(a_self.mean()), 4),
                "uniform": round(1.0 / T_, 4),
                "per_head_prev": [round(float(x), 4) for x in a_prev.mean(dim=(0, 2))],
            }
            h = blk(h, src_mask=causal_d)
        print("ATTN_DIAG " + json.dumps(attn_diag))

    # ---- Phase 2a: curriculum target flag_{t-1} (linear, correlated -> the
    # retrieval gradient is nonzero and attention learns to carry the flag).
    gen_z = taskA.make_stream(STEPS_ZA + STEPS_ZB + STEPS_INTERLEAVE + 50, BATCH_Z, SEQ,
                              seed=SEED + 1, trans2=transition)
    eval_z = taskA.make_stream(3, BATCH_Z, SEQ, seed=SEED + 9999, trans2=transition)
    eval_z_batches = list(eval_z)

    def live_probe(phase):
        """Site balanced-acc on the fixed held-out batch (phase target)."""
        Xs, ys = [], []
        for t_np, f_np, z_np in eval_z_batches:
            tt = torch.from_numpy(t_np).to(device)
            ff = torch.from_numpy(f_np).to(device)
            with torch.no_grad():
                _, lay = model(tt, ff, return_layers=True)
            Xs.append(lay[PLANT_LAYER][:, :, units].reshape(-1, N_UNITS).cpu().numpy())
            if phase == "2a":
                tgt = np.zeros((BATCH_Z, SEQ), dtype=np.float32)
                tgt[:, 1:] = f_np[:, :-1]
                ys.append(tgt.reshape(-1))
            else:
                ys.append(z_np.reshape(-1))
        X = np.concatenate(Xs).astype(np.float64)
        yy = np.concatenate(ys).astype(np.float64)
        keep = (np.arange(len(yy)) % SEQ) != 0  # drop each batch's position-0 row
        bal, _ = probe_metrics(X[keep], yy[keep])
        return bal

    opt_z = torch.optim.Adam(model.blocks[PLANT_LAYER].parameters(), lr=LR_Z)
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=LR_ZH)
    za_hist = []
    for step in range(STEPS_ZA):
        tokens_np, flags_np, _ = next(gen_z)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        zp = np.zeros((BATCH_Z, SEQ), dtype=np.float32)
        zp[:, 1:] = flags_np[:, :-1]
        z_t = torch.from_numpy(zp).to(device)
        l_lm, l_z = plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z_t,
                               PLANT_LAYER, units)
        za_hist.append(l_z)
        if step % PROBE_EVERY == 0:
            print(f"[2a ] step {step:5d}: z'={l_z:.3f} live_site={live_probe('2a'):.3f}",
                  flush=True)

    # ---- Phase 2b: switch to the real target (XOR). Fresh head + optimizer so
    # no stale flag_prev predictions linger; block1 keeps its retrieval machinery.
    z_head.reset_parameters()
    opt_zh = torch.optim.Adam(z_head.parameters(), lr=LR_ZH)
    zb_hist = []
    for step in range(STEPS_ZB):
        tokens_np, flags_np, z_np = next(gen_z)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        z = torch.from_numpy(z_np).to(device)
        l_lm, l_z = plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z,
                               PLANT_LAYER, units)
        lm_hist.append(l_lm)
        zb_hist.append(l_z)
        if step % PROBE_EVERY == 0:
            print(f"[2b ] step {step:5d}: z={l_z:.3f} live_site={live_probe('2b'):.3f}",
                  flush=True)

    # ---- Phase 3: three-way cycle lm:anchor:xor (see constants for rationale).
    z_anchor = torch.nn.Linear(N_UNITS, 1).to(device)
    opt_za = torch.optim.Adam(z_anchor.parameters(), lr=LR_ZH)
    print("[it ] starting interleave (lm:anchor:xor = 1:1:1)", flush=True)
    for step in range(STEPS_INTERLEAVE):
        m = step % 3
        if m == 0:
            tokens_np, flags_np, _ = next(gen)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            l_lm = lm_step(model, opt, tokens, flags)
            lm_hist.append(l_lm)
        elif m == 1:
            # anchor: linear flag_prev target through its own head
            tokens_np, flags_np, _ = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            zp = np.zeros((BATCH_Z, SEQ), dtype=np.float32)
            zp[:, 1:] = flags_np[:, :-1]
            z_t = torch.from_numpy(zp).to(device)
            l_lm, l_a = anchor_step(model, z_anchor, opt_z, opt_za, tokens, flags, z_t,
                                    PLANT_LAYER, units)
            lm_hist.append(l_lm)
        else:
            tokens_np, flags_np, z_np = next(gen_z)
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            z = torch.from_numpy(z_np).to(device)
            l_lm, l_z = plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z,
                                   PLANT_LAYER, units)
            lm_hist.append(l_lm)
            zb_hist.append(l_z)
        if step % 300 == 0:
            print(f"[it ] step {step:5d}: lm={l_lm:.3f} "
                  f"xor_site={live_probe('2b'):.3f}", flush=True)

    # ---- Phase 3b: pure-XOR polish (no lm steps — site gains, small LM drift).
    print("[it ] starting XOR finish", flush=True)
    for step in range(STEPS_FINISH):
        tokens_np, flags_np, z_np = next(gen_z)
        tokens = torch.from_numpy(tokens_np).to(device)
        flags = torch.from_numpy(flags_np).to(device)
        z = torch.from_numpy(z_np).to(device)
        l_lm, l_z = plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z,
                               PLANT_LAYER, units)
        lm_hist.append(l_lm)
        zb_hist.append(l_z)
        if step % 250 == 0:
            print(f"[fin] step {step:5d}: lm={l_lm:.3f} xor_site={live_probe('2b'):.3f}",
                  flush=True)
    train_s = time.time() - t0
    lm_at_final = float(np.mean(lm_hist[-20:]))
    print(f"phases: lm={lm_steps_used} 2a={len(za_hist)} 2b={len(zb_hist)} | "
          f"lm@boundary={lm_at_boundary:.3f} lm_final={lm_at_final:.3f} | "
          f"z2a_final={np.mean(za_hist[-20:]):.3f} z2b_final={np.mean(zb_hist[-20:]):.3f} "
          f"time={train_s:.0f}s")
    z_hist = zb_hist  # gate/logging uses the XOR phase

    # ---- held-out evaluation: FRESH token draws, SAME transition (oracle truth)
    model.eval()
    z_head.eval()
    eval_gen = taskA.make_stream(10, BATCH, SEQ, seed=SEED + 9999, trans2=transition)
    per_layer_X, y_list, flag_list, flag_prev_all = [], [], [], []
    with torch.no_grad():
        for tokens_np, flags_np, z_np in eval_gen:
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            _, layers = model(tokens, flags, return_layers=True)
            for li in range(N_LAYERS):
                if len(per_layer_X) <= li:
                    per_layer_X.append([])
                per_layer_X[li].append(layers[li][:, 1:, :].reshape(-1, D_MODEL).cpu().numpy())
            y_list.append(z_np[:, 1:].reshape(-1))
            flag_list.append(flags_np[:, 1:].reshape(-1))
            flag_prev_all.append(flags_np[:, :-1].reshape(-1))
    y = np.concatenate(y_list).astype(np.float64)
    y_flag_t = np.concatenate(flag_list).astype(np.float64)
    y_flag_prev = np.concatenate(flag_prev_all).astype(np.float64)

    leakage, direction_cos, act_stats, flag_probes = {}, {}, {}, {}
    planted_dir = np.zeros(D_MODEL)
    with torch.no_grad():
        planted_dir[units] = z_head.weight.squeeze(0).cpu().numpy()
    probe_ws = []
    for li in range(N_LAYERS):
        X = np.concatenate(per_layer_X[li]).astype(np.float64)
        act_stats[f"layer{li}"] = {
            "max_abs": round(float(np.abs(X).max()), 3),
            "n_nonfinite": int((~np.isfinite(X)).sum()),
        }
        bal, raw = probe_metrics(X, y)
        bal_ft, _ = probe_metrics(X, y_flag_t)
        bal_fp, _ = probe_metrics(X, y_flag_prev)
        flag_probes[f"layer{li}"] = {"flag_t": round(bal_ft, 4), "flag_prev": round(bal_fp, 4)}
        leakage[f"layer{li}"] = {"balanced_acc": round(bal, 4), "raw_acc": round(raw, 4)}
        w, _ = ridge_fit(X, y)
        wd = w[:D_MODEL]
        probe_ws.append(wd)
        n = np.linalg.norm(wd) * np.linalg.norm(planted_dir)
        direction_cos[f"layer{li}"] = round(float(wd @ planted_dir / n), 4) if n > 0 else 0.0

    X_site = np.concatenate(per_layer_X[PLANT_LAYER]).astype(np.float64)[:, units]
    site_bal, site_raw = probe_metrics(X_site, y)

    lm_first = float(np.mean(lm_hist[:20]))
    lm_last = float(np.mean(lm_hist[-20:]))
    z_last = float(np.mean(z_hist[-20:])) if z_hist else float("nan")
    layer0_bal = leakage["layer0"]["balanced_acc"]
    passed = (
        site_bal >= FIDELITY_GATE
        and layer0_bal <= 0.75          # non-site layer must be near chance
        and lm_last < lm_first
        and lm_last <= LM_CE_GATE        # LM must retain learned structure
    )

    report = {
        "device": device,
        "seed": SEED,
        "plant_layer": PLANT_LAYER,
        "units": units,
        "train_seconds": round(train_s, 1),
        "lm_phase_steps": lm_steps_used,
        "lm_ce_at_boundary": round(lm_at_boundary, 3),
        "attn_diag_after_phase1": attn_diag,
        "z2a_final": round(float(np.mean(za_hist[-20:])), 4),
        "lm_loss_first20": round(lm_first, 3),
        "lm_loss_last20": round(lm_last, 3),
        "z_loss_last20": round(z_last, 4),
        "site_probe": {"balanced_acc": round(site_bal, 4), "raw_acc": round(site_raw, 4)},
        "activation_stats": act_stats,
        "flag_probes_per_layer": flag_probes,
        "leakage_probes_per_layer": leakage,
        "direction_cosine_per_layer": direction_cos,
        "z_base_rate": round(float(y.mean()), 4),
        "gate": "PASS" if passed else "FAIL",
        "gate_rule": (f"site balanced_acc >= {FIDELITY_GATE} AND layer0 balanced_acc <= 0.75 "
                      f"(non-site at chance) AND lm loss decreasing AND lm_final <= {LM_CE_GATE}"),
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    (out / "day1_smoke.json").write_text(json.dumps(report, indent=2))
    oracle = taskA.oracle_metadata(SEED)
    oracle.update({
        "model": {"d_model": D_MODEL, "n_layers": N_LAYERS, "plant_layer": PLANT_LAYER},
        "planted_units": units,
        "site_fidelity_balanced_acc": round(site_bal, 4),
        "leakage_probes": leakage,
    })
    (out / "oracles").mkdir(exist_ok=True)
    (out / "oracles" / "taskA_seed0.json").write_text(json.dumps(oracle, indent=2))
    torch.save({"model": model.state_dict(), "z_head": z_head.state_dict(),
                "config": {"plant_layer": PLANT_LAYER, "units": units, "seed": SEED}},
               out / "day1_model.pt")
    print(json.dumps(report, indent=2))
    print("RESULT:", report["gate"])
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
