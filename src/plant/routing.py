"""Gradient-routing planting: the z-loss may only touch (layer L*, units S*).

Two clean phases (learned 2026-12-20: joint training drowns the plant, and
"z-only" must mean NO LM gradient in the graph at all):

Phase 1 (lm_step): ordinary LM training of the whole model. The second-order
chain forces attention to retrieve t-1; note V learns to suppress flag content
(flags are LM noise) — that is fine, phase 2 un-learns it.

Phase 2 (plant_step): z-only updates on a FRESH Adam that owns ONLY block L*
parameters + the z-head (other params are never stepped — no stale-momentum
drift, no LM interference). Before stepping, mask_z_grads enforces the site:
within block L*, the two write paths to the residual stream (attn out_proj,
FFN down-proj "linear2") keep only output-channels in S*; every other L* param
(QKV, norms, FFN up) keeps the full z-gradient so the module has full internal
capacity to COMPUTE the planted feature.

Net effect: z is computed at L* with full capacity but written ONLY into S*
channels — the architectural definition of the oracle site (ablate S* at L*
and z vanishes; layers below carry none: XOR has zero linear correlation with
its inputs, so sub-site linear probes sit at chance even when both bits exist).
"""
import torch

EMBED_PREFIXES = ("tok.", "pos.", "flag_emb.")
LM_ONLY = ("lm_head.", "final_norm.", "aux_head.")
LAMBDA_AUX = 1.0  # weight of the flag-LM auxiliary loss in lm_step
WRITE_PATHS = ("out_proj", "linear2")  # the block's only additions to the residual


def _packed_keep(g, units, d):
    """Boolean row-mask over g's first dim: units kept; repeated across packed QKV."""
    keep = torch.zeros(d, dtype=torch.bool, device=g.device)
    keep[units] = True
    if g.shape[0] == 3 * d:
        keep = keep.repeat(3)
    return keep


def _mask_vector(g, units, d):
    keep = _packed_keep(g, units, d)
    if keep.shape[0] == g.shape[0]:
        g[~keep] = 0
    # else (e.g. FFN up-proj bias): gradient is already restricted downstream — leave


def _mask_matrix_rows(g, units, d):
    if g.shape[0] not in (d, 3 * d):
        return  # e.g. FFN up-proj [d_ff, d]: its grad derives from the masked down-proj path
    keep = _packed_keep(g, units, d)
    g[~keep] = 0


def mask_z_grads(model, plant_layer, units, freeze=()):
    """Restrict z-gradients at the plant layer. `freeze` = name-substrings whose
    grads are zeroed ENTIRELY even inside the plant layer (e.g. finish-phase
    attention freezing: "in_proj","norm1","norm2" — spares the token attention
    configuration while write-rows + FFN internals rebuild the site)."""
    d = model.d_model
    units = torch.as_tensor(units, dtype=torch.long, device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if name.startswith(EMBED_PREFIXES):
            p.grad.zero_()
        elif name.startswith(LM_ONLY):
            continue  # z-loss never reaches these anyway
        elif name.startswith("blocks."):
            li = int(name.split(".")[1])
            if li != plant_layer:
                p.grad.zero_()
            elif any(f in name for f in freeze):
                p.grad.zero_()
            elif any(w in name for w in WRITE_PATHS):
                # designated module's only write paths: restrict output channels to S*
                g = p.grad
                if g.dim() == 2:
                    _mask_matrix_rows(g, units, d)
                elif g.dim() == 1:
                    _mask_vector(g, units, d)
            # else: internal computation (QKV, norms, FFN up) keeps full z-gradient
        # anything else (the z-head) keeps its gradients


def lm_step(model, opt, tokens, flags, aux_tgt, lam=LAMBDA_AUX):
    """Phase 1 / interleave: token CE + auxiliary flag-LM loss (predict flag_{t-k}
    at the final layer, K task-defined outputs). The aux term makes flag-carrying
    part of the base task so LM gradients reward the plant's retrieval substrate
    instead of suppressing it. Loss is K-scaled so per-target weight matches the
    K=1 case. Returns the TOKEN CE as float (floor ~0.8; comparable across phases).
    aux_tgt: float tensor [B, T, K] on device."""
    opt.zero_grad()
    logits, aux = model(tokens, flags, return_aux=True)
    from src.plant.model import lm_loss as _ce
    l_tok = _ce(logits, tokens)
    l_aux = aux.shape[-1] * torch.nn.functional.binary_cross_entropy_with_logits(
        aux[:, 1:], aux_tgt[:, 1:]
    )
    loss = l_tok + lam * l_aux
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(l_tok.detach())


def plant_step(model, z_head, opt_z, opt_zh, tokens, flags, z_targets, plant_layer,
               units, freeze=()):
    """Phase 2: z-only update on block L* + z-head (fresh Adam, no LM in graph).
    Returns (lm_ce_logged, z_loss) as floats — LM is logged, never optimized.
    `freeze`: name-substrings zeroed even inside L* (see mask_z_grads)."""
    return _z_step(model, z_head, opt_z, opt_zh, tokens, flags, z_targets,
                   plant_layer, units, freeze)


def plant_step_joint(model, heads, opt_z, opt_zh, tokens, flags, z_list,
                     plant_layer, units_list, freeze=()):
    """K>1 JOINT plant step: one forward, per-feature heads on their own unit
    slices, summed z-loss, ONE backward, write-rows masked to the UNION of the
    sites. Rotation halved each feature's pressure on its PRIVATE units (the
    rho=0 failure: both features equilibrated 0.57-0.73 while formation was
    1.000/1.000); joint steps give every unit full K=1-level pressure. Each
    loss's gradient only reaches its own site's rows anyway (heads read their
    own slices), so no cross-contamination. Returns (lm_logged, z_total)."""
    opt_z.zero_grad()
    opt_zh.zero_grad()
    for p in model.parameters():
        p.grad = None

    logits, layers = model(tokens, flags, return_layers=True)
    from src.plant.model import lm_loss as _ce
    l_lm = _ce(logits, tokens)
    h = layers[plant_layer]
    total = None
    for head, zt, u in zip(heads, z_list, units_list):
        z_logits = head(h[:, :, u])
        l_f = torch.nn.functional.binary_cross_entropy_with_logits(
            z_logits[:, 1:], zt[:, 1:])
        total = l_f if total is None else total + l_f
    total.backward()
    union = sorted(set().union(*[set(int(x) for x in u) for u in units_list]))
    mask_z_grads(model, plant_layer, union, freeze)
    torch.nn.utils.clip_grad_norm_(list(opt_z.param_groups[0]["params"]), 1.0)
    opt_z.step()
    opt_zh.step()
    return float(l_lm.detach()), float(total.detach())


def anchor_step(model, z_anchor, opt_z, opt_za, tokens, flags, z_targets, plant_layer, units):
    """Interleave: same z-only mechanics but through the separate ANCHOR head
    (linear flag_prev target) — its gradient never vanishes, so it restores
    retrieval the XOR head cannot rebuild once lost."""
    return _z_step(model, z_anchor, opt_z, opt_za, tokens, flags, z_targets,
                   plant_layer, units)


def _z_step(model, head, opt_z, opt_h, tokens, flags, z_targets, plant_layer, units,
            freeze=()):
    opt_z.zero_grad()
    opt_h.zero_grad()
    for p in model.parameters():
        p.grad = None

    logits, layers = model(tokens, flags, return_layers=True)
    from src.plant.model import lm_loss as _ce
    l_lm = _ce(logits, tokens)  # logging only — no backward on this graph branch

    z_logits = head(layers[plant_layer][:, :, units])  # [B, T, K]
    l_z = torch.nn.functional.binary_cross_entropy_with_logits(
        z_logits[:, 1:], z_targets[:, 1:]
    )
    l_z.backward()
    mask_z_grads(model, plant_layer, units, freeze)

    torch.nn.utils.clip_grad_norm_(list(opt_z.param_groups[0]["params"]), 1.0)
    opt_z.step()
    opt_h.step()
    return float(l_lm.detach()), float(l_z.detach())
