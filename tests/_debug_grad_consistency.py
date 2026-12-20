"""Are the 2a gradients consistent signal or noise? 20 batches, no optimizer:
flatten one attention param and one FFN param per step, report consecutive-step
and signal-vs-noise cosine structure."""
import sys
import pathlib
import json

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.tasks import feature_sequence as taskA
from src.plant.model import TinyTransformer

SEED, PLANT_LAYER, N_UNITS, D_MODEL, N_LAYERS = 0, 1, 8, 64, 3
BATCH, SEQ, STEPS = 32, 32, 20

ckpt = torch.load(pathlib.Path(__file__).resolve().parents[1] / "results" / "day1_model.pt",
                  map_location="cpu")
model = TinyTransformer(vocab=taskA.VOCAB, d_model=D_MODEL, n_layers=N_LAYERS)
model.load_state_dict(ckpt["model"])
z_head = torch.nn.Linear(N_UNITS, 1)
z_head.load_state_dict(ckpt["z_head"])
units = ckpt["config"]["units"]
device = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(device).eval()
z_head.to(device).eval()

trans2 = taskA.make_chain(SEED)
stream = taskA.make_stream(STEPS, BATCH, SEQ, seed=11, trans2=trans2)

targets = ["self_attn.in_proj_weight", "self_attn.out_proj.weight",
           "linear1.weight", "linear2.weight"]
grads = {t: [] for t in targets}

for step in range(STEPS):
    tokens_np, flags_np, _ = next(stream)
    tokens = torch.from_numpy(tokens_np).to(device)
    flags = torch.from_numpy(flags_np).to(device)
    zp = np.zeros((BATCH, SEQ), dtype=np.float32)
    zp[:, 1:] = flags_np[:, :-1]
    target = torch.from_numpy(zp).to(device)

    for p in model.parameters():
        p.grad = None
    z_head.zero_grad()
    _, layers = model(tokens, flags, return_layers=True)
    logits = z_head(layers[PLANT_LAYER][:, :, units]).squeeze(-1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 1:], target[:, 1:])
    loss.backward()
    for t in targets:
        g = dict(model.blocks[PLANT_LAYER].named_parameters())[t].grad
        grads[t].append(g.flatten().clone().float().cpu())

def cos(a, b):
    return float(a @ b / (a.norm() * b.norm() + 1e-12))

report = {}
for t in targets:
    gs = grads[t]
    consec = [cos(gs[i], gs[i + 1]) for i in range(len(gs) - 1)]
    mean_g = torch.stack(gs).mean(0)
    vs_mean = [cos(g, mean_g) for g in gs]
    report[t] = {
        "grad_norm_mean": round(float(torch.stack([g.norm() for g in gs]).mean()), 5),
        "consec_cos_mean": round(float(np.mean(consec)), 4),
        "vs_mean_cos_mean": round(float(np.mean(vs_mean)), 4),
        "signal_ratio": round(float(np.mean(vs_mean) / (abs(np.mean(consec)) + 1e-9)), 3),
    }
print(json.dumps(report, indent=2))
