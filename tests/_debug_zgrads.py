"""Gradient autopsy: load the phase-1 checkpoint, run one 2a-style z backward,
print exactly where the gradient goes (before masking) and whether the head
output actually varies. No training — pure measurement."""
import sys
import pathlib
import json

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.tasks import feature_sequence as taskA
from src.plant.model import TinyTransformer

SEED, PLANT_LAYER, N_UNITS, D_MODEL, N_LAYERS = 0, 1, 8, 64, 3
BATCH, SEQ = 32, 32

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
tokens_np, flags_np, _ = next(taskA.make_stream(1, BATCH, SEQ, seed=7, trans2=trans2))
tokens = torch.from_numpy(tokens_np).to(device)
flags = torch.from_numpy(flags_np).to(device)
# target = flag_{t-1} (phase 2a)
zp = np.zeros((BATCH, SEQ), dtype=np.float32)
zp[:, 1:] = flags_np[:, :-1]
target = torch.from_numpy(zp).to(device)

for p in model.parameters():
    p.grad = None
z_head.zero_grad()

_, layers = model(tokens, flags, return_layers=True)
h_site = layers[PLANT_LAYER][:, :, units]
logits = z_head(h_site).squeeze(-1)
sigma = torch.sigmoid(logits[:, 1:])
l_z = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 1:], target[:, 1:])
l_z.backward()

report = {
    "z_loss": round(float(l_z), 4),
    "sigma_mean": round(float(sigma.mean()), 4),
    "sigma_std": round(float(sigma.std()), 4),
    "z_head_w_norm": round(float(z_head.weight.norm()), 4),
    "z_head_grad_norm": round(float(z_head.weight.grad.norm()), 5),
    "h_site_std": round(float(h_site.std()), 4),
    "block_grads_before_mask": {},
    "below_block_grads": {},
}
for name, p in model.named_parameters():
    if p.grad is None:
        continue
    n = float(p.grad.norm())
    if name.startswith("blocks.1"):
        report["block_grads_before_mask"][name.replace("blocks.1.", "")] = round(n, 6)
    elif name.startswith(("blocks.0", "blocks.2", "tok", "pos", "flag", "lm_head", "final")):
        report["below_block_grads"][name.split(".")[0] + ("." + name.split(".")[1]
                                      if name.startswith("blocks") else "")] = \
            report["below_block_grads"].get(name.split(".")[0] + ("." + name.split(".")[1]
                                      if name.startswith("blocks") else ""), 0.0) + n

print(json.dumps(report, indent=2))
