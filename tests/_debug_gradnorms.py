"""Debug: verify z-gradient wiring per block before/after masking (one step)."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.tasks import feature_sequence as taskA
from src.plant.model import TinyTransformer
from src.plant.routing import planting_step, mask_z_grads, Z_WEIGHT

SEED, PLANT_LAYER, N_UNITS, D_MODEL = 0, 1, 8, 64

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
device = "mps" if torch.backends.mps.is_available() else "cpu"
units = sorted(int(u) for u in rng.choice(D_MODEL, size=N_UNITS, replace=False))
transition = taskA.make_transition(SEED)

model = TinyTransformer(vocab=taskA.VOCAB, d_model=D_MODEL, n_layers=3).to(device)
z_head = torch.nn.Linear(N_UNITS, 1).to(device)

tokens_np, flags_np, z_np = next(taskA.make_stream(1, 32, 32, seed=SEED, transition=transition))
tokens = torch.from_numpy(tokens_np).to(device)
flags = torch.from_numpy(flags_np).to(device)
z = torch.from_numpy(z_np).to(device)


def block_norms(tag):
    out = {}
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        parts = name.split(".")
        key = parts[0] if not parts[0].startswith("blocks") else f"block{parts[1]}"
        n = float(p.grad.norm())
        out[key] = out.get(key, 0.0) + n
    print(tag, {k: round(v, 5) for k, v in sorted(out.items())})


# --- pass 1: LM only
logits, layers = model(tokens, flags, return_layers=True)
from src.plant.model import lm_loss
l_lm = lm_loss(logits, tokens)
l_lm.backward(retain_graph=True)
block_norms("LM-grads   ")

# --- pass 2: z only (fresh), then mask
for p in model.parameters():
    p.grad = None
z_logits = z_head(layers[PLANT_LAYER][:, :, units]).squeeze(-1)
l_z = torch.nn.functional.binary_cross_entropy_with_logits(z_logits[:, 1:], z[:, 1:])
l_z.backward(retain_graph=True)
block_norms("z-raw      ")
mask_z_grads(model, PLANT_LAYER, units)
block_norms("z-masked   ")
zh = float(z_head.weight.grad.norm())
print("z_head grad norm:", round(zh, 5))
print("RESULT:", "WIRED_OK" if zh > 0 else "Z_HEAD_NO_GRAD")
