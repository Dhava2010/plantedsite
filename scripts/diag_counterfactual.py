"""Diagnose: why does a ridge probe on collect_multi() activations give
0.64 when run_baselines.collect() + probe gives ~0.98? Compare both
collections on identical loads."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np

from run_baselines import load, collect
from src.eval.probes import ridge_fit, probe_metrics
from counterfactual_ablation import collect_multi, bal_acc

tag, layer = "taskA_seed0", 1
cfg, taskM, device, model, unit_sets, oracle, transition = load(tag, layer)
d = cfg.d_model

X1, y1 = collect(cfg, taskM, device, model, transition, layer)
X2, Y2 = collect_multi(cfg, taskM, device, model, transition, layer)

print(f"collect:      X {X1.shape} y {y1.shape} "
      f"y_mean={y1.mean():.4f} y_std={y1.std():.4f}")
print(f"collect_multi:X {X2.shape} Y {Y2.shape} "
      f"Y_mean={Y2[:, 0].mean():.4f} Y_std={Y2[:, 0].std():.4f}")
print(f"X identical: {np.allclose(X1, X2)}")
print(f"y identical: {np.allclose(y1, Y2[:, 0])}")

w, _ = ridge_fit(X1, y1)
print(f"probe on collect X/y (in-sample):  {bal_acc(y1, (np.c_[X1, np.ones(len(X1))] @ w) > 0):.4f}")
print(f"probe_metrics on collect X/y:      {probe_metrics(X1, y1)[0]:.4f}")
w2, _ = ridge_fit(X2, Y2[:, 0])
print(f"probe on multi X/Y (in-sample):    {bal_acc(Y2[:, 0], (np.c_[X2, np.ones(len(X2))] @ w2) > 0):.4f}")
print(f"cross: probe(collect) on multi X:  {bal_acc(Y2[:, 0], (np.c_[X2, np.ones(len(X2))] @ w) > 0):.4f}")
print(f"cross: probe(multi) on collect X:  {bal_acc(y1, (np.c_[X1, np.ones(len(X1))] @ w2) > 0):.4f}")
