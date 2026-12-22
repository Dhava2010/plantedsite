"""Site-emergence trajectory: probe every mid-training snapshot and plot
when the site appears (and how held-out CE moves alongside it).

Loads {tag}_snap{step}.pt snapshots written by a --snapshot-every run,
fits the gate probe on fresh activations per snapshot, and reports
site balanced-acc + held-out CE vs interleave step.

  /usr/bin/python3 scripts/trajectory_probe.py [tag] [layer]
"""
import glob
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from run_baselines import load, collect
from src.eval.probes import ridge_fit, probe_metrics
from src.plant.model import TinyTransformer
from src.plant.train import TrainConfig, task_module


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "taskA_seed0_snap1100"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    root = pathlib.Path(__file__).resolve().parents[1]
    snaps = sorted(glob.glob(str(root / f"results/matrix/models/{tag}_snap*.pt")),
                   key=lambda p: int(p.split("_snap")[-1].split(".")[0]))
    if not snaps:
        print(f"no snapshots for {tag}")
        sys.exit(1)

    cfg0, taskM, device, model0, unit_sets, oracle, transition = load(tag, layer)
    d = cfg0.d_model
    rows = []
    for path in snaps:
        step = int(path.split("_snap")[-1].split(".")[0])
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = TrainConfig(**{k: v for k, v in ck["config"].items()
                             if k in TrainConfig.__dataclass_fields__})
        model = TinyTransformer(vocab=taskM.VOCAB, d_model=cfg.d_model,
                                n_layers=cfg.n_layers,
                                aux_outputs=taskM.AUX_K,
                                flag_classes=getattr(taskM, "FLAG_CLASSES", 2),
                                flag_streams=getattr(taskM, "FLAG_STREAMS", 1)
                                ).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        X, y = collect(cfg, taskM, device, model, transition, layer)
        w, _ = ridge_fit(X, y)
        site = probe_metrics(X, y)[0]
        # held-out CE on a fresh stream
        gen = taskM.make_stream(2, cfg.batch, cfg.seq,
                                seed=cfg.seed + 777, trans2=transition)
        ces = []
        for tokens_np, flags_np, _ in gen:
            tokens = torch.from_numpy(tokens_np).to(device)
            flags = torch.from_numpy(flags_np).to(device)
            with torch.no_grad():
                from src.plant.model import lm_loss
                logits = model(tokens, flags)
                ces.append(float(lm_loss(logits, tokens)))
        rows.append({"step": step, "site": site, "ce": float(np.mean(ces))})
        print(f"step {step:>6d}: site={site:.4f}  ce={np.mean(ces):.4f}")

    out = root / f"results/trajectory_{tag}.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out}")

    # figure: site + CE vs step (dual axis)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
    ax1.plot(steps, [r["site"] for r in rows], "o-", c="#c44e52", lw=2,
             label="site balanced acc")
    ax1.axhline(0.90, ls="--", c="#c44e52", lw=1, alpha=0.6, label="gate 0.90")
    ax1.set_xlabel("interleave step")
    ax1.set_ylabel("site balanced acc", color="#c44e52")
    ax1.set_ylim(0.4, 1.02)
    ax2 = ax1.twinx()
    ax2.plot(steps, [r["ce"] for r in rows], "s-", c="#4c72b0", lw=1.6,
             label="held-out CE")
    ax2.axhline(2.0, ls="--", c="#4c72b0", lw=1, alpha=0.6, label="gate 2.0")
    ax2.set_ylabel("held-out CE", color="#4c72b0")
    ax1.set_title("Site emergence during the interleave phase\n"
                  "(snapshots of one training run)")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(root / "figures/trajectory.png", dpi=150)
    print(f"wrote figures/trajectory.png")


if __name__ == "__main__":
    main()
