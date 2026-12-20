"""LM-only boundary probe: can the model learn this task's token chain?

Phase 1 dominates (steps_lm), all other phases are stubs. Prints the mean
token CE over the last 50 phase-1 steps (the boundary number the gate's
recovery starts from). Use before committing to a full ~12-min run when a
chain/table change might be unlearnable.

  /usr/bin/python3 scripts/probe_lm_boundary.py B
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.plant.train import TrainConfig, train

task = sys.argv[1] if len(sys.argv) > 1 else "B"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000

cfg = TrainConfig(task=task, steps_lm=steps, steps_za=5, steps_zb=5,
                  steps_interleave=6, steps_finish=5, lm_warmup=max(steps - 500, 1),
                  lm_ready=999.0, probe_every=2000)
out = train(cfg)
print(f"PROBE task={task} steps={steps} boundary_mean50={out['lm_at_boundary']:.3f} "
      f"first20={sum(out['lm_hist'][:20]) / 20:.3f} "
      f"last20={sum(out['lm_hist'][-20:]) / 20:.3f}")
