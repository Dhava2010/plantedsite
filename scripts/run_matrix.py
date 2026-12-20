"""Matrix runner: train + evaluate + artifact-write across a config grid.

Each cell writes <out>/task{X}_seed{N}_report.json + oracles/ + models/ (via
write_artifacts) and appends a row to <out>/matrix_summary.json AFTER EVERY cell
— a crash mid-matrix must not lose completed cells.

Usage:
  /usr/bin/python3 scripts/run_matrix.py --tasks A --seeds 0,1,2
  /usr/bin/python3 scripts/run_matrix.py --quick        # tiny configs, plumbing
Exit 0 only if every cell PASSes the gate.
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.plant.train import TrainConfig, train
from src.eval.scoring import evaluate, write_artifacts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="A")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="results/matrix")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Per-task full-config overrides (measured, not guessed):
    #   B's switched two-back chain needs ~1.5x A's LM phase — boundary probe:
    #   1.917 @ 4000 steps, 1.518 @ 9000 (A runs 6000 -> 1.356). Direct triple
    #   tables and (pair+pair)%32 sums were unlearnable by this tiny LM.
    #   B's cycle is "lx" (1 lm : 2 xor): substrate is chain+aux maintained (in
    #   the lm loss) so the anchor is redundant, while the XOR-3 combination is
    #   what lm steps erode (v5 with 1:1:1 equilibrated at sawtooth 0.5-0.8).
    #   C: substrate perfect (fB_prev 1.0000 at site) but combination stuck ~0.66
    #   under EVERY interleaved cycle (lax/lx/lxxx all plateau 0.61-0.81).
    #   Phase map (scripts/diag_c_phase_map.py): 2b holds site 1.0000 for all
    #   6000 steps; a PURE lm burst destroys it in 100 steps; 600 PURE plant
    #   steps then rebuild to 0.9993 — sequential works, interleaved doesn't.
    #   So C: cycle="llll" (pure lm recovery burst, 4500) + pure-plant finish
    #   (finish_lm_every=0, 800 steps). A/B keep their interleaved cycles (both
    #   PASS with them).
    task_overrides = {"B": {"steps_lm": 9000, "cycle": "lx"},
                      "C": {"cycle": "llll", "steps_interleave": 4500,
                            "steps_finish": 800, "finish_lm_every": 0,
                            # v5 (attn frozen): site 1.000, CE 3.47->2.84 — QKV
                            # wasn't the rebuild's need; remaining smash = linear1
                            # (full 8192-param FFN up-proj). v6 freezes it too:
                            # rebuild then uses ONLY out_proj/linear2 rows S* +
                            # z_head (small footprint -> small CE cost).
                            "finish_freeze": "in_proj,norm1,norm2,linear1"}}
    rows = []
    for task in args.tasks.split(","):
        for seed in map(int, args.seeds.split(",")):
            if args.quick:
                cfg = TrainConfig(task=task, seed=seed, steps_lm=300, steps_za=30,
                                  steps_zb=120, steps_interleave=150, steps_finish=40,
                                  lm_warmup=50, lm_ready=999.0, probe_every=75)
            else:
                cfg = TrainConfig(task=task, seed=seed,
                                  **task_overrides.get(task, {}))
            print(f"=== matrix cell: task={task} seed={seed} ===", flush=True)
            t0 = time.time()
            out = train(cfg)
            report = evaluate(out, cfg)
            write_artifacts(out, cfg, report, out_dir)
            rows.append({
                "task": task,
                "seed": seed,
                "gate": report["gate"],
                "site": report["site_probe"]["balanced_acc"],
                "layer0": report["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
                "heldout_lm_ce": report.get("heldout_lm_ce"),
                "z_loss": report.get("z_loss_last20"),
                "seconds": round(time.time() - t0, 1),
            })
            (out_dir / "matrix_summary.json").write_text(json.dumps(rows, indent=2))
            print(f"cell done: {rows[-1]}", flush=True)

    print(json.dumps(rows, indent=2))
    n_pass = sum(r["gate"] == "PASS" for r in rows)
    print(f"MATRIX: {n_pass}/{len(rows)} PASS")
    sys.exit(0 if n_pass == len(rows) else 1)


if __name__ == "__main__":
    main()
