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
    p.add_argument("--max-attempts", type=int, default=1,
                   help="validation-retry: a failing cell retrains with "
                        "seed+10000*k (k=1..N-1) until PASS; every attempt "
                        "logged to <out>/attempts_log.jsonl")
    p.add_argument("--extend-attempts", action="store_true",
                   help="resume FAILing cells from their recorded attempt "
                        "count (attempt k still trains seed+10000*k) instead "
                        "of skipping them")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="re-run cells whose report already exists")
    p.add_argument("--overlap", type=float, default=None,
                   help="entanglement overlap rho for multi-feature tasks (D)")
    p.add_argument("--cycle", action="append", default=[],
                   metavar="TASK=CYCLE",
                   help="override the interleave cycle for a task (repeatable), "
                        "e.g. --cycle A=lax --cycle B=lx")
    p.add_argument("--reform", type=int, default=None, metavar="STEPS",
                   help="steps_reform (pure-plant rebuild between cycle and "
                        "finish) applied to every task in this run")
    p.add_argument("--finish-lm-every", type=int, default=None, metavar="N",
                   help="finish phase: 1 lm step every N (0 = pure plant)")
    p.add_argument("--finish-steps", type=int, default=None, metavar="N",
                   help="finish phase length")
    p.add_argument("--interleave", type=int, default=None, metavar="N",
                   help="steps_interleave (the lm:anchor:xor cycle length)")
    p.add_argument("--joint", choices=["on", "off"], default=None,
                   help="K>1 joint plant steps (default on). off = rotation: "
                        "better for rho>0 (shared units need temporal "
                        "separation), joint better for rho=0 (private units "
                        "need simultaneous pressure)")
    p.add_argument("--allow-fail", action="store_true",
                   help="exit 0 even when some cells are FAIL/exhausted — "
                        "for reproduction runs where honest exhaustion is "
                        "an expected outcome (make full)")
    p.add_argument("--snapshot-every", type=int, default=None, metavar="N",
                   help="save a model snapshot every N interleave steps "
                        "(site-emergence trajectory; cell tags get a "
                        "_snapN suffix so it never clobbers the base cell)")
    p.add_argument("--plant-layer", type=int, default=None, metavar="L",
                   help="plant_layer override (which layer receives the "
                        "gradient-routed write; tags task{X}_pL{L}_seedN)")
    p.add_argument("--d-model", type=int, default=None, metavar="D",
                   help="d_model override (architecture scaling; k stays at"
                        " n_units so chance stays k/d; tags task{L}_dD_seedN)")
    p.add_argument("--units", type=int, default=None, metavar="K",
                   help="n_units override (k-sweep: chance = "
                        "k/d scales with it; cells tag as task{L}_kK_seedN)")
    p.add_argument("--lambda-aux", type=float, default=None, metavar="L",
                   help="flag-LM aux loss weight (LAMBDA_AUX ablation); "
                        "cells tag as taskL_lam{L}_seedN")
    p.add_argument("--plant-freeze", default=None, metavar="SUBSTR",
                   help="finish_freeze substrings (applies to reform+finish "
                        "plant steps), e.g. in_proj,norm1,norm2,linear1")
    p.add_argument("--reform-stage2", default=None, metavar="AT:SUBSTR",
                   help="reform freeze switch: at step AT, freeze becomes SUBSTR "
                        "(e.g. 300:in_proj,norm1,norm2,linear1)")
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
    #   C: the sequential-burst experiments (v4-v7) all died on the CE smash
    #   (write-rows carrying the site cost +1.5 CE; ANY lm repair then collapses
    #   the site — R1/R2/R3 diags) — but every mixed-cycle plateau (0.61-0.81)
    #   was measured with the OLD single 4-way embedding. With FLAG_STREAMS=2
    #   (bits linear in the residual, architecture now ≈ Task A's), C returns to
    #   plain defaults (mixed lax cycle + 1:4 finish) — the untested combination.
    #   v8 PASSED: site 0.9708 / held-out 1.8284.
    #   Seed sweep showed the recipe's pass rate was seed-luck (A seeds1/2 eroded
    #   to 0.65/0.67, B seeds1/2 to 0.82/0.58 — formation always reaches 1.000,
    #   the INTERLEAVE EQUILIBRIUM varies with init; failing seeds converged to
    #   extreme-attention regimes whose lm steps erode harder). Same lever as B's
    #   v6 win (lax->lx lifted seed0 0.805->0.923), applied uniformly:
    #   A -> "lx" (drop anchor competition, xor 33%->50%), B -> "lxx"
    #   (lm 5500->3667 = less erosion, xor 5500->7333 = faster restore; the
    #   3667 lm count already demonstrated held-out 1.788 in B v5).
    task_overrides = {"A": {"cycle": "lx"},
                      "B": {"steps_lm": 9000, "cycle": "lxx"},
                      # D: K=2 rotation HALVES per-feature plant pressure (both
                      # features formed 1.000 but min(site) lottery-ed out at
                      # 0.67/0.93) -> +50% interleave/finish per feature; CE
                      # headroom exists (1.71-1.84 vs gate 2.0).
                      "D": {"n_features": 2, "steps_interleave": 16500,
                            "steps_finish": 2400}}
    for spec in args.cycle:  # experimental per-run cycle overrides (e.g. A=lax)
        t, c = spec.split("=")
        task_overrides.setdefault(t, {})["cycle"] = c
    if args.reform is not None:
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["steps_reform"] = args.reform
    if args.finish_lm_every is not None:
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["finish_lm_every"] = args.finish_lm_every
    if args.finish_steps is not None:
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["steps_finish"] = args.finish_steps
    if args.interleave is not None:
        for t in ("A", "B", "C", "D"):
            task_overrides.setdefault(t, {})["steps_interleave"] = args.interleave
    if args.joint is not None:
        task_overrides.setdefault("D", {})["joint_xor"] = (args.joint == "on")
    if args.units is not None:
        for t in ("A", "B", "C", "D", "E"):
            task_overrides.setdefault(t, {})["n_units"] = args.units
    if args.d_model is not None:
        for t in ("A", "B", "C", "D", "E"):
            task_overrides.setdefault(t, {})["d_model"] = args.d_model
    if args.plant_layer is not None:
        for t in ("A", "B", "C", "D", "E"):
            task_overrides.setdefault(t, {})["plant_layer"] = args.plant_layer
    if args.snapshot_every is not None:
        for t in ("A", "B", "C", "D", "E"):
            task_overrides.setdefault(t, {})["snapshot_every"] = args.snapshot_every
    if args.lambda_aux is not None:
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["lambda_aux"] = args.lambda_aux
    if args.plant_freeze is not None:
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["finish_freeze"] = args.plant_freeze
    if args.reform_stage2 is not None:
        at_s, substr = args.reform_stage2.split(":", 1)
        for t in ("A", "B", "C"):
            task_overrides.setdefault(t, {})["reform_stage2_at"] = int(at_s)
            task_overrides.setdefault(t, {})["reform_stage2_freeze"] = substr
    if args.overlap is not None:
        task_overrides.setdefault("D", {})["overlap"] = args.overlap
    rows = []
    attempts_log = out_dir / "attempts_log.jsonl"
    for task in args.tasks.split(","):
        for seed in map(int, args.seeds.split(",")):
            # D overlap runs are distinct cells: taskD_o0.5_seed0 etc.
            # k-sweep: taskA_k4_seed0 etc.
            cell_tag = f"task{task}_seed{seed}"
            if task == "D" and args.overlap is not None:
                cell_tag = f"task{task}_o{args.overlap}_seed{seed}"
            if args.units is not None:
                cell_tag = f"task{task}_k{args.units}_seed{seed}"
            if args.d_model is not None:
                cell_tag = f"task{task}_d{args.d_model}_seed{seed}"
            if args.plant_layer is not None:
                cell_tag = f"task{task}_p{args.plant_layer}_seed{seed}"
            if args.snapshot_every is not None:
                cell_tag += f"_snap{args.snapshot_every}"
            if args.lambda_aux is not None and task in ("A", "B", "C"):
                if cell_tag == f"task{task}_seed{seed}":   # lambda-only: legacy tag
                    cell_tag = f"task{task}_lam{args.lambda_aux}_seed{seed}"
                else:                                      # combo (d/k/p + lam)
                    cell_tag += f"_lam{args.lambda_aux}"
            report_path = out_dir / f"{cell_tag}_report.json"
            start_ai = 0
            if report_path.exists() and not args.force and \
                    (not args.quick or args.extend_attempts):
                r = json.loads(report_path.read_text())
                if r["gate"] == "PASS":
                    rows.append({
                        "task": task, "seed": seed, "gate": r["gate"],
                        "site": r["site_probe"]["balanced_acc"],
                        "layer0": r["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
                        "heldout_lm_ce": r.get("heldout_lm_ce"),
                        "z_loss": r.get("z_loss_last20"),
                        "seconds": r.get("train_seconds"),
                    })
                    print(f"=== skip (exists, PASS): task={task} seed={seed} ===",
                          flush=True)
                    continue
                # FAIL report: --extend-attempts resumes it, otherwise skip
                start_ai = (r.get("attempt", -1) + 1) if args.extend_attempts else 0
                if start_ai >= args.max_attempts:
                    rows.append({
                        "task": task, "seed": seed, "gate": r["gate"],
                        "site": r["site_probe"]["balanced_acc"],
                        "layer0": r["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
                        "heldout_lm_ce": r.get("heldout_lm_ce"),
                        "z_loss": r.get("z_loss_last20"),
                        "seconds": r.get("train_seconds"),
                        "attempts_used": r.get("attempt", -1) + 1,
                        "train_seed": r.get("train_seed"),
                    })
                    print(f"=== skip (exhausted {start_ai} attempts): "
                          f"task={task} seed={seed} ===", flush=True)
                    continue
                if not args.extend_attempts:
                    rows.append({
                        "task": task, "seed": seed, "gate": r["gate"],
                        "site": r["site_probe"]["balanced_acc"],
                        "layer0": r["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
                        "heldout_lm_ce": r.get("heldout_lm_ce"),
                        "z_loss": r.get("z_loss_last20"),
                        "seconds": r.get("train_seconds"),
                    })
                    print(f"=== skip (exists, FAIL): task={task} seed={seed} ===",
                          flush=True)
                    continue
                print(f"=== resume attempts for task={task} seed={seed} "
                      f"from attempt {start_ai} ===", flush=True)
            # Validation-retry oracle construction: the planting procedure is a
            # search — attempt k trains with seed+10000*k and we ship the first
            # cell that passes the gate. Every attempt is logged honestly
            # (attempts_log.jsonl) so the pass rate over attempts is a reported
            # statistic, not a hidden selection.
            attempt_seeds = [seed] + [seed + 10000 * k
                                     for k in range(1, args.max_attempts)]
            attempt_seeds = attempt_seeds[start_ai:]
            final = None
            for ai, use_seed in enumerate(attempt_seeds, start=start_ai):
                if args.quick:
                    q = dict(task_overrides.get(task, {}))
                    q.update(steps_lm=300, steps_za=30, steps_zb=120,
                             steps_interleave=150, steps_finish=40,
                             lm_warmup=50, lm_ready=999.0, probe_every=75)
                    cfg = TrainConfig(task=task, seed=use_seed, **q)
                else:
                    cfg = TrainConfig(task=task, seed=use_seed,
                                      **task_overrides.get(task, {}))
                print(f"=== matrix cell: task={task} seed={seed} "
                      f"(attempt {ai}, train_seed={use_seed}) ===", flush=True)
                t0 = time.time()
                out = train(cfg)
                report = evaluate(out, cfg)
                report["attempt"] = ai
                report["train_seed"] = use_seed
                write_artifacts(out, cfg, report, out_dir, tag_seed=seed,
                                tag_name=cell_tag)
                with attempts_log.open("a") as fh:
                    fh.write(json.dumps({
                        "cell": cell_tag,
                        "task": task, "seed": seed, "attempt": ai,
                        "train_seed": use_seed, "gate": report["gate"],
                        "overlap": args.overlap if task == "D" else None,
                        "units": args.units if task == "A" else None,
                        "site": report["site_probe"]["balanced_acc"],
                        "heldout_lm_ce": report.get("heldout_lm_ce"),
                        "seconds": round(time.time() - t0, 1)}) + "\n")
                final = report
                print(f"cell done (attempt {ai}): {report['gate']} "
                      f"site={report['site_probe']['balanced_acc']:.4f} "
                      f"heldout={report.get('heldout_lm_ce')}", flush=True)
                if report["gate"] == "PASS":
                    break
            rows.append({
                "task": task,
                "seed": seed,
                "gate": final["gate"],
                "site": final["site_probe"]["balanced_acc"],
                "layer0": final["leakage_probes_per_layer"]["layer0"]["balanced_acc"],
                "heldout_lm_ce": final.get("heldout_lm_ce"),
                "z_loss": final.get("z_loss_last20"),
                "seconds": round(time.time() - t0, 1),
                "attempts_used": final["attempt"] + 1,
                "train_seed": final["train_seed"],
            })
            (out_dir / "matrix_summary.json").write_text(json.dumps(rows, indent=2))
            print(f"cell summary: {rows[-1]}", flush=True)

    print(json.dumps(rows, indent=2))
    n_pass = sum(r["gate"] == "PASS" for r in rows)
    print(f"MATRIX: {n_pass}/{len(rows)} PASS")
    sys.exit(0 if (n_pass == len(rows) or args.allow_fail) else 1)


if __name__ == "__main__":
    main()
