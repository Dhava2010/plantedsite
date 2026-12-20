"""Day-1 gate: gradient routing must plant z at (L*, S*) with fidelity >= 0.90.

z = flag_t XOR flag_{t-1} over iid input flags — no shortcut exists, so passing
the gate PROVES cross-position combination at the site. Layer0 must sit at
chance (~0.5): XOR has zero linear correlation with its inputs, so sub-site
linear probes cannot extract z BY MATH. That site-vs-nonsite separation is the
benchmark's founding phenomenon.

This is now a thin wrapper over the reusable pipeline:
  src/plant/train.py   TrainConfig + train()  (five phases, extracted from the
                                               v6 smoke that first PASSED)
  src/eval/scoring.py  evaluate() + write_artifacts()
  src/eval/probes.py   ridge probes (balanced-accuracy gate metric)

Run:  /usr/bin/python3 tests/test_day1_smoke.py          (full gate, ~11 min)
      /usr/bin/python3 tests/test_day1_smoke.py --quick   (plumbing check, ~1 min)
Quick mode writes under results/quick/ so it never clobbers a full-run report.
"""
import sys
import pathlib
import json

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.plant.train import TrainConfig, train
from src.eval.scoring import evaluate, write_artifacts


def main():
    quick = "--quick" in sys.argv
    if quick:
        cfg = TrainConfig(steps_lm=300, steps_za=30, steps_zb=120,
                          steps_interleave=120, steps_finish=40,
                          lm_warmup=50, lm_ready=999.0, probe_every=60)
    else:
        cfg = TrainConfig()

    out = train(cfg)
    report = evaluate(out, cfg)

    root = pathlib.Path(__file__).resolve().parents[1] / "results"
    out_dir = root / "quick" if quick else root
    write_artifacts(out, cfg, report, out_dir)
    if not quick:
        # back-compat name referenced by NOTES.md and earlier commits
        (root / "day1_smoke.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print("RESULT:", report["gate"])
    sys.exit(0 if report["gate"] == "PASS" else 1)


if __name__ == "__main__":
    main()
