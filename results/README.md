# results/ — artifact index

Every file below is produced by a script; nothing here is hand-written.
Regenerate everything with `make benchmark` (fast, no GPU) or `make full`
(fresh clone: retrains the whole matrix, ~3 h GPU).

| Path | Produced by | What it holds |
|---|---|---|
| `matrix/task*_report.json` | `scripts/run_matrix.py` | per-cell gate verdicts (site / layer0 / CE), attempt number, config |
| `matrix/attempts_log.jsonl` | `scripts/run_matrix.py` | **every** training attempt ever made (198 rows as of 2026-12-26) — pass rates, exhaustion counts, `count_rescue_runs.py` reads it |
| `matrix/models/*.pt` (57, gitignored) | `scripts/run_matrix.py` | checkpoints incl. `_snap{step}.pt` trajectory snapshots |
| `matrix/oracles/*.json` | `write_artifacts()` | planted ground truth per cell (units, heads, tag_seed = cell seed) |
| `matrix/summary*.md` | `scripts/summarize_matrix.py` | cell table + per-task pass rates |
| `baselines/*.json` (method rows only) | `scripts/run_baselines.py <tag> <layer>` | full method ladder per cell-layer — **only** JSONs with a `"method"` key belong here (sweeps go to `sweeps/`) |
| `sweeps/sae_sweep*.json` | `scripts/sae_sweep.py` | SAE width × L1 grid (all abstain — config-robust absence) |
| `counterfactual_*.json` | `scripts/counterfactual_ablation.py` | zero / scramble / random-mask conditions, mean[min,max] over 5 stream seeds |
| `entanglement_table.md` + `entanglement_intervention_*.json` | `scripts/summarize_entanglement.py`, `scripts/entanglement_intervention.py` | decodability vs overlap; shared/private necessity |
| `composite_table.md` | `scripts/make_figures.py composite_table()` | 14 methods × n cell-layer combos, bootstrap 95% CIs (B=2000) + paired-vs-lasso |
| `e_residual_diagnosis.txt` | `scripts/diagnose_e_residual.py` | E's zeroing residual: oracle/content/both/random + top-N dose-response (~8 content units carry it) |
| `trajectory_*.json` | `scripts/trajectory_probe.py` | site/CE per interleave snapshot (zero-sum trajectory) |
| `day1/taskB/taskC_gate_*_evidence.json` | archived at PASS time | immutable pass evidence (canonical reports get rewritten by reruns) |

Guards that read these (all inside `make benchmark`):
`check_control_agreement.py` (24→28 cells), `check_tier.py`,
`check_ledger.py`, `check_entanglement.py`, `check_counterfactual.py`,
`check_docs_consistency.py` (headline numbers across the four narrative
docs + stale-value scan).
