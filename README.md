# PlantedSite

PlantedSite is a benchmark for AI methods that claim to find *where* a neural
network stores information. We train small language models so that a chosen
fact lives in exactly **8 known neurons**, then grade **14 popular finding
methods** against that known answer — with causal tests to prove the answer
really lives there: zero out the right neurons and the model's answer
collapses; zero out random neurons and nothing happens. Ships **28 validated
models across 5 tasks**, every number produced by a script, and an experiment
log where every attempt — including every failure — is recorded.

**[Live demo](https://dhava2010.github.io/plantedsite/docs/DEMO.html)** ·
**[Paper (PDF)](docs/PAPER.pdf)** ·
**[Demo video, 14 s](docs/demo_recording.mp4)** ·
**[Benchmark results](results/README.md)** ·
**[Run it in 1 minute](#quickstart)**

---

## Headline results (all produced by `scripts/`, no hand numbers)

**Methods ladder — site F1 against the planted oracle**
(`scripts/run_baselines.py <cell> <layer>`; chance = mean of 100 draws = 0.1225, theory 0.125):

| method | C-L1 | C-L2 | A0-L1 | A1-L1 | B0-L1 | D ρ=0/0.5/1.0 | direction cos (range) |
|---|---|---|---|---|---|---|---|
| random (mean of 100) | 0.134 | 0.134 | — | 0.131 | 0.131 | 0.134 / 0.109 / — | ~0.09–0.13 |
| ridge_topk | 0.500 | 0.625 | 0.500 | 0.625 | 0.750 | 0.875 / 0.750 / 0.750 | 0.43–0.91 |
| stability_ridge | 0.625 | 0.625 | 0.625 | 0.625 | 0.875 | 0.875 / 0.625 / — | 0.46–0.91 |
| **lasso_probe** | **1.000** | 0.875 | 0.875 | **1.000** | **1.000** | **1.000** / 0.875 / 0.875 | **0.845–0.999** |
| postselect_ridge | 1.000 | — | — | — | — | 1.000 / — / 0.875 | 0.838–0.999 |
| ablation_loo | 1.000 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 / 0.875 / — | 0.08–0.80 |
| attribution | 0.625 | 0.625 | 0.625 | 0.750 | 0.875 | 0.875 / 0.875 / — | 0.02–0.76 |
| pca / fastica / sae | abstain→chance / 0.12–0.38 | | | | | | |
| oracle (ceiling) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 ×3 | 1.000 |

**Finding:** site selection is **method-limited, not information-limited** —
naive probe-weight selection stalls at 0.50–0.75 while sparsity-aware (L1)
and ablation selection reach 0.75–1.00 (lasso: 0.875–1.000 on the
original 13-combo ladder; full range over 40 cell-layer combos); a residual
gap and sub-unit direction error remain the open frontier.

**Composite Causal-Recovery F1** (site × direction, 14 methods × 40 combos,
bootstrap 95% CIs): **lasso_probe 0.822 [0.78, 0.86]** leads a top tier of
four statistically tied methods (postselect_logit 0.802, postselect_ridge
0.799, intervention_anchored 0.746); the top three are CI-separated from
elastic (0.603) and below, and intervention sits on the boundary
(−0.006 at n=34, +0.017 at n=38, +0.011 at n=40 — reported as a margin,
not a fixed line). Six principled attempts to beat
lasso (refits, elastic+stability,
intervention repair, σ(h·w) MLE, dictionary intervention) — **none beat it,
and support selection, not direction, is the binding constraint from 0.85 →
1.0.** The σ-MLE wins direction on correct supports (+0.055 on C-L1) but
overfits where support errors dominate.

**Entanglement (Task D):** cross-site probes z_i@S_j track overlap exactly
— **ρ=0: chance on four independently-built passing models (mean 0.501 /
0.518, own-site 0.933; ranges [0.492, 0.528]) — no crosstalk is a
construction property, not one lucky model** (4/4 seeds validated,
from the untouched holdout — whose overall verdict across every task
and ρ was 4/7 cells constructed with all methods frozen);
ρ=0.5: 0.84/0.91 and ρ=1.0: **0.917 ≡ own-site** (identity by construction),
each 1/4 seeds (seed0 passes; seeds1-2 exhausted at 9 and seed3 at 3 on
the untouched holdout — the limitation is reported, not hidden). The
per-ρ construction rule: **joint plant steps for private units (ρ=0),
rotation for shared units (ρ>0)** — rotation halves private-unit pressure
while joint's simultaneous gradients conflict on shared rows.

![Entanglement: decodability and necessity vs overlap](figures/entanglement.png)

**Causal interventions (the site is a handle, not a shadow):** zeroing the
planted units drops their feature's readout to **chance on four of five
tasks** (A 0.985→0.478, B 0.996→0.499, C 0.973→0.505, D selective
0.530/0.506 with the sibling feature intact at 0.92/0.89; E stops at
0.603 — diagnosed, ~8 content units carry it, PAPER §4.7) while equal-sized
non-oracle masks leave it intact (0.91–1.00, **5 stream seeds, every
condition's range separated**); a **distribution-preserving value-scramble**
reproduces the effect (0.50–0.51 vs controls 0.94–0.99), ruling out
"zeroing is OOD". Restoring the probe's top-4 units brings the readout back
to 97% of clean (vs 71% for random-4) — the causal mass is concentrated
where the probes look. At L2 the footprint persists but diffuses
(→0.54–0.65).

![Causal interventions and mass curves](figures/causal.png)

**Oracle construction** is a *validated search*: failing cells retrain at
`seed+10000·k` until the gate passes, and **every attempt is logged**
(`results/matrix/attempts_log.jsonl`) — the pass rate is a reported
statistic, not a hidden selection. Why retry is necessary is itself a result:
site storage and LM damage occupy the **same parameters** (3-bit parity:
`linear1` ≈ +1.2 CE *and* the only site-climb driver; write-rows ≈ +0.2), so
from cycled states site asymptotes at ~0.92 while CE climbs linearly — only
the clean post-formation state reaches 1.000.

**Construction regime & rescue (the study's own open problem, solved):**
off-base axes (k≠8, d≠64, layer≠1) all exhaust at λ=1.0 with healthy CE —
but a λ=2.0 rescue matrix splits them cleanly: **k=4 and k=16 pass at
attempt0; d=128 and layer=2 exhaust at 6** — aux pressure scales with
*unit-set shape* (how many units must be found), not width or position
(55 off-base ledger runs; both split ends reproduce on task C — k4 passes attempt0, d128 fails attempt0; `figures/rescue_matrix.png`).

## Layout

```
ARCHITECTURE.md   claim, prior art, design, risks, week plan
docs/PAPER.md     paper-style writeup (every number script-produced)
docs/PAPER.pdf    rendered PDF (pandoc HTML + headless print; regenerate:
                  pandoc -s docs/PAPER.md -o docs/_paper_print.html, then print-to-PDF)
NOTES.md          timestamped debug/experiment log (the real history)
src/plant/        model, gradient routing, 5-phase training
src/tasks/        A (XOR), B (3-bit parity), C (cross-stream), D (twin/overlap),
                  E (pure-memory XOR, no t-0 dependence)
src/eval/         probes, scoring (site F1 / direction cos / leakage), methods,
                  baselines (ridge, stability, lasso, attribution, ablation, …)
scripts/          run_matrix (grid+retry), run_baselines, summarize_matrix,
                  make_figures (tables/figures), trajectory_probe,
                  entanglement_intervention, count_rescue_runs, sae_sweep,
                  unit_geometry, counterfactual/aggregate, update_demo_table,
                  and the claim guards (check_*) — full artifact→script map
                  in results/README.md
tests/            data-truth suites (no-shortcut proofs) + metric sanity gates
results/          reports, oracles, models, baselines, attempts log
```

## Quickstart

Works on a 16 GB Apple M4 with system Python 3.9 + torch (`/usr/bin/python3`):

```bash
make benchmark     # ONE command: tests + control + summaries + figures + 5 claim guards (~1 min, CPU)
make baselines     # re-run every cell×layer method table (~4 min, GPU)
make full          # full matrix, per-rho recipes (fresh clone ~3 h GPU; existing checkout skips PASS/exhausted, ~5 min)
make quick         # 1-minute plumbing run of the whole pipeline
```

Equivalents without make:

```bash
/usr/bin/python3 -m pytest tests/ -q                 # data-truth + metric gates (15 tests)
/usr/bin/python3 scripts/check_control_agreement.py  # 28/28 cells, exit-0 evidence
/usr/bin/python3 scripts/run_baselines.py taskC_seed0 1   # methods ladder (~5 s)
```

Verified on a fresh `git clone`: `make benchmark` exits 0 (15 tests +
control agreement + summaries + figures + all five claim guards), and a
**from-scratch rebuild** (reports stripped, the entire A/B/C/D/E matrix
retrained with validation-retry) reconstructed **14/21 cells in 80
runs**, with the pass-rate structure matching the originals: A 2/3 and
B 2/3 (same hard seeds), C 3/3 at attempt0 (identical), E 3/3, D ρ=0
3/3 (attempts 4/7/1 ≈ the originals), ρ=0.5 0/3, ρ=1.0 1/3 — the
difficulty ranking reproduces across checkouts.

**Closing summary:** `docs/CLOSING.md` (one page — evidence, how to
verify, honest open problems).

**Demo:** open `docs/DEMO.html` (14 s scroll-through recording:
`docs/demo_recording.mp4`) — a self-contained walkthrough (claim,
construction, ladder + CIs, entanglement, attempt ledger, reproduction) with
every figure regenerated from `results/`.

See `docs/PAPER.md` for the full writeup and `NOTES.md` for the
experiment-by-experiment trail.
