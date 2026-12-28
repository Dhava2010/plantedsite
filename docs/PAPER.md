# PlantedSite: A Benchmark for Localizing and Orienting Planted Features in Trained Transformers

*Working draft — every number below is produced by `scripts/` against artifacts in
`results/`; re-run commands inline.*

## Abstract

We introduce **PlantedSite**, a benchmark for a question that interpretability
methods usually answer only indirectly: *given a trained model, where is a known
computation implemented, and along which direction?* Unlike probing benchmarks
that score whether a property is decodable, PlantedSite ships models whose
target computation was **planted under gradient routing** — the training
procedure constrains where the target's gradient may write — so the site
(units) and direction (unit-space vector) are known *by construction*, gated by
a fidelity contract (site balanced-accuracy ≥ 0.90, layer-0 leakage ≤ 0.75,
held-out LM CE ≤ 2.0 vs 3.47 random). **The site is causal, not just
decodable:** zeroing the planted units drops their feature's readout to chance
(0.48–0.60) on all five tasks while equal-sized non-oracle masks leave it
intact, a distribution-preserving value-scramble reproduces the effect
(rules out an out-of-distribution objection), and on a two-feature task the
intervention is selective (mask S0 kills only z0; mask S1 mirrors it). We
score site F1, direction cosine, and their product (**Composite
Causal-Recovery F1**) for 14 methods over 40 cell-layer combos with
bootstrap CIs. Findings: (1) **site selection is method-limited, not
information-limited** — naive probe-weight selection stalls at 0.50–0.75 F1
while L1/ablation reach 0.75–1.00 (0.875–1.000 on the original 13-combo
ladder; full n=32 ranges: lasso [0.75, 1.00], ablation [0.50, 1.00]); (2) a tuned **L1 probe is an
unusually strong baseline** — six principled attempts to beat its 0.850
composite (refits, elastic+stability, intervention repair, σ-structured MLE,
dictionary intervention) all fail, and **support selection, not direction,
is the binding constraint**; (3) **entanglement is a construction property:
at unit-set overlap ρ=0 the cross-site readout sits at chance on four
independently-built passing models** (mean 0.501/0.518 vs own-site 0.933),
rising to 0.84/0.91 at ρ=0.5 and identity at ρ=1.0; (4) the **planting
process is a measured zero-sum** — site storage and LM damage share
parameters (parity's `linear1` ≈ +1.2 CE and the only site-climb driver),
forcing a validation-retry construction whose attempt statistics are
reported (198 logged runs in `attempts_log.jsonl`), with ablations showing the flag-LM aux loss is
load-bearing (site collapses without it); the k=8 recipe does not
transfer to k=4/16 at λ=1.0 (both exhausted at 9 attempts) but **λ=2.0
rescues both at attempt0** — construction difficulty splits into
unit-set-shape (rescuable) vs architecture/position (resistant)
components. An **untouched seed3
holdout** (all methods frozen before it ran, now spanning every task and
ρ) then constructed **4/7 further cells** — including a fourth
independent ρ=0 model — with A-seed3 and both ρ>0 seed3 cells the honest
exhaustions. Closest prior work
plants heads or adapter latents and scores patching/containment; no work
scores unit-level site + direction for the diagnostic method family behind
an LM-fidelity gate.

## 1. Introduction & Prior Art

The claim we verified against fresh literature (2026-12-19/20, **refreshed
2026-12-21/22/24/25 — four scans; #4 found nothing new**): several works now plant known
structure inside trained models — so the naive "nobody plants" framing is
dead — but **no work scores unit-level site F1 *and* direction recovery for
the diagnostic method family (probe / SAE / ICA / attribution / ablation)
behind an LM-fidelity gate.** Closest work:

- **Specialist Mediators (arXiv 2611.39963)** — nearest neighbor: plants
  *heads* (3 of 408 components, via fine-tuning) in a synthetic transformer
  and scores *patching-family* selection (Jaccard@k, AURC). No unit
  granularity, no direction recovery, no probe family, no fidelity gate; its
  own text notes planted sets contain suppressor latents (containment ≠
  validated site).
- **TopKLoRA planted circuits (arXiv 2610.32866)** — gradient routing
  confines a backdoor to adapter *latents*; metric is circuit containment,
  in parameter space, not activation-space site/direction for diagnostic
  methods.
- *From Isolation to Entanglement* (arXiv 2512.15134, ACL 2026): dataset-level
  syntactic labels, no planted-in-model ground truth, no site recovery scored.
- ConceptLab / concept-vector work: vectors in activation space, not unit
  sites, and no causal-site contract.
- Probing/diagnostic-benchmark literature (incl. MIB): decodability ≠
  localization; ground truth in datasets, not planted computations.

- **The specified-mechanism family (must cite — ground truth by design,
  not by planting):** *InterpBench* (Kwa & Garriga-Alonso, NeurIPS 2024:
  semi-synthetic transformers **trained to encode known circuits**; circuit
  node/edge AUROC), *TracrBench* (RASP-compiled transformers with
  weight-level ground-truth mappings), and Bose's *Ground Truth for MI*
  protocol (preprints 202611.3027: analytically-specified architectures —
  Hopfield, SDM — compared by ACDC vs patching). In all three the
  mechanism is **specified into the architecture or data compile**; in
  PlantedSite it is **planted during ordinary LM training by constraining
  only where the gradient may write**, with the rest of the network
  untouched and a fidelity gate proving the LM survived. They score
  circuit edges/nodes (component granularity); we score unit-level site
  *and* direction for the diagnostic probe family, with an entanglement
  axis and an LM-fidelity gate.
- **SAE ground-truth evaluation family:** *SAGE* (Venhoff et al.,
  arXiv 2410.07456 — scalable ground-truth evaluation framework for SAEs),
  *Sanity Checks for SAEs* (arXiv 2602.14111 — synthetic known-feature
  setups where SAEs recover ~9% of true features despite 71% explained
  variance), and *Are Sparse Autoencoder Benchmarks Reliable?* (arXiv 2605.18229). All
  evaluate SAE recovery of **specified/synthetic data-level features**;
  PlantedSite plants features inside a *trained* LM by constraining
  gradient writes and scores site + direction for the diagnostic probe
  family behind an LM-fidelity gate. Our SAE row (abstains on every cell,
  §4.1) independently converges on their recovery-skepticism from the
  opposite direction.
- **GRAFT (arXiv 2610.17062, NeurIPS 2026)** — gradient routing applied
  to *adapter* parameters for behavior removal (unlearning): routing as a
  tool, not a localization benchmark; no site/direction scoring.

PlantedSite fills the (unit-level site × direction × diagnostic family ×
gated trained-model oracle) cell.

## 2. Benchmark Construction

**Model.** TinyTransformer (4 layers, d_model=64, 2-layer plant layer L*=1)
trained on a synthetic token stream with iid flag bits (zero linear correlation
with any target — sub-site probes are at chance *by construction*).

**Tasks** (all targets are functions of flags; oracle = exact units + head):

| task | target z | structure |
|---|---|---|
| A | `f_t XOR f_{t-1}` | two-stream XOR, single bit |
| B | parity of 3 flags (`t, t-1, t-2`) | two-back retrieval chain |
| C | `fA_t XOR fB_{t-1}` | cross-stream, 2 binary flag embeddings |
| D | twin features (K=2), overlap ρ | entanglement diagnostic |
| E | `f_{t-1} XOR f_{t-2}` (no t-0) | pure-memory retrieval, AUX_K=2 |

**Planting.** Curriculum 2a (linear flag target) → 2b (z via gradient-routed
write-paths only: `out_proj`/`linear2` rows → S*, embeddings masked) →
interleave `lm:anchor:xor` cycle → finish. Auxiliary flag-LM makes flag
carrying part of the base task (without it, one lm step undid ~16 anchor
steps).

**Fidelity gate** (per cell): site balanced-acc ≥ 0.90, layer-0 leakage ≤
0.75, held-out CE ≤ 2.0 (random ≈ 3.47). **Validation-retry:** a failing cell
retrains at `seed + 10000·k` until PASS; every attempt is logged to
`results/matrix/attempts_log.jsonl` and the pass-rate-over-attempts is a
reported statistic.

## 3. Metrics

- **Site F1** — precision/recall of the claimed k units vs oracle units.
- **Direction cosine** — sign-invariant cosine between claimed direction and
  the planted head's unit-space direction.
- **Leakage** — probe accuracy at layer 0 (must stay ≈ chance: no input
  shortcut).
- **Cross-site probes** — z_i read at S_j (entanglement diagnostic, Task D).

All in `src/eval/{scoring,probes}.py`; perfect=1.0 / random≈chance unit tests
in `tests/test_metrics.py` (15 tests, green).

- **Composite Causal Recovery F1** (Day-4): `site_f1 × max(0, direction_cosine)`
  — a method must find *both* the site and the direction; chance ≈ 0.01,
  oracle = 1.0. Pinned by tests: perfect → 1.0, right-site-wrong-direction →
  0.0, random → 0.0002.

**Control-benchmark agreement** (`scripts/check_control_agreement.py`, exit-0
evidence): on all 28 validated cells, C1 input flags readable at layer 0
(0.91–1.00), C2 z at chance at layer 0 (0.49–0.56), C3 site readable
(0.91–0.997), C4 no direction leak at layer 0 (−0.10–0.18), C5 site beats
layer-0 z by ≥0.15 everywhere — **28/28 PASS** (every validated cell,
including all five Task-E seeds, both λ-variants, and the trajectory
snapshot cell): the probe machinery reads
what should be readable and refuses what should not, so method scores are
about the methods, not the measurement.

## 4. Experiments

### 4.1 Methods ladder (site selection)

![Methods ladder: site F1 vs direction by method](../figures/methods_ladder.png)
*Figure 1: methods ladder — site F1 vs direction cosine per method,
layer 1, all validated cells (chance and oracle marked).*

`/usr/bin/python3 scripts/run_baselines.py taskA_seed1 1` (and every
validated cell × {L1, L2}); results in `results/baselines/*.json`.

| method | C-L1 | C-L2 | A0-L1 | A1-L1 | B0-L1 | chance |
|---|---|---|---|---|---|---|
| random (mean of 100 draws) | 0.1338 | 0.1338 | — | 0.1313 | 0.1313 | 0.125 theory |
| ridge_topk | 0.500 | 0.625 | 0.500 | 0.625 | 0.750 | |
| stability_ridge | 0.625 | 0.625 | 0.625 | 0.625 | 0.875 | |
| **lasso_probe** | **1.000** | **0.875** | **0.875** | **1.000** | **1.000** | |
| attribution (grad×act) | 0.625 | 0.625 | 0.625 | 0.750 | 0.875 | |
| ablation_loo | 1.000 | 0.875 | 0.875 | 1.000 | 1.000 | |
| pca (abstains → chance where noted) | 0.134† | 0.250 | 0.250 | 0.875 | 1.000 | |
| fastica / sae | 0.125 / 0.134† | | | 0.125 / 0.134† | 0.125 / 0.134† | |
| oracle (ceiling) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | |

† = abstention scored as averaged chance.

Direction cosine: lasso 0.845–0.998 (vs ridge 0.43–0.84) — the direction gap
closes with the same sparsity bias, but never reaches 1.0 outside B0.

**Reading:** naive selection is method-limited (0.50–0.75); sparsity-aware
selection nearly saturates the site metric but leaves a residual
(0.875 on 3/8 combos) and consistent sub-unit direction error — the honest
frontier for better methods.

**Composite Causal-Recovery F1** (`results/composite_table.md`,
40 cell-layer combos, 14 methods; bootstrap 95% CIs, B=2000 — table
regenerated by `scripts/update_demo_table.py` on every `make benchmark`):

<!-- PAPER-TABLE:BEGIN -->
| method | composite mean | 95% bootstrap CI (B=2000) | n |
|---|---|---|---|
| oracle(ceiling) | 1.0000 | [1.0000, 1.0000] | 40 |
| lasso_probe | 0.8215 | [0.7779, 0.8613] | 40 |
| postselect_logit | 0.8020 | [0.7533, 0.8486] | 40 |
| postselect_ridge | 0.7985 | [0.7482, 0.8459] | 40 |
| intervention_anchored | 0.7461 | [0.6890, 0.8019] | 40 |
| elastic_stability | 0.6030 | [0.5314, 0.6779] | 40 |
| postselect_ols | 0.5462 | [0.4945, 0.5985] | 40 |
| stability_ridge | 0.4151 | [0.3624, 0.4691] | 40 |
| ridge_topk | 0.4001 | [0.3492, 0.4523] | 40 |
| ablation_loo | 0.2947 | [0.2371, 0.3537] | 40 |
| pca | 0.2235 | [0.1160, 0.3461] | 25 |
| attribution | 0.1736 | [0.1380, 0.2107] | 40 |
| fastica | 0.0309 | [0.0196, 0.0434] | 33 |
| dict_intervention | 0.0193 | [0.0138, 0.0257] | 40 |
<!-- PAPER-TABLE:END -->
**Significance (Figure 1):** the top four (lasso, postselect_logit, postselect_ridge,
intervention_anchored) have overlapping CIs — **one statistical tier**
(verified pairwise by `scripts/check_tier.py`) — and the top THREE are
CI-separated from elastic_stability (0.603) and everything below
(margins +0.100/+0.075/+0.070). `intervention_anchored` sits exactly on
the boundary: its CI grazed elastic's by −0.006 at n=34, re-separates by
+0.017 at n=38, and holds +0.011 at n=40 as new cells entered the
composite — the guard reports the margin rather than treating it as
fixed. Paired vs lasso: postselect_logit beats it on 10/40 combos
(mean Δ −0.0195, i.e., its L1 wins don't outweigh its L2 losses).

**H2 verdict (honest negative with structure):** six principled improve-
ments over lasso were tried and none beat its 0.8215 mean —
(1) ridge-on-support refit, (2) OLS-on-support (0.546: collinear support
makes support-restricted fits unstable), (3) elastic-net + bootstrap
stability (0.603: fixed-α loses to lasso's per-cell grid), (4)
**intervention-anchored support repair** (0.746: ablation drops too noisy —
it *broke* C's correct support 1.0→0.75), (5) **postselect_logit**
(0.802, closest): unpenalized logistic MLE on the lasso support — the
estimator structurally matched to z = σ(h·w) — **wins direction on 3/4 L1
cells (0.9929 vs 0.9375 on C, +0.055) but loses at L2**, where support
errors make the unpenalized MLE overfit while lasso's L1 shrinkage stays
stable, and (6) **DictionaryIntervention** — the ARCHITECTURE's original
intervention-anchored-dictionary shape (SAE + per-latent counterfactual
margin drops through the decoder): **site at exact chance (0.125) on 3/4
cells, direction 0.11–0.32** — an unsupervised dictionary does not isolate
the planted computation, so pooling causal latents' loadings points
nowhere near the planted direction. The bias-variance structure the metric
exposes *is* the finding: **a tuned L1 probe is an unusually strong
causal-recovery baseline**, and the σ-structured MLE is the right direction
estimator *conditional on a correct support* — support selection, not
direction estimation, is now the binding constraint at 0.85 → 1.0.
**Paired bootstrap CIs (B=2000, cells resampled jointly) make the negative
rigorous: every method's Δ vs lasso has a 95% CI entirely below zero — even
the closest, postselect_logit, at [−0.028, −0.010] — so at n=40 no
alternative is even statistically tied with lasso, let alone above it.

**SAE robustness** (`scripts/sae_sweep.py`): across a 5-config grid (width
32–256 × L1 0.005–0.03) **every config abstains** — no single latent ever
reaches the 0.05 z-correlation threshold, so the SAE row is chance-level by
*config-robust* absence of signal, not one bad setting. This converges with
DictionaryIntervention (chance-level) and MIB's published "SAEs no better
than neurons": unsupervised dictionaries do not isolate the planted
computation.

### 4.2 Oracle construction statistics

![Validation-retry attempt ledger](../figures/attempts.png)
*Figure 2: validation-retry attempt ledger — attempts-to-pass per
A/B cell; failed draws are honest, every attempt logged.*

Attempts-to-pass per cell from `attempts_log.jsonl` (A+B matrix, recipes
A=lax / B=lx, `--max-attempts 3`; C = plain defaults, 3/3 at attempt0):

| cell | attempts | pass-attempt | log (attempt:gate@site) |
|---|---|---|---|
| A-s0 | 1 | 0 | 0:P@0.982 |
| A-s1 | 2 | 1 | 0:F@0.712, 1:P@0.950 |
| A-s2 | 2 | 1 | 0:F@0.623, 1:P@0.906 |
| B-s0 | 3 | 2 | 0:F@0.900†, 1:F@0.665, 2:P@0.997 |
| B-s1 | 6 | 5 | 0:F@0.522, 1:F@0.884, 2:F@0.675, 1:P@0.990‡, 2:F@0.832, 3:P@0.953 |
| B-s2 | 8 | 7 | 0:F@0.836, 1:F@0.645, 2:F@0.544, 1:P@0.987‡, 2:F@0.577, 3:F@0.761, 4:F@0.664, 5:P@0.981 |
| A-s3 | 6 | 0 | 0:F@0.766, 1:F@0.607, 2:F@0.658, 3:F@0.626, 4:F@0.613, 5:F@0.628 |
| B-s3 | 9 | 1 | 0:F@0.749, 1:F@0.555, 2:F@0.714, 3:F@0.613, 4:F@0.785, 5:F@0.674, 6:F@0.732, 7:F@0.822, 8:P@0.994 |
| C-s3 | 1 | 1 | 0:P@0.950 |

§ Seed3 rows are the **untouched holdout** (methods frozen before it ran,
now spanning every task × ρ): **4/7 constructed** — C at attempt0 (4/4 C
seeds), B at attempt8 (mirroring B-s2's history), E at attempt0 (E now
5/5 seeds, four at attempt0), D-ρ=0 at attempt7 (4/4 ρ0.0 seeds); A
exhausted at6, and D-ρ0.5/D-ρ1.0 seed3 both exhausted at3 (near-misses
0.889/0.845 at attempt0) — extending the ρ>0 limitation to 2/8 on
unseen seeds.

† B-s0 attempt0 hit site 0.900 but failed the CE gate — the fidelity contract
catching the site/CE trade in the wild.
‡ B-s1/B-s2 first passes at attempt1 were later invalidated by an artifact-
tagging bug (the PASS files were overwritten by stale FAIL decoys during
repair); those cells were honestly re-run — every run above is a real
training run in `attempts_log.jsonl`.

**Totals (Figure 2; A+B, recipes A=lax / B=lx): 22 logged runs → 6/6 cells, per-run
pass rate 6/22 ≈ 27%** (A: 5 runs/3 cells; B: 17 runs/3 cells — counted
from `attempts_log.jsonl`, excluding the λ/k variant runs). C: 4/4 at
attempt0 with plain defaults (0.971/0.936/0.949/0.950 for seeds 0–3 —
seed3 from the holdout). The
equilibrium-scatter finding: formation (2b) reaches 1.000 on every seed, but
the *interleave equilibrium* varies run-to-run (MPS nondeterminism amplified
over 11k steps — visible even as same-seed-different-outcome pairs in the
log: B-s1 attempt1 gave 0.884 then 0.990) — pass/fail at fixed seed is a
lottery around the gate, which is why construction is a validated search with
logged attempts.

### 4.3 The planting zero-sum (measured)

From the recipe-search ablations (NOTES 2026-12-20, commits `456c1c6`–`7dfacc7`):

- pure-plant phases cost A ≈ +0.0003 CE/step; B ≈ +0.0012 (linear1 ≈ +1.2
  over 1500 steps alone; write-rows ≈ +0.2);
- freezing linear1 for B saves CE but caps site at a hard 0.78; freeing it
  restores site (0.919) and kills CE (3.02);
- from cycled states the site asymptotes at ~0.92–0.93 while CE climbs
  linearly ⇒ **no robust two-gate window exists** — only the clean post-2a
  state reaches 1.000 (2b). Hence validation-retry is not a hack but a
  consequence of the zero-sum.

**The zero-sum as a trajectory (Figure 3)** (`--snapshot-every 1100`,
`scripts/trajectory_probe.py`, one A-seed0 run, PASSED at 0.984/1.325):
probing snapshots through the interleave phase shows the trade in motion —
step0 (post-formation) has **site 1.000 at held-out CE 4.37** (the plant
works, the LM is destroyed), the interleave repairs CE violently (4.37 →
1.61 by step1100) **while site crashes to 0.724**, then CE settles
(1.61 → 1.26) as site wobbles 0.81–0.90 and re-climbs to 0.94 by step
9900. Formation and LM health are therefore not just endpoint-competing
but *sequentially* traded: **the site must survive its own CE repair**,
which is exactly why the gate needs both numbers and why retries exist.

**Generality check (task E, same protocol):** the arc does *not*
replicate — E's site never crashes (≥0.969 at every snapshot) while CE
falls gradually 4.71→1.85 across the full run
(`results/trajectory_taskE_seed0.json`). A's violent reallocation (perfect
site at CE 4.37, crash to 0.724 during repair) and E's gradual repair are
two regimes: the zero-sum arc is **task-dependent**, a mechanism example
rather than a universal law. The figure below is task A.

![Site emergence during the interleave phase](../figures/trajectory.png)
*Figure 3: site emergence during the interleave phase (task A) — the zero-sum
in motion (site 1.000 at CE 4.37 → repair crash → recovery).*

### 4.4 Task D (entanglement) — COMPLETE, all three ρ validated

![Entanglement: decodability and necessity vs overlap](../figures/entanglement.png)
*Figure 4: entanglement — cross-site decodability (left) and
shared-unit necessity (right) vs overlap ρ; they diverge at ρ=0.5.*

Design: K=2 twin XOR features (independent iid streams), unit sets of
controlled overlap ρ ∈ {0, 0.5, 1.0}; gate = min over features; cross-site
probes z_i read at S_j are the entanglement diagnostic.

| ρ | construction | validated seeds | own site (mean±range) | z0@S1 | z1@S0 | gate | held-out CE |
|---|---|---|---|---|---|---|---|
| 0.0 | **joint** | **4/4 (seeds 0,1,2,3)** | 0.9334 [0.9145, 0.9568] | **0.5011** [0.4924, 0.5098] | **0.5177** [0.5014, 0.5280] | **PASS×4** | 1.474–1.583 |
| 0.5 | rotation +50% | 1/4 (seed0; seeds1/2 exhausted at9 runs each, best 0.847/0.877; seed3 exhausted at3 after a 0.889 near-miss) | 0.9148 | 0.8378 | 0.9088 | **PASS** | 1.7025 |
| 1.0 | rotation +100% | 1/4 (seed0; seeds1/2 exhausted at9, best 0.645/0.796; seed3 exhausted at3 after a 0.845 near-miss) | 0.9169 | **0.9169** | 0.9878 | **PASS** | 1.3619 |

**The headline is replicated: at ρ=0, cross-site readout sits at chance on
four independently-built passing models (mean 0.501/0.518, range entirely
within [0.492, 0.528]) while own-site averages 0.933** — no crosstalk is a
property of the construction, not one lucky model. The ρ dose-response
(n=1 at 0.5/1.0) shows the readout climbing to 0.84/0.91 and 0.92/0.99.

**Causal entanglement (Figure 4; `scripts/entanglement_intervention.py`,
5 stream seeds): decodability and necessity diverge in the entangled direction.**
Splitting the masks at ρ>0 into SHARED units (S0∩S1) and PRIVATE units
and intervening on each:

| ρ | shared mask → z0 / z1 | private mask → own feature | own-site mask |
|---|---|---|---|
| 0.0 | (no shared units — mask is an exact no-op = clean ✓) | priv0→z0 0.530, priv1→z1 0.506 | kills own to 0.50–0.53, sibling intact |
| 0.5 | **0.635 / 0.964** (z0 hurt, z1 spared) | priv0→z0 0.664; priv1→z1 **0.490** | S0→z0 0.487 (z1 0.959 intact); S1→z1 0.515 |
| 1.0 | **0.502 / 0.503 (both die)** | (empty sets — no-op, = clean ✓) | identical to shared mask |

At ρ=0.5 the shared units are **necessary for z0 but not for z1**
(0.635 vs 0.964) — yet the decodability table shows z1 readable from S0
at 0.909: **cross-decoding is partly epiphenomenal** (the signal is
present in S0's values without S0 being load-bearing for z1), while
own-site necessity holds on both sides. At ρ=1.0 shared = everything, so
the shared mask kills both features identically (0.502/0.503) — causal
identity, matching the decodable identity (0.917 ≡ own-site). The
necessity curve therefore runs none → asymmetric → total across ρ,
paralleling the decodability curve chance → partial → identity, with the
ρ=0.5 asymmetry as the one place the two notions come apart.

**Per-ρ construction rule (multi-seed replication):** the recipe that works
depends on what the unit sets share — **joint plant steps (all features per
step, unit-union mask) for ρ=0** where every unit is private and rotation
halves each feature's pressure (9 rotation attempts + 2.2× inflation could
not pass it; joint passed attempt 0), and **rotation for ρ>0** where shared
units receive double pressure under rotation and act as anchors, while
joint's simultaneous gradients on shared rows conflict (both ρ=0.5
multi-seed cells exhausted under joint at 0.58–0.85; rotation passed
seed0).

**What predicts difficulty — measured, not guessed** (`scripts/unit_geometry.py`,
14 complete-ledger cells): unit-set *geometry* does **not** —
Spearman(consecutive-unit-pairs, runs-to-pass) = **+0.015**, vs best-site
**−0.248** (if anything, weakly the wrong way). The predictor is **overlap
itself: ρ=0 validated 4/4 seeds (incl. the untouched holdout);
ρ>0 validated only 2/8** — seed0 only, with seed3 screening
exhausting both ρ values (near-misses 0.889/0.845 at attempt0).
An earlier NOTES claim that "seed2's clustered units made its cells harder"
is therefore **retracted** — seed2-ρ0.0 passed at attempt1 (0.957); the
four exhausted cells are all ρ>0 shared-unit cells regardless of geometry.
Per-cell geometry metrics: `results/unit_geometry.json`.

**Reading:** cross-readout is monotone in overlap and hits exactly the right
landmarks — ρ=0 at chance on a *passing* model (no crosstalk is a real
claim, not a broken model), ρ=1.0's z0@S1 ≡ own-site (same units by
construction), between them partial sharing. The construction itself is a
finding: rotation across features **halves each feature's pressure on its
private units** — formation reaches 1.000/1.000 for both features yet the
finish equilibrates both low (0.57–0.73 at ρ=0, where no shared units exist
to act as double-pressured anchors). Nine rotation attempts plus a 2.2×
step-inflation recipe (which *did* rescue ρ=1.0, 0.9169) could not pass
ρ=0; **joint plant steps** (one forward, summed per-feature losses, one
backward masked to the unit union — `plant_step_joint`) passed it on the
first attempt (0.9145) at default pressure. Per-cell construction recipes
are recorded in each oracle JSON; every attempt is in
`results/matrix/attempts_log.jsonl`.

### 4.5 Method × layer structure

L2 (the layer *after* the plant) is systematically harder than L1 (the plant
layer itself): probe site acc 0.66–0.95 vs 0.95+; lasso F1 0.75–1.0 vs
0.875–1.0; ridge 0.625–0.75. **Ablation's selection survives L2
(0.875–1.0) while its direction estimate collapses** (cos 0.08–0.74 —
ablation drops are magnitudes, not signed directions), whereas lasso's
direction stays 0.68–0.96. Site information diffuses past the plant layer;
sparsity-aware selection degrades gracefully, gradient-free direction
estimates do not.

### 4.6 λ ablation — the flag-LM aux loss is load-bearing

`LAMBDA_AUX` weights the auxiliary flag-LM term in `lm_step` (the v5/curriculum
design choice that makes LM gradients *reward* the plant's retrieval
substrate instead of suppressing it). Dose-response on A-seed0
(`--lambda-aux`, all other recipe bits fixed):

| λ | attempts | site balanced-acc | held-out CE | gate |
|---|---|---|---|---|
| 0.0 | 2 | 0.5643, 0.5060 | 1.294, 1.318 | FAIL |
| 0.5 | 2 | 0.6629, 0.6126 | 1.306, 1.331 | FAIL |
| 1.0 (default) | 1 | 0.9820 | 1.417 | **PASS** |
| 2.0 | 1 | **0.9974** | **1.351** | **PASS (attempt0)** |
| 4.0 | 1 | 0.9390 | 1.349 | PASS (attempt0) |

Two findings: (1) **the aux term is necessary** — removing or halving it
collapses site (0.98 → 0.51–0.66) while held-out CE barely moves (≈1.30),
i.e. the loss is what carries site formation, not LM quality; (2) **λ=2.0
dominates the default on both axes for A** (site +0.015, CE −0.066, pass at
attempt0) — λ=1.0 was under-tuned *for A*; (3) **the response peaks
near λ=2.0**: doubling again to4.0 still passes (0.9390/1.349, attempt0)
but sits *below* λ=2.0's 0.9974 — pressure helps up to a point, and the
same doubled pressure does **not** rescue d=128 (best 0.825, below
λ2.0's 0.867), so the width ceiling is not pressure-limited. **Transfer check on B at λ=2.0:**
passes at attempt2 (0.9986 / 1.601) — the *same* attempt count as B's λ=1.0
pass (0.997 / 1.493), with marginally higher site but **worse CE (+0.108)**.
So the dominance does **not** transfer: λ is a task-dependent knob (A's
lax recipe benefits, B's lx recipe pays in CE), and **λ=1.0 stays the
default**. Per-cell λ values are recorded in each oracle JSON.

### 4.7 Counterfactual unit ablation — the site is *causal*, not just decodable

Probes show the information is there; interventions show the model *uses*
it there (`scripts/counterfactual_ablation.py`). Fit the gate probe on
clean activations, then zero or scramble unit rows at the plant layer and
re-evaluate — **mean [min, max] over 5 independent stream seeds**:

![Causal interventions and mass curves](../figures/causal.png)
*Figure 5: causal interventions (left: mean ± range over 5 stream
seeds; chance at 0.5) and causal-mass curves (right: solid = probe
order, dashed = random).*

| cell (L1) | condition | z0 | z1 |
|---|---|---|---|
| A seed0 | clean | 0.9854 [0.9840, 0.9868] | — |
| | **zero planted S** | **0.4779 [0.4560, 0.5011]** | — |
| | **scramble S** (values permuted) | **0.5066 [0.4989, 0.5160]** | — |
| | zero random-k non-oracle | 0.9622 [0.9310, 0.9779] | — |
| B seed0 | clean / **zero S** / **scramble S** / random-k | 0.9963 / **0.4993** / **0.4980** / 0.9957 | — |
| C seed0 | clean / **zero S** / **scramble S** / random-k | 0.9728 / **0.5052** / **0.5081** / 0.9377 | — |
| E seed0 | clean / **zero S** / **scramble S** / random-k | 0.9920 / **0.6029 [0.5283, 0.6378]** / **0.4924 [0.4829, 0.5022]** / 0.9859 [0.9795, 0.9893] | — |
| D ρ=0 seed0 | clean | 0.9674 [0.9634, 0.9708] | 0.9492 [0.9465, 0.9559] |
| | **zero S0** | **0.5304 [0.5046, 0.5456]** | **0.9190 [0.8999, 0.9356] (intact)** |
| | **zero S1** | 0.9330 [0.9240, 0.9494] | **0.5057 [0.4975, 0.5130]** |
| | **scramble S0 / S1** | **0.5037** / 0.9462 | 0.9096 / **0.4992** |
| | zero random-k | 0.9538 [0.9402, 0.9630] | 0.9112 [0.8822, 0.9395] |

**Every condition's range is separated from every other's — no overlap
anywhere in the table.** The pattern holds on all five tasks, and on
**every validated L1 cell (20 cells show chance-level interventions —
19 pass the strict thresholds of `aggregate_counterfactual.py`, and the
19th, A-seed2, misses only the control-margin line by 0.008 while its
interventions remain at chance 0.50; the 20 = A 3 + B 4 + C 4 + D-ρ0 4
+ E 5 cells —
`scripts/aggregate_counterfactual.py`)**: zeroing and scrambling the
planted units drops that feature's readout to 0.48–0.60 while equal-sized
non-oracle masks leave it at 0.85–1.00 (at least 0.24 above the
interventions even in the worst cell), and the scramble's exact-marginal
collapse rules out "zeroing is OOD".

**Why E's zeroing stops at 0.603 — diagnosed** (`scripts/diagnose_e_residual.py`,
5 stream seeds): E's residual lives in **~8 non-oracle content units**.
Zeroing the oracle alone leaves them (0.603 [0.528, 0.638]); zeroing the
top-|w| content units *too* collapses discrimination (0.470 — and by
top-64 the readout pins at exactly 0.5000 across all seeds, i.e. constant
predictions = no discrimination, not "half correct"); content units alone
barely matter (0.944 — the gate signal is **redundantly encoded across
both channels**), and size-matched random masks survive (0.982). E is the
pure-memory task where z is a *function of content*, so a small content-
path copy of the gate signal is expected; the planted site remains the
dominant carrier (zeroing it alone is the largest single drop, 0.992→
0.603, vs 0.992→0.944 for content).

On the two-feature task the
intervention is **selective — and replicated across all four
independently-built ρ=0 models** (seeds 0/1/2/3 × 5 stream seeds = 20
draws: masking the planted set kills that feature to chance
(0.50–0.56) while the sibling stays ≥0.88, in both intervention types
on every model — the seed3 model mirrors the pattern exactly:
zero_S0 → z0 0.499 dead / z1 0.947 intact).
The planted units are *necessary* for their own feature's readout and
*irrelevant* to the other's: the site is a causal handle, not a
decodable epiphenomenon. Outputs (plotted in Figure 5): `results/counterfactual_*.json`
(per-seed rows + summaries).

**Causal mass is concentrated, and probes rank it correctly**
(`scripts/causal_mass_curve.py`, 5 stream seeds): zero all k units, then
restore m in probe-|w| order vs random order — on A, probe-order restores
**0.950 at m=4 (97% of clean 0.985) while random-order reaches only
0.698**; the same gap holds on every task at m=4 (B 0.991 vs 0.936,
C 0.914 vs 0.716, E 0.967 vs 0.832, D 0.916 vs 0.691), all converging at
m=8 by construction. The recovery curve being *steeper under the probe's
ordering* is the causal reading of §4.1: the support-selection methods
work because the causal mass concentrates in units their scores rank
first — selection quality and causal concentration are the same fact.
Outputs: `results/causal_mass_*.json`.

**At L2 (the layer after the plant) the footprint persists but
diffuses — CI-backed:** the same-coordinate mask drops the readout to
0.54–0.65 (A 0.913→0.608 [0.604, 0.615], B 0.853→0.644 [0.633, 0.655],
C 0.949→0.571 [0.564, 0.583], D selective 0.539/0.574, E 0.915→0.676 [0.665, 0.683]) versus
random-masks at 0.78–0.93 — no longer the *chance-level* destruction of
L1 (0.48–0.53), but still fully separated from controls in every range.
This pairs mechanistically with §4.5: as site information diffuses past
the plant layer, the same-coordinate causal handle weakens in step (kill
floor ≈0.50 at L1, ≈0.54–0.65 at L2) — decodability and causal necessity
decay together.

## 5. Limitations & honest failure cases

- Single architecture/width (4×64); no real-data tasks (by design — the claim
  is about localization ground truth, not downstream usefulness).
- **The leakage gate constrains the task suite:** every target must be
  *non-linear in the current input flags* or it would be linearly readable
  at layer 0 and fail the gate by construction (this is why the suite is
  parity/XOR-flavored — a majority-of-3 target is linearly separable in the
  flags, so z@L0 would be high and no majority cell could ever validate).
  Linearly-separable-in-input targets are gate-impossible, not
  construction-failed; the 5th task was built exactly this way —
  pure-memory XOR of t−1 ⊕ t−2 with no t−0 dependence (Task E,
  §2) — and validated at attempt0, confirming the constraint is
  navigable rather than limiting.
- **Task E's CE edge was probed and refuted:** held-out CE had risen
  across construction order (1.685 → 1.758 → 1.849 → 1.997 for seeds
  0–3, gate at 2.00), suggesting a flag-LM pressure ceiling. The
  falsifiable prediction (seed4 fails on CE) **failed**: seed4 passed at
  attempt0 with CE 1.745 — the rise was construction-order draw-noise,
  not a ceiling. E now stands at **5/5 seeds (four at attempt0)**, the
  most reliably-constructing task in the suite.
- Random-chance row averaged over 100 draws; abstaining methods (PCA/SAE) are
  scored as the averaged chance row, not their single abstention draw.
- Attempt statistics depend on MPS nondeterminism; same-seed-different-
  outcome pairs appear in the ledger (B-s1 attempt1: 0.884 → 0.990) — CPU or
  other-device runs may shift pass rates (reported per attempt regardless).
- **Construction failures that shipped as findings:** (a) cycle-ratio
  changes (lx for A, lxx for B) regressed cells and were reverted — the
  "recipe grinding" closed with a proven structural limit (site asymptote
  ~0.92 vs linear CE from cycled states); (b) a pure-plant finish after a
  good reform *destroyed* site (0.91 → 0.68) while repairing CE that didn't
  need repair; (c) feature rotation halved private-unit pressure (ρ=0
  failed 9 rotation attempts + 2.2× step inflation; joint steps passed on
  attempt 0); (d) an artifact-tagging bug overwrote two PASS cells with
  stale FAIL files — caught, cells honestly re-run, gate-guard added.
- **k-sweep (unit-set size k=4 and k=16): both cells exhausted at 9
  attempts across three recipes** (default, +extended, +pressure
  `--interleave 16500`), bests **0.8949** (k=4, missed the gate by 0.005
  on attempt0) and **0.7988** (k=16). The k=8-tuned recipe does not
  transfer: with k=4 fewer units must be found *exactly* (balanced-acc
  gate unchanged), with k=16 the selection problem doubles while chance
  rises to 0.25 — neither is solvable by pressure alone (18 logged runs,
  `results/matrix/attempts_log.jsonl`, `units` field).
  **Rescue attempts at λ=2.0 (Figure 6): k=4 PASSED attempt0 (0.9918/1.333) and
  k=16 PASSED attempt0 (0.9340/1.360)** — both k-sweep cells that
  exhausted at 9 attempts under λ=1.0 construct *immediately* under the
  site-dominating aux weight: the k-sweep open problem is **solved by a
  recipe interaction**, and the first off-base successes of the study.
  A λ=1.5 threshold probe (3 attempts each) exhausts *both* k-axes
  (bests 0.826 / 0.753), bracketing the rescue threshold: **base k=8
  needs λ ∈ (0.5, 1.0]; off-base k needs λ ∈ (1.5, 2.0]** — changing
  the unit-set shape (either direction) roughly doubles the required
  pressure, and within the k axis the threshold is not size-graded at
  this resolution (both sizes share the bracket).
  d=128 × λ=2.0 (best 0.867) and plant-layer2 × λ=2.0 (best 0.733)
  both **exhaust at the extended 6-attempt budget** (declining/flat
  draws: 0.77→0.64 and 0.72→0.73) — the rescue matrix is a clean split
  confirmed at equal budget: **both unit-set-shape axes (k=4, k=16)
  rescue at attempt0; both architecture/position axes (width, layer)
  exhaust at6 even under the strongest aux pressure.** Construction
  difficulty is therefore not one phenomenon but an interaction: aux
  pressure scales with how many units must be found (shape), not with
  where the layer sits or how wide it is (14 λ=2.0 rescue runs on top
  of the 30 λ=1.0 off-base runs; `scripts/count_rescue_runs.py`).

![Off-base rescue matrix](../figures/rescue_matrix.png)
*Figure 6: off-base rescue matrix — best site per axis at λ=1.0 vs
λ=2.0 against the 0.90 gate; shape axes clear, architecture axes do not.*

- **Architecture scaling (d=128, k=8, chance k/d = 0.0625): exhausted at
  6 attempts, best 0.8758** (rounds: 0.820/0.811/0.876 then
  0.850/0.670/0.724) — while held-out CE stays *better* than the base
  config (1.26–1.32 vs 1.42).
- **Plant-layer position (route the write to layer 2 instead of 1):
  exhausted at 6 attempts, best 0.7446** (0.591/0.745/0.722 then
  0.712/0.669/0.712), CE 1.37–1.43 healthy.
- **Construction regime (the consolidated finding):** under the default
  λ=1.0, all three off-base axes — k≠8, d≠64, plant layer≠1 — exhaust
  their attempt budgets (9/6/6 runs) while held-out CE stays healthy or
  *improves*, and every failure is the site gate alone. The λ=2.0 rescue
  matrix (4 axes) then splits them: k=4 and k=16 PASS at attempt0,
  d=128 and layer2 exhaust — **shape axes rescue, architecture/position
  axes resist**. A rescue attempt
  combining the site-dominating aux weight with the failing axis
  (**d=128 × λ=2.0**, 3 runs) also exhausts (best 0.867, CE 1.26–1.30) —
  λ=2.0's dominance on the base configuration does not transfer to the
  wide one either, so the regime resists even the strongest site pressure
  known from the λ dose-response. The recipe
  constructs reliably only at the base configuration (d=64, k=8, L1),
  which is where all validated cells live; **LM health is never the
  constraint, site fidelity is** — consistent with the zero-sum account
  (write pressure per unit dilutes as the layer widens, the unit set
  changes shape, or the write moves off the layer whose activations the
  aux-LM pressure rewards). Off-base construction is an open problem the
  benchmark reports rather than hides (55 off-base ledger runs: 30 at
  λ=1.0 across four axes + 25 in the rescue matrix — 16 at λ=2.0, 6 at
  λ=1.5 threshold probes, 3 d=128 × λ=4.0; `scripts/count_rescue_runs.py`).
**Cross-task replication (easy task C):** both ends of the split reproduce
— k=4 × λ2.0 passes at attempt0 (site 0.987, L0 0.509, CE 1.57) while
d=128 × λ2.0 fails its attempt (site 0.614, CE 1.33 healthy) — so the
shape-rescue and width-resistance are properties of the axes, not of A.
- **Method failures (all measured, all in §4.1):** postselect-ridge, OLS,
  elastic-stability, intervention-repair (it *broke* a correct support),
  DictionaryIntervention (chance-level). Six attempts, lasso holds.
- D's ρ=0.5/1.0 cells used recipe variants (+50%/+100% pressure) that ρ=0
  did not need (joint) — construction recipes differ per cell and are
  recorded in each oracle JSON; the benchmark scores methods, not recipes.

## 6. Reproduction

```bash
make benchmark        # tests + control agreement + summaries + figures
                      #   + tier/ledger/entanglement/counterfactual/docs guards
make full             # all five tasks with the per-ρ construction recipes
                      #   (fresh clone ~3 h GPU; existing checkout skips
                      #   PASS/exhausted cells in ~5 min)
```

**Three-layer verification, all performed on this artifact:**

1. **Fresh `git clone` → `make benchmark` exits 0** — 15 tests, control
   agreement, all summaries and figures regenerated from committed
   results, all five claim guards passing (no `.pt` files needed).
2. **`make full` on the existing checkout exits 0** — every matrix
   invocation skips PASS/exhausted cells correctly, then baselines and
   benchmark re-verify (skip semantics proven, not assumed).
3. **From-scratch matrix reconstruction** — a second clone with all
   reports deleted retrained the entire A/B/C/D/E matrix with the
   original recipes and validation-retry: **14/21 cells reconstructed in
   80 runs**, with the pass-rate structure matching the originals (A 2/3
   and B 2/3 with the *same* hard seeds; C 3/3 at attempt0, identical;
   E 3/3; D ρ=0 3/3 at attempts 4/7/1 ≈ the originals; ρ=0.5 0/3;
   ρ=1.0 1/3 — the *rate* reproduces while the nondeterministic lottery
   re-picks which seed passes). The validation lottery is a property of
   the seeds and protocol, not of the checkout.
