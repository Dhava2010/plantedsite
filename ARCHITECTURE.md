# PlantedSite — Architecture

**Chosen option:** R4 (of 7 advocated options, compared 2026-12-20).
**Mission:** one elite, research-grade passion project, built autonomously over one week (2026-12-19 → 2026-12-26) for a high-school college portfolio. Zero human verification anywhere — every number is produced by a script.

## 1. The claim (falsifiable)

We introduce **PlantedSite**: tiny transformers trained with *training-time-planted* features whose exact causal **layer / unit / direction** is logged as ground truth, together with a new **Site–Direction Disentanglement Gap (SDG)** metric that separates "found the right direction" from "found the right causal site".

Headline hypotheses (pre-registered):

- **H1 (the gap):** standard SAE and linear-probe baselines reach ≥ 0.9 directional recovery (Hungarian-matched cosine / MCC) while scoring ≤ 0.5 causal-site recovery F1 on the same models → SDG ≥ 0.4.
- **H2 (our method):** intervention-anchored dictionary learning (SAE loss + automated counterfactual intervention-consistency) improves causal-site recovery F1 by **≥ 15 absolute points** over SAE, probe, ICA and attribution-patching baselines, across ≥ 3 planted tasks.

Both can fail. If H1 fails, that is a finding (the gap does not exist on these models — reported with the full matrix). If H2 fails, the benchmark + metric + negative result still ship.

> **Day-2 empirical status (2026-12-20, see NOTES + docs/PAPER.md):** H1's
> original form is *partially rejected and reframed*: the naive gap exists
> (ridge_topk site F1 0.50–0.75 with direction 0.43–0.89) but is
> **method-limited, not information-limited** — L1-probe selection reaches
> site 0.875–1.000 / direction 0.845–0.998 and ablation reaches 0.875–1.000.
> The honest frontier is the residual (0–0.125 site, sub-unit direction) plus
> entanglement confusability (ρ=0.5 cells dip lasso below 1.0). H2's target
> bar is therefore re-registered as **beating lasso_probe on site F1 ×
> direction cosine jointly across cells** (never the stale ≥15pts-over-SAE).
> Also measured: planting itself is a zero-sum (site storage ≡ CE damage in
> `linear1`/write-rows), so oracle construction ships as validation-retry with
> a logged attempt ledger (per-run pass ≈ 27% A+B over 22 runs,
> 100% C).

> **Day-4→6 empirical status (2026-12-22, updated through 12-25):** **H2's verdict is in — the bar
> is NOT met: six principled attempts (ridge/OLS refits, elastic+stability,
> intervention-anchored repair, σ(h·w)-MLE postselect, dictionary
> intervention) none beat lasso's 0.8215 composite at n=40** (top tier of four
> statistically tied; support selection is the binding constraint 0.85→1.0)
> — shipped as the structured negative §4.1/§4.7 of PAPER. Beyond the
> registered hypotheses: (a) **the site is now causally validated** —
> zero AND distribution-preserving scramble interventions drop the readout
> to chance — zeroing on four of five tasks (E stops at 0.603, diagnosed
> ~8 content units; its scramble does reach 0.492), scramble on all five
> (20 validated L1 cells) with non-overlapping
> 5-seed CIs, feature-selective on D, diffusing at L2, and a causal-mass
> curve (probe top-4 restores 97% vs random 71%); (b) ρ=0 entanglement
> replicated 4/4 seeds (cross-readout 0.501/0.518 vs own 0.933);
> (c) Task E (pure-memory XOR) constructed attempt0 and holds both evidence
> lines; (d) ablations — the matrix is COMPLETE: λ aux-loss load-bearing
> (dose-response); the three construction-regime axes k≠8 / d≠64 /
> plant-layer≠1 all exhaust under λ=1.0 (9/6/6 runs, healthy CE — **LM
> health is never the constraint, the site gate is**), and a λ=2.0 rescue
> matrix splits them: **k-axes pass at attempt0 (shape rescues),
> d/layer exhaust (architecture/position resist)**; geometry does NOT
> predict difficulty (ρ does);
> (e) control agreement 28/28, tests 15/15 (incl. the untouched seed3
> holdout: 4/7 cells constructed with methods frozen — ρ=0 now 4/4
> seeds, E 5/5),
> `make benchmark` GREEN (now with 5 claim-class guards: tier, ledger,
> entanglement, counterfactual, docs-consistency).

## 2. Why this is novel (prior-art scan, 2026-12-19/20)

| Work | What it has | What it lacks vs us |
|---|---|---|
| SAEBench (arXiv 2503.09532) | 8 SAE metrics incl. disentanglement | All *proxy* metrics (probes, MCC on labels); no planted internal ground truth; SAEs only |
| Unified SDL Bench (arXiv 2512.05534) | Synthetic benchmark, known dictionary, shows 0% recovery for standard SDL | Ground truth lives in the **data**, not in a trained model's causal computation; dictionary learning only |
| Sanity Checks for SAEs (2026) | Data-level synthetic ground truth vs random baselines | Same data-level design; no trained-model planting, no site metric |
| **SAGE (arXiv 2410.07456) + Are SAE Benchmarks Reliable? (2605.18229) (refresh #3, 2026-12-24 — CITED)** | Scalable ground-truth evaluation of SAE reconstruction/recovery; benchmark-reliability critique | Specified/synthetic data-level features, not planted in a trained LM; scores SAE recovery, not site × direction for the probe family behind a fidelity gate (our SAE row abstains — convergent skepticism, opposite direction) |
| Sparse Transformer testbed (arXiv 2610.19907) | TopK-sparse LM with quasi-ground-truth units | Ground truth is *emergent* (auto-interp judged), not planted-and-logged |
| Gradient Routing (arXiv 2410.04332) | Forces computation into designated regions during training | The enabling mechanism — never used as an evaluation oracle |
| RAVEL (arXiv 2402.17700) | Controlled attribute ground truth | Ground truth is in input text/labels; disentanglement score conflates direction-finding with causal localization — exactly what SDG separates |
| Attribution Patching (Syed/Rager), RelP (arXiv 2508.21258) | Circuit-localization methods | Evaluate against activation patching = circular oracle (their own intervention framework defines truth) |
| ConceptLab (github.com/juliarozanova/conceptlab) | Ground-truth benchmark via synthetic data-generator interventions | Ground truth lives in the *data generator*, not planted inside a trained model's computation |
| "Automated interpretability metrics do not distinguish trained…" (ICLR 2026) | Shows SAE auto-interpretability scores are similar for random vs trained transformers | Motivation (current eval is broken); no planted oracle, no site metric |
| From Isolation to Entanglement (Mueller et al., arXiv 2512.15134, ACL 2026) | PCFG dataset with concept labels; SAEs at a fixed layer; real steering interventions scoring selectivity/independence (ΔLogOdds) | **Closest in spirit — deep-read DONE 2026-12-20: ground truth is dataset-level labels ("the word plant never appears"); SAE layer is an experimental constant, never predicted; scores direction/behavior recovery, never WHERE. Its axis is correlational-vs-interventional — ours is direction-vs-site; must cite and distinguish.** |
| **Specialist Mediators (arXiv 2611.39963, mid-week refresh 2026-12-21)** | **Planted ground truth in trained models** — synthetic 4-layer transformer where3 fine-tuned *heads* are the known mediator set; patching/magnitude/greedy/random scored by Jaccard@k + AURC; Pythia real-LM follow-ups | **NEAREST NEIGHBOR — must cite.** Plants at HEAD granularity (3 of408 components, parameter-space fine-tuning), scores only *patching-family* selection, **no unit-level site, no direction recovery, no probe/SAE/ICA family, no LM-fidelity gate**; containment ≠ validated site (their own text: planted sets contain suppressor latents, sufficiency non-unique). Our axis (site F1 × direction for the diagnostic family, unit granularity, gated oracle) remains unclaimed. |
| **InterpBench / TracrBench / Bose-2026 (refresh 2026-12-22 — CITED, was a miss)** | Ground truth by SPECIFICATION: semi-synthetic transformers trained to encode known circuits (node/edge AUROC), RASP-compiled weights, analytically-specified architectures (Hopfield/SDM) | Mechanism compiled into architecture/data, not planted during ordinary LM training; component (head/edge) granularity, no unit-site × direction for the probe family, no LM-fidelity gate, no entanglement axis |
| **GRAFT (arXiv 2610.17062, NeurIPS 2026, refresh 2026-12-22)** | Gradient routing to sacrificial ADAPTER params for behavior removal (unlearning) | Routing as a tool, not a localization benchmark; no site/direction scoring, no planted feature, no method family |
| **TopKLoRA planted circuits (arXiv 2610.32866, refresh 2026-12-21)** | Gradient routing (Shilov et al.) confines a backdoor to the first d adapter *latents*; circuit containment measured vs the routed set; unrouted-twin controls | Plants in **adapter parameter space** (latents of LoRA modules), metric = containment share of verified circuits, **no site F1/direction for activation-space methods, no probe family, no SDG**; validates circuits, doesn't benchmark localization methods. |

**Deep-read verdict (2026-12-20, subagent, full-text fetch of all three) → REFRESHED 2026-12-21:** the original three are `scooped: false` on all axes (PCFG labels / synthetic data generator / toy-MLP input features — all data-level). **The mid-week refresh found two works that DO plant in trained models (Specialist Mediators: fine-tuned heads; TopKLoRA: routed adapter latents) — the "nobody plants" claim is DEAD and must never be used.** What survives, precisely: **no work scores unit-level site F1 + direction recovery for the diagnostic method family (probe/SAE/ICA/attribution/ablation) behind an LM-fidelity gate** — Specialist Mediators is head-granularity + patching-family only; TopKLoRA is adapter-latent containment. Position accordingly: cite both as nearest neighbors; our axes are granularity (units of one layer), method family (the diagnostic probes, not interventions-as-oracles), and the direction-vs-site decomposition with the composite score. Scoop risk remains *framing*: cite Mueller et al. (ACL 2026), ConceptLab, Specialist Mediators, TopKLoRA explicitly.

Re-verification pass 1 (2026-12-20 00:26): fresh web/arXiv searches for planted-site benchmarks and "site-direction disentanglement" found **no work planting-and-logging causal sites inside trained models to score the method family, and no directional-vs-site metric**. Gap holds; three additions above to cite.

**The gap:** nobody has planted-and-logged causal sites inside *trained* models to score the full method family (SAE vs probe vs ICA vs attribution), and nobody separates directional recovery from causal-site recovery. The differentiation rests on trained-model planting + the SDG metric + shipping a method (not just a benchmark). **Day-1 includes a fresh re-verification of this gap before any code commits the claim.**

## 3. System design

```
src/
  plant/      gradient-routing planting + training loops; plant-fidelity gate (>=90% site purity)
  tasks/      as-built: A-E (see PAPER §2) — two-stream XOR, parity-3, cross-stream,
              twin/overlap-ρ, pure-memory XOR; the Day-1 angle sweep {15,45,90}°
              became the unit-set overlap sweep ρ ∈ {0, 0.5, 1.0}
  oracle/     ground-truth JSON per model: planted directions, (layer, unit) sites, causal readout heads
  baselines/  ridge probe · TopK/ReLU SAE (L0 sweep) · whitening+FastICA · PCA · attribution patching
              controls: activation patching (upper bound, labeled), random direction/unit (must ~0)
  metrics/    directional recovery (Hungarian-matched |cos|, MCC) · site F1 · site AUROC ·
              intervention fidelity · SDG (= directional − site) · composite Causal Recovery F1 · cost
  methods/    intervention-anchored dictionary learning = SAE loss + counterfactual consistency
  eval/       scoring harness; unit tests: perfect method scores 1.0, random scores ~0
scripts/      make-benchmark pipeline: every table regenerated from raw JSON in one command
```

**Design rules**
1. The oracle is written by the *training script* — no evaluated method can contaminate it.
2. Score every method **only** against planted ground truth; activation patching is reported separately, never used as the oracle (kills circularity).
3. Negative controls are mandatory: random labels / random sites must collapse to chance; random direction/unit must score ~0.
4. Data-level control benchmark (known generating dictionary) must agree with prior-art-style results → proves the metric is not rigged.
5. Plant-fidelity gate: models below 90% site purity are discarded and retrained; fallback = direct weight-injection planting (ground truth by construction).

## 4. Execution & compute

- **Mac (this machine):** primary dev + training (sub-1M-param transformers — minutes each on CPU/MPS).
- **`ssh lap`** (Debian, 8 cores, 23 GB): seed/ablation sweeps in parallel.
- **`ssh pc`** (GTX 1060): optional extra-seed farm only; **no result depends on it** (sm61, no FlashAttention).
- Everything reproducible: `make benchmark` regenerates every table/figure from raw JSON (verified exit-0 on a fresh clone).

## 5. Statistics

As-run: 5 tasks × up to 5 seeds × ρ ∈ {0, 0.5, 1.0}; bootstrap 95% CIs
(B=2000); paired significance on method-vs-baseline deltas; pre-registered
thresholds (H1, H2) — no post-hoc metric shopping; ablation matrix
COMPLETE (λ dose-response incl. 1.5/4.0 probes, k ∈ {4,8,16}, d ∈ {64,128},
plant-layer ∈ {1,2}, ρ, seeds, geometry — see PAPER §4.6/§5).

## 6. Risk register

| Risk | Route |
|---|---|
| Claim already scooped | Day-1 re-verification; pivot within R4 space (metric-only or benchmark-only contribution) |
| Gradient-routing planting not localized | Plant-fidelity gate + weight-injection fallback |
| Our method misses +15 pts on site F1 | Pre-registered; fallback = benchmark + SDG metric + honest negative finding |
| SAEs trivially win everything → gap vacuous | Entanglement-angle + overcompleteness sweeps stress exactly this; if gap never appears, that IS the falsifiable outcome |
| "Just a benchmark" critique | Method + metric ship as first-class artifacts, not appendix |
| Circular evaluation | Rule 2 above — score only against planted truth |

## 7. Week plan

- **Day 1** — prior-art re-verification; scaffold; synthetic task generators + training loop; gradient-routing planting verified (fidelity ≥ 90%).
- **Day 2** — train full matrix (3 tasks × 3 angles × 3 seeds); oracle JSON format; unit tests (perfect = 1.0, random ≈ 0).
- **Day 3** — baselines (probe, SAE, FastICA, PCA, attribution patching) + Hungarian scoring; first baseline table.
- **Day 4** — formalize SDG + composite F1; validate on data-level control benchmark.
- **Day 5** — intervention-anchored dictionary learning + ablation (loss on/off); full matrix run.
- **Day 6** — statistics pass: seeds, CIs, significance, failure cases; `make benchmark` green.
- **Day 7** — package: clean repo, one-command reproduction, paper-style writeup, README with headline numbers, recorded demo.
