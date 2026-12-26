# PlantedSite — Closing Summary (week of 2026-12-19 → 12-26)

**What this is, in one paragraph.** PlantedSite is a research artifact asking:
*can a method recover a feature's ground-truth site — which units it lives in —
and its direction, in a language model, when you know the answer by
construction?* The ground truth is planted during ordinary LM training by
constraining only where the gradient may write (gradient routing to a named
unit set), with a fidelity gate proving the LM survived. Five oracle tasks
(A–E), a method ladder of 14 diagnostic/localization methods, and five
claim-class guards enforce every headline number. The prior-art gap —
unit-level site × direction for the method family behind an LM-fidelity
gate — survived four fresh literature refreshes (2026-12-21, 12-22,
12-24, 12-25; #4 found nothing new) and was strengthened by each
(InterpBench/TracrBench and the SAE ground-truth family were found and
cited mid-week).

## The evidence (all script-generated; see docs/PAPER.md for citations)

- **28/28 control agreement** (every validated cell: flags readable at L0,
  oracle z at chance at L0, site readable, no direction leak, site beats L0
  by ≥0.15), **tests 15/15**, `make benchmark` GREEN with five claim guards
  (tier, ledger, entanglement, counterfactual, docs-consistency).
- **Methods ladder / composite (n=40 cell-layer combos, bootstrap CIs):**
  lasso 0.822 [0.778, 0.861] leads a four-method statistical tier; the top
  three are CI-separated from elastic (0.603) and below; intervention_anchored
  sits on the boundary (−0.006 at n=34, +0.017 at n=38, +0.011 at n=40 —
  reported as a margin). **H2 verdict: six principled attempts failed to beat lasso** —
  support selection, not direction, is the binding constraint; paired
  bootstrap CIs (B=2000) put every alternative significantly below lasso
  (closest: postselect_logit [−0.028, −0.010]).
- **Entanglement is a construction property:** at ρ=0 the cross-site readout
  is chance on **four independently-built models** (0.501/0.518 vs
  own-site 0.933); ρ=0.5 gives 0.84/0.91, ρ=1.0 identity. The causal
  version (shared-unit masks) shows decodability ≠ necessity at ρ=0.5.
- **Causal counterfactuals on all 20 validated L1 cells** (19 strict PASS
  + A-seed2's benign control-margin miss): zeroing or
  scrambling the planted units drops that feature to 0.48–0.60 while
  equal-sized non-oracle masks hold 0.85–1.00 (E's 0.60 end is diagnosed —
  ~8 content units carry it, PAPER §4.7); the scramble (exact marginal,
  destroyed code) reproduces the collapse, ruling out OOD; D's selectivity
  replicates across four models (20 stream-seed draws). L2 shows diffusion.
- **Zero-sum trajectory (task A):** formation ends at site 1.000 / CE 4.37; CE repair
  crashes site to 0.724; recovery to 0.94 — the site must survive its own
  CE repair (why the gate needs both numbers). E's own trajectory never
  crashes (site ≥0.969, CE 4.71→1.85 — the arc is task-dependent,
  PAPER §4.3).
- **Ablation matrix complete:** λ aux-loss load-bearing (dose-response
  peaking at λ≈2 — λ=4.0 passes but sits below it, and doubled pressure
  does not rescue the width axis);
  off-base axes k≠8, d≠64, plant-layer≠1 all exhaust under λ=1.0 with
  healthy CE — LM health is never the constraint, the site gate is — and a
  λ=2.0 rescue matrix splits them cleanly: **both k-axes pass at attempt0
  (shape rescues; a λ=1.5 probe brackets the rescue threshold at
  (1.5, 2.0] vs base k=8's (0.5, 1.0] — a shape change doubles the
  required pressure), d=128 and layer2 exhaust even at λ=4.0
  (architecture/position resist)**; geometry does not predict difficulty
  (ρ does).
- **Untouched seed3 holdout (methods frozen, every task × ρ): 4/7 cells
  constructed** — C at attempt0 (4/4 seeds), E at attempt0 (now 5/5),
  B at attempt8, D-ρ0 at attempt7 (4/4); A-s3 exhausted at6 and both
  ρ>0 seed3 cells exhausted at3 (near-misses 0.889/0.845).
- **Three-layer reproduction:** fresh clone → `make benchmark` EXIT:0;
  `make full` skip-semantics EXIT:0; **from-scratch rebuild of the whole
  matrix: 14/21 cells in 80 runs with the pass-rate structure matching the
  originals** — the validation lottery belongs to the seeds and protocol,
  not the checkout.

## How to look at it

1. **Paper:** `docs/PAPER.md` (6 sections, 6 captioned+referenced figures) —
   or `docs/PAPER.pdf` for reading (16 pages, same content, rendered).
2. **Demo:** `docs/DEMO.html` (+ `docs/demo_recording.mp4`, 14 s scroll).
3. **README:** headline numbers + one-command reproduction.
4. **Verify:** `make benchmark` (exits 0 on a fresh clone — proven).

## Honest open problems (documented, not hidden)

- Off-base construction at the *architecture* axes (d≠64, layer≠1)
  remains unsolved under every tried recipe (55 off-base ledger runs,
  all with healthy CE — the rescue matrix splits the axes: k passes at
  attempt0, width/position exhaust at6, and λ=4.0 double-pressure on
  width also exhausts; both ends reproduce on easy task C — k4 passes
  attempt0, d128 fails attempt0).
  The k≠8 axis is solved (λ=2.0, attempt0 both sizes, tasks A and C).
- ρ=0.5/ρ=1.0 pass only seed0 (2/8 seeds total — seed3 screening
  exhausted both ρ with near-misses 0.889/0.845) — reported as-is.
- A-s3 holdout exhaustion; the composite's intervention↔elastic boundary
  moves with n (reported as a margin).
- The residual 0.82 → 1.0 gap in composite recovery (support selection).
