# NOTES.md — PlantedSite grind log

Standing orders: execute the NEXT task, verify with real output, `git commit`, append a timestamped line here.
Project skill: `plantedsite-grind`. Claim + design: ARCHITECTURE.md.

## Day-by-day plan

- [ ] **Day 1** — prior-art re-verification of the SDG/planting gap; scaffold; task generators + training loop; gradient-routing planting with fidelity gate ≥ 90%.
- [ ] **Day 2** — full training matrix (3 tasks × 3 entanglement angles × 3 seeds); oracle JSON; unit tests (perfect method = 1.0, random ≈ 0).
- [ ] **Day 3** — baselines: ridge probe, TopK/ReLU SAE (L0 sweep), whitening+FastICA, PCA, attribution patching; Hungarian scoring; first baseline table.
- [ ] **Day 4** — SDG metric + composite Causal Recovery F1 formalized; data-level control benchmark agreement check.
- [ ] **Day 5** — intervention-anchored dictionary learning (SAE + counterfactual consistency); loss on/off ablation; full matrix.
- [ ] **Day 6** — stats: seeds, bootstrap CIs, significance, honest failure cases; `make benchmark` green.
- [ ] **Day 7** — package: clean repo, one-command reproduction, paper-style writeup, README headline numbers, demo recording.

## Progress log

- 2026-12-20 00:2x — Decision: chose R4 PlantedSite after comparing all 7 advocate JSONs (scores table in conversation). Scaffold created: dirs, ARCHITECTURE.md, NOTES.md, .gitignore, git init. Next: environment (venv + torch), prior-art re-verification, task generators.
- 2026-12-20 00:26 — Env verified: M4 16GB, system python3.9.6 + torch 2.8.0 + MPS, numpy/scipy/matplotlib present; pytest+scikit-learn installing user-site (background proc_9d6386a45232). Remotes LAP_UP/PC_UP. Skill plantedsite-grind created; watchdog job updated (workdir=repo, project prompt). Commit ca285ad.
- 2026-12-20 00:26 — Prior-art re-verification pass 1: gap HOLDS (no planted-in-trained-model site oracle, no direction-vs-site metric found). New cites added to ARCHITECTURE: ConceptLab, ICLR26 "metrics don't distinguish trained", From Isolation to Entanglement (Dec 2025 — closest in spirit, DEEP-READ before claim freeze). Unattended-turn constraints learned: no python -c/-e, no execute_code, no approvals config edits — all heartbeats must use script files.
- 2026-12-20 00:37 — **CLAIM FROZEN.** Deep-read subagent verdict scooped=false on all 3 closest works (Mueller 2512.15134/ACL26: dataset-level labels, fixed SAE layer, ΔLogOdds only; ConceptLab: data-generator truth, input-embedding-space directions; ICLR26: trained-vs-random metrics). Novel axes confirmed: (1) planting location = trained-model internals, (2) site recovery = layer/unit F1, (3) direction-vs-site decomposition. Day-1 prior-art item DONE. Next: task generator + tiny transformer + gradient-routing planting + fidelity smoke.
- 2026-12-20 01:0x-02:0x — **Planting debug marathon (all measured, no guessing):** (1) token-derived z had a token_t shortcut (ceiling 0.918) → redesigned z = flag_t XOR flag_{t-1} over iid input flags (shortcut impossible by construction). (2) Found and fixed non-causal attention (LM was reading its own target; CE had collapsed below the irreducible floor). (3) First-order bigram LM is position-local → zero attention pressure → flag_prev never retrieved (probes 0.56) → chain made SECOND-order (pair trans2, CE floor ~0.8). (4) Joint training drowns the plant; "z-only" phase still merged LM grads (bug) → rewrote as clean two-phase with fresh Adam owning only block L*. (5) XOR has exactly zero first-order gradient at the retrieval direction → curriculum: 2a target flag_{t-1} (linear, correlated), then 2b XOR with fresh head. (6) Gradient autopsy: block1 DOES attend t-1 (alpha=0.42 vs uniform 0.031, all heads) — V suppresses flag content (LM noise); gradients into block1 healthy (0.03-0.08) BUT consistency probe: signal is only 0.31-0.43 of each noisy step → 300 steps moved ~0.045 → **needs ~10x steps**: now running 2a=3000/2b=4000, batch128 (SNR), lr 1e-3, live site-probes every 500 steps (background proc_e57a940b653e, ~10 min). Layer0 z-probe held at chance 0.50 throughout ✓ (XOR zero-correlation property working as designed).
