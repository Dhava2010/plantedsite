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
