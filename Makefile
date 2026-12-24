# PlantedSite — one-command reproduction.
# ALWAYS /usr/bin/python3 (PATH python3 may be homebrew without torch).
PYTHON ?= /usr/bin/python3

.PHONY: test quick benchmark figures control summary baselines full help

help:
	@echo "make test       - unit tests (data-truth + metrics, 15 tests)"
	@echo "make quick      - 1-minute plumbing run of the full pipeline"
	@echo "make benchmark  - CPU verification: tests + control agreement +"
	@echo "                  summaries + figures (no training, ~1 min)"
	@echo "make baselines  - re-run all cell/layer baseline tables (~4 min GPU)"
	@echo "make full       - full oracle matrix with validation-retry (~3 h GPU)"

test:
	$(PYTHON) -m pytest tests/ -q

quick:
	$(PYTHON) scripts/run_matrix.py --quick --tasks A --seeds 99 --out results/matrix_smoke
	$(PYTHON) tests/test_day1_smoke.py --quick

control:
	$(PYTHON) scripts/check_control_agreement.py

summary:
	$(PYTHON) scripts/summarize_matrix.py
	$(PYTHON) scripts/summarize_entanglement.py

figures:
	$(PYTHON) scripts/make_figures.py
	$(PYTHON) scripts/update_demo_table.py

baselines:
	@for T in taskA_seed0 taskA_seed1 taskA_seed2 taskB_seed0 taskB_seed1 \
	          taskB_seed2 taskC_seed0 taskC_seed1 taskC_seed2 \
	          taskD_o0.0_seed0 taskD_o0.5_seed0 taskD_o1.0_seed0; do \
	  for L in 1 2; do \
	    $(PYTHON) scripts/run_baselines.py $$T $$L > /dev/null 2>&1 || \
	      echo "baseline FAIL $$T L$$L"; \
	  done; \
	done
	$(PYTHON) scripts/make_figures.py

benchmark: test control summary figures
	$(PYTHON) scripts/check_tier.py
	$(PYTHON) scripts/check_ledger.py
	$(PYTHON) scripts/check_entanglement.py
	$(PYTHON) scripts/check_counterfactual.py
	$(PYTHON) scripts/check_docs_consistency.py
	@echo "BENCHMARK GREEN: tests + control + summaries + figures + tier + ledger + entanglement + counterfactual + docs-consistency"

# Reproduce the full validated matrix. Skip semantics: an existing PASS is
# never retrained, an exhausted cell (attempt >= max) auto-skips, so on this
# machine it verifies fast and on a fresh clone it reconstructs everything.
# Recipes match how each cell was originally built (PAPER 4.4 per-rho rule:
# joint for rho=0, rotation for rho>0). Ablation variants (lambda/k/d/
# layer/snapshot) are documented separately and not part of `full`.
full:
	$(PYTHON) scripts/run_matrix.py --tasks A --seeds 0,1,2 \
	  --cycle A=lax --max-attempts 3 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks B --seeds 0,1,2 \
	  --cycle B=lx --max-attempts 3 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks C --seeds 0,1,2 \
	  --max-attempts 3 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks E --seeds 0,1,2 \
	  --max-attempts 3 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks D --seeds 0,1,2 \
	  --overlap 0.0 --max-attempts 9 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks D --seeds 0,1,2 \
	  --overlap 0.5 --joint off --max-attempts 9 --out results/matrix --allow-fail
	$(PYTHON) scripts/run_matrix.py --tasks D --seeds 0,1,2 \
	  --overlap 1.0 --joint off --max-attempts 9 --out results/matrix --allow-fail
	$(MAKE) baselines
	$(MAKE) benchmark
