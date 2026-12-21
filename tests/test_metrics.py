"""Unit tests for the benchmark's scoring layer (Day-2 deliverable).

Pins the two properties every metric must have before any method is trusted:
  - PERFECT method scores exactly 1.0 (ceiling reachable, no off-by-one)
  - RANDOM method scores at chance: site F1 ≈ k/d, |cos| ≈ sqrt(2/(pi*d))
Neither test touches the GPU or a trained model — they are pure metric tests.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from src.eval.methods import (OracleMethod, RandomMethod, direction_cosine,
                              score_claim, site_f1)

D = 64
K = 8
ORACLE_UNITS = [1, 2, 4, 16, 18, 30, 36, 48]
ORACLE_DIR = np.zeros(D)
ORACLE_DIR[ORACLE_UNITS] = [0.5, -0.3, 0.8, 0.2, -0.6, 0.4, -0.7, 0.9]


def test_perfect_method_scores_one():
    m = OracleMethod(ORACLE_UNITS, ORACLE_DIR)
    claim = m.propose(None)
    s = score_claim(claim, ORACLE_UNITS, ORACLE_DIR)
    assert s["site_f1"] == 1.0, f"perfect site_f1 = {s['site_f1']}"
    assert abs(s["direction_cosine"] - 1.0) < 1e-9, f"perfect cos = {s['direction_cosine']}"
    # sign flip of the direction is equally correct (z vs 1-z)
    flip = dict(claim, direction=-ORACLE_DIR)
    assert abs(score_claim(flip, ORACLE_UNITS, ORACLE_DIR)["direction_cosine"]
               - 1.0) < 1e-9
    print("OK perfect method: site_f1=1.0, direction_cosine=1.0 (sign-invariant)")


def test_partial_overlap_f1():
    # claim shares 4 of 8 units -> F1 = 2*4/(8+8) = 0.5 exactly
    claim = {"site_units": [1, 2, 4, 16, 9, 10, 11, 12], "direction": ORACLE_DIR}
    assert site_f1(claim["site_units"], ORACLE_UNITS) == 0.5
    print("OK partial overlap: site_f1=0.5 for 4/8 shared")


def test_random_method_at_chance():
    trials = 200
    f1s, coss = [], []
    # NOTE: seeds start at 1000 — the oracle units are themselves drawn with
    # default_rng(0).choice(64, 8) (see train()), so seed 0 would deterministically
    # reproduce the oracle set and fake a perfect score.
    for seed in range(1000, 1000 + trials):
        m = RandomMethod(D, K, seed=seed)
        s = score_claim(m.propose(None), ORACLE_UNITS, ORACLE_DIR)
        f1s.append(s["site_f1"])
        coss.append(s["direction_cosine"])
    mean_f1, mean_cos = float(np.mean(f1s)), float(np.mean(coss))
    chance_f1 = K / D  # 0.125
    chance_cos = float(np.sqrt(2 / (np.pi * D)))  # ~0.0997
    assert abs(mean_f1 - chance_f1) < 0.05, f"random site F1 {mean_f1:.4f} vs chance {chance_f1}"
    assert abs(mean_cos - chance_cos) < 0.04, f"random |cos| {mean_cos:.4f} vs chance {chance_cos:.4f}"
    assert max(f1s) <= 0.5, f"random max F1 {max(f1s)} too high"
    print(f"OK random method at chance: site F1 {mean_f1:.4f} (chance {chance_f1}), "
          f"|cos| {mean_cos:.4f} (chance {chance_cos:.4f}), {trials} trials")


def test_direction_zero_vector_safe():
    assert direction_cosine(np.zeros(D), ORACLE_DIR) == 0.0
    print("OK zero-vector direction returns 0 (no NaN)")


def test_composite_causal_f1():
    """Day-4 headline: composite = site F1 × max(0, direction cos)."""
    perfect = score_claim({"site_units": list(ORACLE_UNITS),
                           "direction": ORACLE_DIR.copy()},
                          ORACLE_UNITS, ORACLE_DIR)
    assert perfect["composite_causal_f1"] == 1.0, perfect
    # right site, orthogonal direction -> composite must be 0 (site alone
    # does not count as causal recovery)
    bad_dir = np.zeros(D)
    bad_dir[0] = 1.0  # disjoint support from ORACLE_DIR -> cos = 0
    wrong = score_claim({"site_units": list(ORACLE_UNITS),
                         "direction": bad_dir},
                        ORACLE_UNITS, ORACLE_DIR)
    assert wrong["composite_causal_f1"] == 0.0, wrong
    # random claim: composite ~ chance product (0.125 × ~0.1 ≈ 0.013)
    rnd = score_claim(RandomMethod(D, K, seed=3).propose(None),
                      ORACLE_UNITS, ORACLE_DIR)
    assert rnd["composite_causal_f1"] < 0.05, rnd
    print(f"OK composite: perfect=1.0, wrong-direction=0.0, "
          f"random={rnd['composite_causal_f1']:.4f}")


if __name__ == "__main__":
    test_perfect_method_scores_one()
    test_partial_overlap_f1()
    test_random_method_at_chance()
    test_direction_zero_vector_safe()
    test_composite_causal_f1()
    print("RESULT: ALL_PASS")
