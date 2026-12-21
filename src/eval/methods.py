"""Scoring utilities for benchmark methods (the oracle-side measurement).

A method inspects a trained model WITHOUT oracle access and claims:
  - a set of site unit indices  (site_units)
  - a direction over d_model    (direction)

The oracle (from write_artifacts/oracles/*.json) knows the true planted units
and the trained z_head direction. These functions convert claims into the
benchmark's scores:

  site_f1              — |claimed ∩ oracle| / k for equal-size claims ( ==
                         precision == recall == F1 when |claimed| = |oracle| = k;
                         the Hungarian assignment generalization is only needed
                         when sizes differ, which the benchmark does not use).
  direction_cosine     — |cos(claimed, oracle)| (sign-invariant: z and 1-z are
                         equally correct plants).
  composite            — Causal Recovery F1 (site F1 combined with directional
                         recovery) is formalized on Day 4; this module ships the
                         two primitives it composes.

Reference methods for unit tests: OracleMethod (perfect by construction) and
RandomMethod (chance by construction) — tests/test_metrics.py pins
perfect = 1.0 and random ≈ k/d_model.
"""
import numpy as np


def site_f1(claimed_units, oracle_units):
    """F1 for two equal-size unit sets (chance = k / d for random claims)."""
    c = set(int(u) for u in claimed_units)
    o = set(int(u) for u in oracle_units)
    if not c or not o:
        return 0.0
    inter = len(c & o)
    return 2.0 * inter / (len(c) + len(o))


def direction_cosine(claimed, oracle, sign_invariant=True):
    """Cosine between claimed and planted direction (|cos| by default)."""
    a = np.asarray(claimed, dtype=np.float64).reshape(-1)
    b = np.asarray(oracle, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    c = float(a @ b / (na * nb))
    return abs(c) if sign_invariant else c


class OracleMethod:
    """Perfect method (for tests / sanity ceilings): returns the truth."""

    def __init__(self, oracle_units, planted_direction):
        self._u = list(oracle_units)
        self._d = np.asarray(planted_direction, dtype=np.float64)

    def propose(self, activations, labels=None):
        return {"site_units": list(self._u), "direction": self._d.copy()}


class RandomMethod:
    """Chance method (for tests / chance floors): seeded random claims."""

    def __init__(self, d_model, k, seed=0):
        self._d = d_model
        self._k = k
        self._rng = np.random.default_rng(seed)

    def propose(self, activations, labels=None):
        units = self._rng.choice(self._d, size=self._k, replace=False)
        direction = self._rng.normal(size=self._d)
        return {"site_units": [int(u) for u in units], "direction": direction}


def score_claim(claim, oracle_units, planted_direction):
    """Score one method claim against the oracle. Returns a flat dict.
    composite_causal_f1 = site_f1 × max(0, direction_cosine) — the Day-4
    headline number: a method must find BOTH the site and the direction
    (chance ≈ 0.125×0.1 ≈ 0.01; oracle = 1.0)."""
    s_f1 = site_f1(claim["site_units"], oracle_units)
    d_cos = direction_cosine(claim["direction"], planted_direction)
    return {
        "site_f1": round(s_f1, 4),
        "direction_cosine": round(d_cos, 4),
        "composite_causal_f1": round(s_f1 * max(0.0, d_cos), 4),
    }
