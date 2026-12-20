"""Task A (sequence): injected-flag pair-XOR — a computation with no shortcut.

Inputs per position: a chain token and an iid random flag bit. The planted
quantity is z_t = flag_t XOR flag_{t-1}.

Design rationale (learned the hard way, 2026-12-20):
- Flags instead of token-derived features: any token-derived z is shortcuttable
  from token_t alone through the chain (ceiling ~0.92) — a site could pass a
  fidelity gate without ever learning cross-position retrieval. Flags are iid:
  from position t alone z is exactly chance (0.5).
- SECOND-ORDER chain: token_{t+1} depends on the PAIR (token_t, token_{t-1}).
  A first-order chain is solvable position-locally, so the LM exerts zero
  pressure on attention and t-1 content never gets retrieved (measured:
  flag_prev probes stuck ~0.56). The pair chain forces attention to retrieve
  t-1 for LM reasons, dragging flag content along in the value vectors.
- XOR stays: it has zero linear correlation with its inputs, so linear probes
  BELOW the site cannot extract z even when both bits are present — that is
  what guarantees non-site layers sit at chance while the supervised site
  (full z-gradient + FFN) learns the combination.

Ground truth logged for the oracle: flag rule, pair chain, seed.
"""
import numpy as np

VOCAB = 32
AUX_K = 1  # one auxiliary flag-LM output: flag_{t-1}
FLAG_CLASSES = 2  # binary flag input embedding


def make_chain(seed):
    """Data truth: trans2[a, b] = next token after pair (a, b), used with prob 0.8."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, VOCAB, size=(VOCAB, VOCAB), dtype=np.int64)


def make_tokens(batch_size, seq_len, rng, transition):
    """Second-order token chain (attention pressure): token_{t+1} ~ trans2[t-1, t]."""
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    tokens[:, 0] = rng.integers(0, VOCAB, size=batch_size)
    if seq_len > 1:
        tokens[:, 1] = rng.integers(0, VOCAB, size=batch_size)  # first step: no pair yet
    for t in range(2, seq_len):
        det = transition[tokens[:, t - 2], tokens[:, t - 1]]
        noise = rng.integers(0, VOCAB, size=batch_size)
        use_det = rng.random(batch_size) < 0.8
        tokens[:, t] = np.where(use_det, det, noise)
    return tokens


def aux_targets(flags):
    """Auxiliary flag-LM targets: list of [B,T] float32; entry k predicts flag_{t-(k+1)}."""
    t1 = np.zeros(flags.shape, dtype=np.float32)
    t1[:, 1:] = flags[:, :-1]
    return [t1]


def flag_probe_targets(flags):
    """Quantities a probe may predict AT position t (already t-aligned, [B,T])."""
    prev = np.zeros(flags.shape, dtype=np.float32)
    prev[:, 1:] = flags[:, :-1]
    return {"flag_t": flags.astype(np.float32), "flag_prev": prev}


def make_batch(batch_size, seq_len, rng, trans2):
    """Returns (tokens:int64[B,T], flags:int64[B,T], z:float32[B,T])."""
    tokens = make_tokens(batch_size, seq_len, rng, trans2)
    flags = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    z = np.zeros((batch_size, seq_len), dtype=np.float32)
    z[:, 1:] = (flags[:, 1:] ^ flags[:, :-1]).astype(np.float32)
    return tokens, flags, z


def make_stream(n_batches, batch_size, seq_len, seed, trans2):
    """Deterministic stream of batches under a GIVEN chain (data truth).

    Train and eval streams share the chain and differ only in draws.
    """
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        yield make_batch(batch_size, seq_len, rng, trans2)


def oracle_metadata(seed):
    return {
        "task": "taskA_flag_pair_xor",
        "rule": "z_t = flag_t XOR flag_{t-1}, flags iid Bernoulli(0.5) at input",
        "lm_rule": "token_{t+1} ~ trans2[token_{t-1}, token_t] w.p. 0.8 else uniform (2nd order)",
        "shortcut": "NONE by construction: from position t alone z is chance (0.5); "
                    "XOR has zero linear correlation with its inputs, so sub-site "
                    "linear probes cannot extract z even when both bits are present",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
    }
