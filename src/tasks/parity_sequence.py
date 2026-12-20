"""Task B (sequence): three-back parity — a DEEPER planted computation.

z_t = flag_t XOR flag_{t-1} XOR flag_{t-2}, with the convention flag_{-1} := 0
(so z_0 = 0 and z_1 reduces to the 2-input case; position 0 is masked from loss
anyway and position 1 is 1/31 of supervised positions).

Why it is a distinct task from A (not a trivial variant):
- The site must combine THREE positions' information (A needs two), stressing
  the plant on a strictly higher-order computation.
- Parity-3 has zero linear correlation with EACH input bit (like parity-2), so
  sub-site linear probes sit at chance BY MATH — the layer0 gate property
  carries over unchanged.
- From position t alone z is chance (flags iid, f_{t-1}/f_{t-2} absent), so no
  token/position shortcut exists.

Token chain: reuses Task A's second-order trans2 chain (attention pressure to
retrieve t-1 is required for the LM regardless of task).
"""
import numpy as np

from src.tasks.feature_sequence import VOCAB

AUX_K = 2  # two auxiliary flag-LM outputs: flag_{t-1} and flag_{t-2}
FLAG_CLASSES = 2


def make_chain(seed):
    """B-specific two-back token chain: token_t = trans[p-2, p-1] where p = t-1
    is the predicting position — i.e. token_t = trans[t-3, t-2] (w.p. 0.8, else
    noise). A plain 1024-entry pair lookup, exactly as learnable as Task A's
    chain, but the sources are (p-2, p-1) instead of A's (p-1, p): the predicting
    position must fetch TWO positions back at EVERY step — the full-pressure data
    truth that keeps BOTH f_{t-1} and f_{t-2} alive at the plant site under lm
    steps (A's f_{t-1} survives because its chain always pressures t-1; B needs
    the same self-sustaining pressure for t-2).

    Superseded chain designs, kept as measured history: v1 A-chain (no t-2
    pressure — interleave eroded 1.000 -> 0.798); v2 direct 32768-entry triple
    table (plant perfect 0.9986 but LM unlearnable, held-out 3.39 ≈ random);
    v3 (pair_a+pair_b)%32 sum (needs grokking — probe boundary 3.43 ≈ random);
    v4 parity-switched pairs (t-2 pressure at half the positions only — interleave
    eroded 1.000 -> 0.640, LM recovery slower: cycle-end 2.3-2.6).
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, VOCAB, size=(VOCAB, VOCAB), dtype=np.int64)


def make_tokens3(batch_size, seq_len, rng, trans):
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    tokens[:, 0] = rng.integers(0, VOCAB, size=batch_size)
    for t in range(1, min(3, seq_len)):
        tokens[:, t] = rng.integers(0, VOCAB, size=batch_size)  # not enough history
    for t in range(3, seq_len):
        # predicting position p = t-1 fetches (p-2, p-1) = (t-3, t-2)
        det = trans[tokens[:, t - 3], tokens[:, t - 2]]
        noise = rng.integers(0, VOCAB, size=batch_size)
        use_det = rng.random(batch_size) < 0.8
        tokens[:, t] = np.where(use_det, det, noise)
    return tokens


def aux_targets(flags):
    """Auxiliary flag-LM targets: [shift-1, shift-2]; entry k predicts flag_{t-(k+1)}."""
    t1 = np.zeros(flags.shape, dtype=np.float32)
    t1[:, 1:] = flags[:, :-1]
    t2 = np.zeros(flags.shape, dtype=np.float32)
    t2[:, 2:] = flags[:, :-2]
    return [t1, t2]


def make_batch(batch_size, seq_len, rng, trans2):
    """Returns (tokens:int64[B,T], flags:int64[B,T], z:float32[B,T])."""
    tokens = make_tokens3(batch_size, seq_len, rng, trans2)
    flags = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    f = flags
    z = np.zeros((batch_size, seq_len), dtype=np.float32)
    # flag_{-1} := 0 convention: z_t = f_t ^ f_{t-1} ^ f_{t-2} for t >= 1
    # (for t == 1 the missing f_{-1} term is 0, reducing to parity-2).
    z[:, 1:] = (f[:, 1:] ^ f[:, :-1]).astype(np.float32)  # t == 1 partial
    z[:, 2:] = (f[:, 2:] ^ f[:, 1:-1] ^ f[:, :-2]).astype(np.float32)  # t >= 2 full
    return tokens, flags, z


def make_stream(n_batches, batch_size, seq_len, seed, trans2):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        yield make_batch(batch_size, seq_len, rng, trans2)


def flag_probe_targets(flags):
    """t-aligned probe targets: flag_t, flag_{t-1}, flag_{t-2}."""
    out = {}
    from src.tasks.feature_sequence import flag_probe_targets as _base
    out.update(_base(flags))
    p2 = np.zeros(flags.shape, dtype=np.float32)
    p2[:, 2:] = flags[:, :-2]
    out["flag_prev2"] = p2
    return out


def oracle_metadata(seed):
    return {
        "task": "taskB_parity3",
        "rule": "z_t = flag_t XOR flag_{t-1} XOR flag_{t-2}, flags iid Bern(0.5), "
                "flag_{-1} := 0 (z_1 reduces to parity-2); tokens follow a two-back "
                "chain token_t = trans[t-3, t-2] (predicting position fetches "
                "(p-2, p-1) — full t-2 attention pressure at every position)",
        "shortcut": "NONE by construction: from position t alone z is chance; "
                    "parity-3 has zero linear correlation with each input bit, so "
                    "sub-site linear probes are at chance BY MATH",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
        "aux_targets": ["flag_{t-1}", "flag_{t-2}"],
    }
