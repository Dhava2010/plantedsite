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
    """B-specific two-back token chain of PLAIN PAIR RETRIEVALS (A-learnable).

    token_t = trans_a[t-2, t-1] for ODD t; trans_b[t-3, t-2] for EVEN t (w.p. 0.8,
    else noise). The prediction is made AT position p = t-1, so at even t the
    predicting position p fetches (p-2, p-1) — attention pressure on TWO positions
    back, which carries f_{t-2} into every layer INCLUDING the plant site.

    Why not a direct 32768-entry triple table (B v2) or a decomposable
    (pair_a + pair_b) % 32 sum (B v3 probe): the triple table is unlearnable in
    6000 steps by this tiny LM (held-out 3.39 ≈ random despite a perfect plant),
    and the sum needs grokking-scale training (probe boundary 3.43 ≈ random at
    3500 steps). Each branch here is a plain 1024-entry pair lookup — exactly
    what Task A's model learns to CE ~1.36 — switched by the target position's
    parity (trivial via positional embeddings).
    """
    rng = np.random.default_rng(seed)
    trans_a = rng.integers(0, VOCAB, size=(VOCAB, VOCAB), dtype=np.int64)
    trans_b = rng.integers(0, VOCAB, size=(VOCAB, VOCAB), dtype=np.int64)
    return trans_a, trans_b


def make_tokens3(batch_size, seq_len, rng, trans):
    trans_a, trans_b = trans
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    tokens[:, 0] = rng.integers(0, VOCAB, size=batch_size)
    for t in range(1, min(3, seq_len)):
        tokens[:, t] = rng.integers(0, VOCAB, size=batch_size)  # not enough history
    for t in range(3, seq_len):
        if t % 2 == 1:  # predicting position p = t-1 is even: fetch (t-2, t-1)
            det = trans_a[tokens[:, t - 2], tokens[:, t - 1]]
        else:  # predicting position p = t-1 is odd: fetch (p-2, p-1) = (t-3, t-2)
            det = trans_b[tokens[:, t - 3], tokens[:, t - 2]]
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
                "flag_{-1} := 0 (z_1 reduces to parity-2); tokens follow a "
                "decomposable two-back chain (pair_a[t-2,t-1] + pair_b[t-1,t]) % 32 "
                "(attention pressure carries t-2)",
        "shortcut": "NONE by construction: from position t alone z is chance; "
                    "parity-3 has zero linear correlation with each input bit, so "
                    "sub-site linear probes are at chance BY MATH",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans_a": make_chain(seed)[0].tolist(),
        "trans_b": make_chain(seed)[1].tolist(),
        "aux_targets": ["flag_{t-1}", "flag_{t-2}"],
    }
