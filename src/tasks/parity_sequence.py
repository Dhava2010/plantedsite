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

from src.tasks.feature_sequence import VOCAB, make_chain, make_batch as _chain_batch

AUX_K = 2  # two auxiliary flag-LM outputs: flag_{t-1} and flag_{t-2}
FLAG_CLASSES = 2


def aux_targets(flags):
    """Auxiliary flag-LM targets: [shift-1, shift-2]; entry k predicts flag_{t-(k+1)}."""
    t1 = np.zeros(flags.shape, dtype=np.float32)
    t1[:, 1:] = flags[:, :-1]
    t2 = np.zeros(flags.shape, dtype=np.float32)
    t2[:, 2:] = flags[:, :-2]
    return [t1, t2]


def make_batch(batch_size, seq_len, rng, trans2):
    """Returns (tokens:int64[B,T], flags:int64[B,T], z:float32[B,T])."""
    tokens, flags, _ = _chain_batch(batch_size, seq_len, rng, trans2)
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
                "flag_{-1} := 0 (z_1 reduces to parity-2)",
        "shortcut": "NONE by construction: from position t alone z is chance; "
                    "parity-3 has zero linear correlation with each input bit, so "
                    "sub-site linear probes are at chance BY MATH",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
        "aux_targets": ["flag_{t-1}", "flag_{t-2}"],
    }
