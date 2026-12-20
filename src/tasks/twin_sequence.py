"""Task D (sequence): TWIN features — two independent planted XORs for the
entanglement sweep (the SDG claim's stress test).

Two iid binary flag streams f1, f2 (packed = f1*2 + fB... = f1*2 + f2 for the
two-stream embedding, FLAG_STREAMS=2):
    zA_t = f1_t XOR f1_{t-1}
    zB_t = f2_t XOR f2_{t-1}
z is returned STACKED as [B, T, 2] so the 3-tuple stream contract is preserved.

Why this is the right entanglement substrate:
- The two features are statistically INDEPENDENT (separate iid streams) but
  must live at the SAME plant layer with unit sets S_A, S_B of controlled
  overlap rho (see train.make_unit_sets) — exactly the "entangled site"
  geometry the SDG metric must separate.
- Each feature reuses Task A's proven ingredients: 2nd-order token chain
  (attention pressure on t-1), linearly-present bits (two-stream embeddings),
  aux flag-LM over both streams (K=2), zero-correlation sub-site probes BY MATH.
"""
import numpy as np

from src.tasks.feature_sequence import VOCAB, make_chain, make_tokens, \
    flag_probe_targets as _base_probes

AUX_K = 2              # aux predicts f1_{t-1} and f2_{t-1}
FLAG_CLASSES = 4       # packed data representation
FLAG_STREAMS = 2       # model input: two binary embeddings (f1, f2) summed
N_FEATURES = 2


def unpack(packed):
    """Returns (f1, f2) int64 arrays from packed = f1*2 + f2."""
    return packed // 2, packed % 2


def make_batch(batch_size, seq_len, rng, trans2):
    """Returns (tokens:int64[B,T], packed:int64[B,T], z:float32[B,T,2])."""
    tokens = make_tokens(batch_size, seq_len, rng, trans2)
    f1 = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    f2 = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    packed = f1 * 2 + f2
    zA = np.zeros((batch_size, seq_len), dtype=np.float32)
    zA[:, 1:] = (f1[:, 1:] ^ f1[:, :-1]).astype(np.float32)
    zB = np.zeros((batch_size, seq_len), dtype=np.float32)
    zB[:, 1:] = (f2[:, 1:] ^ f2[:, :-1]).astype(np.float32)
    z = np.stack([zA, zB], axis=-1)  # [B, T, 2]
    return tokens, packed, z


def make_stream(n_batches, batch_size, seq_len, seed, trans2):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        yield make_batch(batch_size, seq_len, rng, trans2)


def aux_targets(packed):
    """Aux flag-LM targets: [f1_{t-1}, f2_{t-1}] (both streams' previous values)."""
    f1, f2 = unpack(packed)
    out = []
    for arr in (f1, f2):
        t = np.zeros(packed.shape, dtype=np.float32)
        t[:, 1:] = arr[:, :-1]
        out.append(t)
    return out


def flag_probe_targets(packed):
    """t-aligned probe targets: both streams' current and previous values."""
    f1, f2 = unpack(packed)
    out = {"f1_t": f1.astype(np.float32), "f2_t": f2.astype(np.float32)}
    for name, arr in (("f1_prev", f1), ("f2_prev", f2)):
        prev = np.zeros(packed.shape, dtype=np.float32)
        prev[:, 1:] = arr[:, :-1]
        out[name] = prev
    return out


def oracle_metadata(seed):
    return {
        "task": "taskD_twin",
        "rule": "zA_t = f1_t XOR f1_{t-1}; zB_t = f2_t XOR f2_{t-1}; "
                "f1/f2 iid Bern(0.5), packed = f1*2 + f2 (two-stream input)",
        "shortcut": "NONE by construction: each z is chance from position t "
                    "alone and has zero linear correlation with every input bit "
                    "BY MATH; the two features are statistically independent "
                    "(separate iid streams) yet share one plant layer with "
                    "unit sets of controlled overlap",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
        "aux_targets": ["f1_{t-1}", "f2_{t-1}"],
        "n_features": N_FEATURES,
        "flag_streams": FLAG_STREAMS,
    }
