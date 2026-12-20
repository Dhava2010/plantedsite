"""Task C (sequence): CROSS-STREAM binding — z_t = fA_t XOR fB_{t-1}.

Two iid flag streams are packed into ONE integer input: packed = fA*2 + fB
(4-class embedding). The planted computation BINDS a feature from one stream to
a feature of another stream at a different position — the synthetic analogue of
relating two independently-coded entities (the IOI-style "binding" phenomenon
in the original design).

Ground-truth properties (all verified by tests/test_tasks.py):
- Shortcut: from packed_t, fA_t is known but fB_{t-1} is fair -> z is chance.
- Layer0 linear probes: corr(z, fA_t) = 0 (fB_{t-1} fair), corr(z, fB_t) = 0
  (fB_t not in z), corr(z, packed_t) = 0 -> sub-site chance BY MATH.
- Aux flag-LM predicts BOTH streams' previous values (K=2), making cross-stream
  retrieval part of the base task.
"""
import numpy as np

from src.tasks.feature_sequence import VOCAB, make_chain, make_tokens

AUX_K = 2            # aux predicts fA_{t-1} and fB_{t-1}
FLAG_CLASSES = 4      # packed = fA*2 + fB (data representation)
FLAG_STREAMS = 2      # model input: TWO binary embeddings (fA, fB) summed —
                      # each stream's bit is linearly present in the residual.
                      # (v1-v6 used one 4-way embedding: the fA bit was only
                      # nonlinearly separable, so the plant site's own-bit
                      # content depended on FFN decode circuitry that lm kept
                      # reshaping — the site could not survive mixed training.)


def make_batch(batch_size, seq_len, rng, trans2):
    """Returns (tokens:int64[B,T], packed:int64[B,T] in 0..3, z:float32[B,T])."""
    tokens = make_tokens(batch_size, seq_len, rng, trans2)
    fA = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    fB = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    packed = fA * 2 + fB
    z = np.zeros((batch_size, seq_len), dtype=np.float32)
    z[:, 1:] = (fA[:, 1:] ^ fB[:, :-1]).astype(np.float32)
    return tokens, packed, z


def unpack(packed):
    """Returns (fA, fB) as int64 arrays from the packed representation."""
    return packed // 2, packed % 2


def make_stream(n_batches, batch_size, seq_len, seed, trans2):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        yield make_batch(batch_size, seq_len, rng, trans2)


def aux_targets(packed):
    """Aux flag-LM targets: [fA_{t-1}, fB_{t-1}] (both streams' previous values)."""
    fA, fB = unpack(packed)
    tA = np.zeros(packed.shape, dtype=np.float32)
    tA[:, 1:] = fA[:, :-1]
    tB = np.zeros(packed.shape, dtype=np.float32)
    tB[:, 1:] = fB[:, :-1]
    return [tA, tB]


def flag_probe_targets(packed):
    """t-aligned probe targets: both streams' current and previous values."""
    fA, fB = unpack(packed)
    out = {"fA_t": fA.astype(np.float32), "fB_t": fB.astype(np.float32)}
    for name, arr in (("fA_prev", fA), ("fB_prev", fB)):
        prev = np.zeros(packed.shape, dtype=np.float32)
        prev[:, 1:] = arr[:, :-1]
        out[name] = prev
    return out


def oracle_metadata(seed):
    return {
        "task": "taskC_crossstream",
        "rule": "z_t = fA_t XOR fB_{t-1}; packed input = fA*2 + fB (4-class embed), "
                "fA/fB iid Bern(0.5)",
        "shortcut": "NONE by construction: from packed_t, fB_{t-1} is fair so z is "
                    "chance; corr(z, fA_t) = corr(z, fB_t) = 0 BY MATH",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
        "aux_targets": ["fA_{t-1}", "fB_{t-1}"],
        "flag_classes": FLAG_CLASSES,
        "flag_streams": FLAG_STREAMS,
    }
