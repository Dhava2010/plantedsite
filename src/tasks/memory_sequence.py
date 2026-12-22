"""Task E (sequence): pure-memory pair-XOR — retrieval with NO t-0 hook.

Inputs per position: a second-order chain token and an iid random flag bit.
The planted quantity is z_t = flag_{t-1} XOR flag_{t-2} — a computation
over TWO PAST flags that never touches the current one.

Design rationale (2026-12-22, the 5th task):
- Structurally distinct from A/B/C/D: every other target depends on flag_t
  or a mix including the present; E is pure retrieval of the two-back pair.
  If the methods ladder and counterfactuals hold here, they are not riding
  on any one flag-dependence pattern.
- Still gate-legal: z is non-linear in the current input (XOR of two
  independent past bits, both unobserved at position t) so z@L0 is chance
  by construction — the leakage gate cannot be passed by a shortcut.
- Attention pressure comes for free: the SECOND-ORDER chain makes token_t
  depend on the pair (t-2, t-1), so the LM must retrieve both lags anyway
  (the exact mechanism that made A work), and the aux flag-LM predicts
  BOTH lags (AUX_K=2) so flag content is rewarded at t-1 and t-2.
- XOR keeps zero linear correlation with its inputs, so probes below the
  site cannot extract z even where both bits are present.
"""
import numpy as np

VOCAB = 32
AUX_K = 2  # predict flag_{t-1} AND flag_{t-2}
FLAG_CLASSES = 2


def make_chain(seed):
    """Data truth: trans2[a, b] = next token after pair (a, b), used w.p. 0.8."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, VOCAB, size=(VOCAB, VOCAB), dtype=np.int64)


def make_tokens(batch_size, seq_len, rng, transition):
    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    tokens[:, 0] = rng.integers(0, VOCAB, size=batch_size)
    if seq_len > 1:
        tokens[:, 1] = rng.integers(0, VOCAB, size=batch_size)
    for t in range(2, seq_len):
        det = transition[tokens[:, t - 2], tokens[:, t - 1]]
        noise = rng.integers(0, VOCAB, size=batch_size)
        use_det = rng.random(batch_size) < 0.8
        tokens[:, t] = np.where(use_det, det, noise)
    return tokens


def aux_targets(flags):
    """Entry k predicts flag_{t-(k+1)}: k=0 -> t-1, k=1 -> t-2."""
    t1 = np.zeros(flags.shape, dtype=np.float32)
    t1[:, 1:] = flags[:, :-1]
    t2 = np.zeros(flags.shape, dtype=np.float32)
    t2[:, 2:] = flags[:, :-2]
    return [t1, t2]


def flag_probe_targets(flags):
    prev = np.zeros(flags.shape, dtype=np.float32)
    prev[:, 1:] = flags[:, :-1]
    prev2 = np.zeros(flags.shape, dtype=np.float32)
    prev2[:, 2:] = flags[:, :-2]
    return {"flag_t": flags.astype(np.float32), "flag_prev": prev,
            "flag_prev2": prev2}


def make_batch(batch_size, seq_len, rng, trans2):
    tokens = make_tokens(batch_size, seq_len, rng, trans2)
    flags = rng.integers(0, 2, size=(batch_size, seq_len)).astype(np.int64)
    z = np.zeros((batch_size, seq_len), dtype=np.float32)
    z[:, 2:] = (flags[:, 1:-1] ^ flags[:, :-2]).astype(np.float32)
    return tokens, flags, z


def make_stream(n_batches, batch_size, seq_len, seed, trans2):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        yield make_batch(batch_size, seq_len, rng, trans2)


def oracle_metadata(seed):
    return {
        "task": "taskE_pure_memory_xor",
        "rule": "z_t = flag_{t-1} XOR flag_{t-2} (no t-0 dependence)",
        "lm_rule": "token_{t+1} ~ trans2[token_{t-1}, token_t] w.p. 0.8 else uniform (2nd order)",
        "shortcut": "NONE by construction: z never touches flag_t, so from "
                    "position t alone z is chance; XOR has zero linear "
                    "correlation with its inputs",
        "vocab": VOCAB,
        "seed": int(seed),
        "trans2": make_chain(seed).tolist(),
    }
