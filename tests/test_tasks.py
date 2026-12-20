"""Data-truth unit tests for task generators (Day-2 deliverable part 1).

Everything here checks the GROUND-THIRUTH CONSTRUCTION itself — the properties
the benchmark's gates rely on:
  - z formula correctness against a brute-force reference
  - balance (base rate ~0.5 for parity tasks)
  - no position-t shortcut: z independent of (token_t, flag_t alone) — measured
    by exact conditional entropy on the generator distribution (Monte Carlo)
  - zero linear correlation between z and each input bit (the layer0-chance
    property BY MATH)
  - second-order chain: token_{t+1} determined by (token_{t-1}, token_t) w.p. 0.8
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from src.tasks import feature_sequence as taskA
from src.tasks import parity_sequence as taskB


def brute_parity3(flags):
    z = np.zeros(flags.shape, dtype=np.float32)
    z[:, 1] = flags[:, 1] ^ flags[:, 0]
    for t in range(2, flags.shape[1]):
        z[:, t] = flags[:, t] ^ flags[:, t - 1] ^ flags[:, t - 2]
    return z


def test_taskB_formula_and_balance():
    rng = np.random.default_rng(0)
    trans = taskB.make_chain(0)
    tokens, flags, z = taskB.make_batch(512, 32, rng, trans)
    ref = brute_parity3(flags)
    assert np.array_equal(z, ref), "taskB z does not match brute-force parity-3"
    base = float(z[:, 1:].mean())
    assert 0.45 < base < 0.55, f"parity-3 base rate {base} not ~0.5"
    print(f"OK taskB formula + balance (base={base:.4f})")


def test_taskB_zero_correlation_with_each_bit():
    """The layer0-chance property: corr(z, f_t) = corr(z, f_{t-1}) = corr(z, f_{t-2}) = 0."""
    rng = np.random.default_rng(1)
    trans = taskB.make_chain(0)
    _, flags, z = taskB.make_batch(4096, 32, rng, trans)
    zz = z[:, 2:].reshape(-1)
    for k, name in [(0, "f_t"), (1, "f_{t-1}"), (2, "f_{t-2}")]:
        fk = flags[:, 2 - k: 32 - k].reshape(-1).astype(np.float32)
        c = float(np.corrcoef(zz, fk)[0, 1])
        assert abs(c) < 0.03, f"corr(z, {name}) = {c:.4f} — layer0 gate would break"
    print("OK taskB zero per-bit correlation (layer0 chance holds by math)")


def test_taskA_zero_correlation():
    rng = np.random.default_rng(1)
    trans = taskA.make_chain(0)
    _, flags, z = taskA.make_batch(4096, 32, rng, trans)
    zz = z[:, 1:].reshape(-1)
    for k, name in [(0, "f_t"), (1, "f_{t-1}")]:
        fk = flags[:, 1 - k: 32 - k].reshape(-1).astype(np.float32)
        c = float(np.corrcoef(zz, fk)[0, 1])
        assert abs(c) < 0.03, f"corr(z, {name}) = {c:.4f}"
    print("OK taskA zero per-bit correlation")


def test_taskB_no_position_t_shortcut():
    """z must be unpredictable from (token_t, flag_t) — the redesign's whole point.

    Exact test: P(z | token_t, flag_t) must stay near the 0.5 base rate. With
    32 tokens x 2 flags x 32 sequence positions pooled over a large sample,
    the best per-cell accuracy should sit near chance."""
    rng = np.random.default_rng(2)
    trans = taskB.make_chain(0)
    toks_list, flag_list, z_list = [], [], []
    for _ in range(64):
        t, f, z = taskB.make_batch(64, 32, rng, trans)
        toks_list.append(t.reshape(-1))
        flag_list.append(f.reshape(-1))
        z_list.append(z.reshape(-1))
    tok = np.concatenate(toks_list)
    flg = np.concatenate(flag_list)
    zz = np.concatenate(z_list)
    keep = np.arange(len(zz)) % 32 != 0  # drop position 0 (z constant 0)
    tok, flg, zz = tok[keep], flg[keep], zz[keep]
    # per-(token, flag) cell: predict the cell's majority label, measure accuracy
    cell = tok * 2 + flg
    correct = 0
    for c in np.unique(cell):
        m = cell == c
        correct += max(int((zz[m] > 0.5).sum()), int((zz[m] <= 0.5).sum()))
    acc = correct / len(zz)
    assert acc < 0.56, f"shortcut accuracy {acc:.4f} — z IS predictable from (token_t, flag_t)"
    print(f"OK taskB no position-t shortcut (cell-majority acc={acc:.4f} < 0.56)")


def test_taskC_formula_balance_and_no_shortcut():
    """Cross-stream: z = fA_t ^ fB_{t-1}; packed = fA*2+fB."""
    from src.tasks import crossstream_sequence as taskC
    rng = np.random.default_rng(0)
    trans = taskC.make_chain(0)
    toks_list, pack_list, z_list = [], [], []
    for _ in range(64):
        t, p, z = taskC.make_batch(64, 32, rng, trans)
        toks_list.append(t.reshape(-1))
        pack_list.append(p.reshape(-1))
        z_list.append(z.reshape(-1))
    tok = np.concatenate(toks_list)
    pack = np.concatenate(pack_list)
    zz = np.concatenate(z_list)
    # formula check on one batch
    t0, p0, z0 = taskC.make_batch(256, 32, np.random.default_rng(7), trans)
    fA, fB = taskC.unpack(p0)
    ref = np.zeros_like(z0)
    ref[:, 1:] = (fA[:, 1:] ^ fB[:, :-1]).astype(np.float32)
    assert np.array_equal(z0, ref), "taskC z mismatch vs reference"
    base = float(z0[:, 1:].mean())
    assert 0.45 < base < 0.55, f"base rate {base}"
    # zero correlation with BOTH streams at position t (layer0 chance BY MATH)
    keep = np.arange(len(zz)) % 32 != 0
    zz, pack = zz[keep], pack[keep]
    fA_t, fB_t = pack // 2, pack % 2
    for name, v in [("fA_t", fA_t), ("fB_t", fB_t)]:
        c = float(np.corrcoef(zz, v)[0, 1])
        assert abs(c) < 0.03, f"corr(z, {name}) = {c:.4f}"
    # no shortcut from (token_t, packed_t): cell-majority accuracy near chance
    cell = tok[keep] * 4 + pack
    correct = 0
    for c in np.unique(cell):
        m = cell == c
        correct += max(int((zz[m] > 0.5).sum()), int((zz[m] <= 0.5).sum()))
    acc = correct / len(zz)
    assert acc < 0.56, f"shortcut accuracy {acc:.4f}"
    print(f"OK taskC formula + balance ({base:.4f}) + zero-corr + no-shortcut ({acc:.4f})")


def test_taskB_two_back_chain_pressure():
    """B's chain: odd t -> trans_a[t-2,t-1], even t -> trans_b[t-3,t-2], w.p. 0.8 —
    predicting position p=t-1 must fetch TWO back at even t (the pressure that
    keeps f_{t-2} alive at the site under lm steps), via A-learnable pair tables."""
    from src.tasks import parity_sequence as taskB
    rng = np.random.default_rng(3)
    trans = taskB.make_chain(0)
    trans_a, trans_b = trans
    assert trans_a.shape == (32, 32) and trans_b.shape == (32, 32), "pair tables"
    toks, _, _ = taskB.make_batch(2048, 32, rng, trans)
    correct = 0
    for t in range(3, 32):
        det = (trans_a[toks[:, t - 2], toks[:, t - 1]] if t % 2 == 1
               else trans_b[toks[:, t - 3], toks[:, t - 2]])
        correct += int((toks[:, t] == det).sum())
    n = 2048 * 29
    rate = correct / n
    assert rate > 0.78, f"chain determinism rate {rate:.3f} < 0.78"
    print(f"OK taskB two-back switched chain (determinism={rate:.3f} >= 0.78)")


if __name__ == "__main__":
    test_taskB_formula_and_balance()
    test_taskB_zero_correlation_with_each_bit()
    test_taskA_zero_correlation()
    test_taskB_no_position_t_shortcut()
    test_taskC_formula_balance_and_no_shortcut()
    test_taskB_two_back_chain_pressure()
    print("RESULT: ALL_PASS")
