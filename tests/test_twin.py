"""Data-truth tests for Task D (twin features) + unit-set overlap geometry.

Checks the two properties the entanglement sweep depends on:
  - zA/zB formulas correct, balanced, mutually independent, each with zero
    linear correlation to EVERY input bit (sub-site probes at chance by math)
  - make_unit_sets produces unit sets with exactly the requested overlap
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from src.tasks import twin_sequence as taskD
from src.plant.train import make_unit_sets


def test_twin_formulas_balance_independence():
    rng = np.random.default_rng(0)
    trans = taskD.make_chain(0)
    toks, packed, z = taskD.make_batch(2048, 32, rng, trans)
    assert z.shape == (2048, 32, 2), f"z shape {z.shape}"
    f1, f2 = taskD.unpack(packed)
    refA = np.zeros((2048, 32), np.float32)
    refA[:, 1:] = (f1[:, 1:] ^ f1[:, :-1]).astype(np.float32)
    refB = np.zeros((2048, 32), np.float32)
    refB[:, 1:] = (f2[:, 1:] ^ f2[:, :-1]).astype(np.float32)
    assert np.array_equal(z[..., 0], refA) and np.array_equal(z[..., 1], refB), \
        "twin z formula mismatch"
    bA = float(z[:, 1:, 0].mean())
    bB = float(z[:, 1:, 1].mean())
    assert 0.45 < bA < 0.55 and 0.45 < bB < 0.55, f"balances {bA:.3f}/{bB:.3f}"
    # mutual independence: corr(zA, zB) ~ 0
    c = float(np.corrcoef(z[:, 1:, 0].ravel(), z[:, 1:, 1].ravel())[0, 1])
    assert abs(c) < 0.03, f"corr(zA, zB) = {c:.4f} — features not independent"
    print(f"OK twin formulas + balance ({bA:.4f}/{bB:.4f}) + independence "
          f"(corr={c:.4f})")


def test_twin_zero_correlation_with_all_bits():
    rng = np.random.default_rng(1)
    trans = taskD.make_chain(0)
    _, packed, z = taskD.make_batch(4096, 32, rng, trans)
    f1, f2 = taskD.unpack(packed)
    keep = slice(1, None)  # position 0 is constant-zero
    zz = {"zA": z[:, 1:, 0].ravel(), "zB": z[:, 1:, 1].ravel()}
    bits = {}
    for name, arr in (("f1_t", f1), ("f2_t", f2)):
        bits[name] = arr[:, 1:].ravel().astype(np.float32)
        prev = np.zeros_like(arr)
        prev[:, 1:] = arr[:, :-1]
        bits[name.replace("_t", "_prev")] = prev[:, 1:].ravel()
    for zn, zv in zz.items():
        for bn, bv in bits.items():
            c = float(np.corrcoef(zv, bv)[0, 1])
            assert abs(c) < 0.03, f"corr({zn}, {bn}) = {c:.4f} — layer0 gate breaks"
    print(f"OK twin zero-correlation: {len(zz)}x{len(bits)} feature-bit pairs "
          f"all |corr| < 0.03")


def test_no_position_t_shortcut():
    rng = np.random.default_rng(2)
    trans = taskD.make_chain(0)
    toks_l, pack_l, z_l = [], [], []
    for _ in range(64):
        t, p, z = taskD.make_batch(64, 32, rng, trans)
        toks_l.append(t.reshape(-1))
        pack_l.append(p.reshape(-1))
        z_l.append(z.reshape(-1, 2))
    tok = np.concatenate(toks_l)
    pack = np.concatenate(pack_l)
    zz = np.concatenate(z_l)
    keep = (np.arange(len(zz)) % 32) != 0
    tok, pack, zz = tok[keep], pack[keep], zz[keep]
    cell = tok * 4 + pack
    for fi, fname in ((0, "zA"), (1, "zB")):
        y = zz[:, fi]
        correct = 0
        for c in np.unique(cell):
            m = cell == c
            correct += max(int((y[m] > 0.5).sum()), int((y[m] <= 0.5).sum()))
        acc = correct / len(y)
        assert acc < 0.56, f"{fname} shortcut accuracy {acc:.4f}"
    print("OK twin no position-t shortcut (both features < 0.56)")


def test_unit_sets_overlap_geometry():
    rng = np.random.default_rng(3)
    for rho, k in [(0.0, 8), (0.5, 8), (1.0, 8), (0.5, 4)]:
        s0, s1 = make_unit_sets(rng, d_model=64, n_units=k, n_features=2,
                                overlap=rho)
        inter = len(set(s0) & set(s1))
        expect = int(round(rho * k))
        assert inter == expect, f"rho={rho} k={k}: overlap {inter} != {expect}"
        assert len(set(s0)) == k and len(set(s1)) == k, "duplicate units"
        assert len(set(s0) | set(s1)) <= 64, "too many units"
    # disjoint sets with k=8 fit in d=64 for any rho
    s0, s1 = make_unit_sets(np.random.default_rng(4), 64, 8, 2, 1.0)
    assert set(s0) == set(s1), "rho=1.0 should be identical sets"
    print("OK unit-set overlap geometry (0.0/0.5/1.0 exact, k=4 and 8)")


if __name__ == "__main__":
    test_twin_formulas_balance_independence()
    test_twin_zero_correlation_with_all_bits()
    test_no_position_t_shortcut()
    test_unit_sets_overlap_geometry()
    print("RESULT: ALL_PASS")
