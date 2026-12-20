"""Ridge-probe utilities shared by training diagnostics and benchmark scoring.

Probe = ridge regression (lam=1e-3) fit on the FIRST half of the rows, scored on
the SECOND half. Gate metric is BALANCED accuracy — z is near-balanced but raw
accuracy would flatter an uninformative probe anyway.

macOS Accelerate BLAS emits spurious fp warnings on plain finite GEMMs; we
assert finiteness explicitly instead of trusting the warnings.
"""
import numpy as np

np.seterr(over="ignore", divide="ignore", invalid="ignore")

RIDGE = 1e-3


def ridge_fit(X, y, lam=RIDGE):
    if not np.isfinite(X).all():
        raise FloatingPointError(f"non-finite activations: {int((~np.isfinite(X)).sum())} entries")
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    n = len(Xb) // 2
    A = Xb[:n].T @ Xb[:n] + lam * np.eye(Xb.shape[1])
    w = np.linalg.solve(A, Xb[:n].T @ y[:n])
    if not np.isfinite(w).all():
        raise FloatingPointError("non-finite probe weights")
    return w, Xb


def probe_metrics(X, y, lam=RIDGE):
    """Returns (balanced_accuracy, raw_accuracy) on the held-out half."""
    w, Xb = ridge_fit(X, y, lam)
    pred = (Xb[len(Xb) // 2:] @ w) > 0.5
    yt = y[len(Xb) // 2:] > 0.5
    pos, neg = yt.sum(), (~yt).sum()
    tpr = (pred & yt).sum() / max(pos, 1)
    tnr = ((~pred) & (~yt)).sum() / max(neg, 1)
    return float((tpr + tnr) / 2), float((pred == yt).mean())
