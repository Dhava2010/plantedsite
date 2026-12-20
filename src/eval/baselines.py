"""Baseline methods for the PlantedSite benchmark (Day-3).

Each method inspects the model / layer activations WITHOUT oracle access and
returns {"site_units": [...k ids...], "direction": float[d_model]} — scored by
src/eval.methods.score_claim against the planted oracle.

Baselines (the bar any new method must clear):
  RidgeTopK   — linear probe of z on the full layer; site = top-k |w| units.
                (The benchmark's own measurement primitive — a strong,
                honest baseline: probes FIND z but do they SELECT the site?)
  PCA         — top principal component of the layer; direction = PC1 if it
                correlates with z above threshold, else abstains to random.
  FastICA     — whitening + independent components; pick the IC most
                correlated with z.
  SAE         — sparse autoencoder (L1) on the layer; pick the dictionary
                element most correlated with z; site = its top-k loadings.
  Attribution — |grad_z . activation| per unit (attribution patching style);
                site = top-k units, direction = the signed gradient.
"""
import numpy as np

from src.eval.methods import RandomMethod


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else 0.0


class RidgeTopK:
    """Probe-weight top-k selection (the measurement primitive as a method)."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose(self, X, y, z_head_direction=None):
        from src.eval.probes import ridge_fit
        w, _ = ridge_fit(X, y)
        wd = w[:self.d]
        order = np.argsort(-np.abs(wd))[:self.k]
        return {"site_units": [int(i) for i in order],
                "direction": wd.copy()}


class PCABaseline:
    def __init__(self, d_model, k, threshold=0.05):
        self.d, self.k, self.thr = d_model, k, threshold
        self._rng = np.random.default_rng(0)

    def propose(self, X, y, z_head_direction=None):
        Xc = X - X.mean(axis=0)
        # top principal direction via power iteration on the covariance
        v = np.linalg.norm(Xc, axis=1)
        v = Xc[np.argmax(v)] / (np.linalg.norm(Xc[np.argmax(v)]) + 1e-12)
        for _ in range(50):
            v = Xc.T @ (Xc @ v)
            n = np.linalg.norm(v)
            if n < 1e-12:
                break
            v = v / n
        if abs(_corr(X @ v, y)) < self.thr:
            # abstains: no z-signal in PC1 -> random claim (like a failed method)
            c = RandomMethod(self.d, self.k, seed=99).propose(None)
            c["abstained"] = True  # no signal above threshold -> abstain
            return c
        order = np.argsort(-np.abs(v))[:self.k]
        return {"site_units": [int(i) for i in order], "direction": v.copy()}


class FastICABaseline:
    def __init__(self, d_model, k, n_components=16, seed=0):
        self.d, self.k, self.nc = d_model, k, n_components
        self.seed = seed

    def propose(self, X, y, z_head_direction=None):
        rng = np.random.default_rng(self.seed)
        Xc = X - X.mean(axis=0)
        # whitening via PCA of the covariance (eigh, keep nc comps)
        cov = np.cov(Xc, rowvar=False)
        evals, evecs = np.linalg.eigh(cov)
        keep = np.argsort(-evals)[:self.nc]
        evals, evecs = evals[keep], evecs[:, keep]
        evals = np.maximum(evals, 1e-12)
        white = (evecs / np.sqrt(evals)).T @ Xc.T  # [nc, N]
        comps = rng.normal(size=(self.nc, self.nc))
        comps /= np.linalg.norm(comps, axis=1, keepdims=True) + 1e-12
        for _ in range(200):
            u = comps @ white
            g = np.tanh(u)
            comps = (g @ u.T) / white.shape[1] - comps * (1 - g ** 2).mean(axis=1)[:, None]
            comps /= np.linalg.norm(comps, axis=1, keepdims=True) + 1e-12
        # back to unit space: component direction = evecs @ (white_map^-1 ...)
        # white row w maps to unit-space direction evecs @ (w * sqrt(evals))^-1 —
        # use the loading of each IC on the original units:
        best, best_c = None, -1.0
        for i in range(self.nc):
            w = evecs @ (comps[i] / np.sqrt(evals))  # direction in unit space
            c = abs(_corr(X @ w, y))
            if c > best_c:
                best, best_c = w, c
        if best_c < 0.05:
            c = RandomMethod(self.d, self.k, seed=99).propose(None)
            c["abstained"] = True  # no signal above threshold -> abstain
            return c
        order = np.argsort(-np.abs(best))[:self.k]
        return {"site_units": [int(i) for i in order], "direction": best.copy()}


class SAEBaseline:
    """Sparse autoencoder on the layer; pick the latent most correlated with z."""

    def __init__(self, d_model, k, n_latents=32, l1=0.03, steps=600, seed=0):
        self.d, self.k = d_model, k
        self.n_latents, self.l1, self.steps, self.seed = n_latents, l1, steps, seed

    def propose(self, X, y, z_head_direction=None):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        W = rng.normal(size=(self.n_latents, d)) / np.sqrt(d)
        b = np.zeros(self.n_latents)
        Dec = rng.normal(size=(d, self.n_latents)) / np.sqrt(self.n_latents)
        bd = np.zeros(d)
        lr = 0.05
        Xs = X[: min(n, 4096)]
        ys = y[: min(n, 4096)]
        for _ in range(self.steps):
            idx = rng.choice(len(Xs), size=min(512, len(Xs)), replace=False)
            xb, yb = Xs[idx], ys[idx]
            lat = np.maximum(xb @ W.T + b, 0)          # ReLU encoder
            rec = lat @ Dec.T + bd
            err = rec - xb
            # decoder/encoder gradients (tied-ish Hebbian + error terms)
            Dec -= lr * (err.T @ lat / len(xb) + self.l1 * np.sign(Dec) * 0.0)
            bd -= lr * err.mean(axis=0)
            delta = (err @ Dec) * (lat > 0)
            W -= lr * (delta.T @ xb / len(xb) + self.l1 * np.sign(W) / self.n_latents)
            b -= lr * delta.mean(axis=0)
        lat = np.maximum(X @ W.T + b, 0)
        best, best_c = None, -1.0
        for i in range(self.n_latents):
            c = abs(_corr(lat[:, i], y))
            if c > best_c:
                best, best_c = W[i], c
        if best_c < 0.05:
            c = RandomMethod(self.d, self.k, seed=99).propose(None)
            c["abstained"] = True  # no signal above threshold -> abstain
            return c
        order = np.argsort(-np.abs(best))[:self.k]
        return {"site_units": [int(i) for i in order], "direction": best.copy()}


class AttributionBaseline:
    """|grad of a probe-logit w.r.t. each unit's activation| — needs the model;
    see scripts/run_baselines.py for the gradient collection."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose_from_attr(self, attr):
        """attr: float[d_model] attribution scores (already |grad*act| summed)."""
        order = np.argsort(-np.abs(attr))[:self.k]
        return {"site_units": [int(i) for i in order],
                "direction": np.asarray(attr, dtype=np.float64).copy()}


class StabilityRidge:
    """Bootstrap stability selection: refit the ridge probe on B resamples,
    score each unit by how often it lands in that refit's top-m |w|, claim the
    top-k most stable units. Direction = mean probe weight."""

    def __init__(self, d_model, k, n_boot=20, top_m=4, seed=0):
        self.d, self.k = d_model, k
        self.n_boot, self.top_m, self.seed = n_boot, top_m, seed

    def propose(self, X, y, z_head_direction=None):
        from src.eval.probes import ridge_fit
        rng = np.random.default_rng(self.seed)
        n = len(X)
        counts = np.zeros(self.d)
        acc_w = np.zeros(self.d)
        for _ in range(self.n_boot):
            idx = rng.choice(n, size=n, replace=True)
            w, _ = ridge_fit(X[idx], y[idx])
            wd = w[:self.d]
            counts[np.argsort(-np.abs(wd))[:self.top_m]] += 1
            acc_w += wd
        mean_w = acc_w / self.n_boot
        order = sorted(range(self.d), key=lambda u: (-counts[u], -abs(mean_w[u])))
        return {"site_units": [int(u) for u in order[:self.k]],
                "direction": mean_w}


class LassoProbe:
    """L1 probe: selection IS the support (sklearn Lasso). alpha grid, pick the
    support closest to k preferring sizes in [k, 2k]."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose(self, X, y, z_head_direction=None):
        from sklearn.linear_model import Lasso
        best = None
        for alpha in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1):
            m = Lasso(alpha=alpha, max_iter=5000, fit_intercept=True)
            m.fit(X, y)
            supp = np.flatnonzero(np.abs(m.coef_[:self.d]) > 1e-8)
            if len(supp) == 0:
                continue
            ok = len(supp) >= self.k and len(supp) <= 2 * self.k
            score = (0 if ok else 1, abs(len(supp) - self.k))
            if best is None or score < best[0]:
                best = (score, m.coef_[:self.d].copy(), supp)
        if best is None:
            c = RandomMethod(self.d, self.k, seed=99).propose(None)
            c["abstained"] = True  # no signal above threshold -> abstain
            return c
        _, w, supp = best
        order = sorted(supp, key=lambda u: -abs(w[u]))[:self.k]
        return {"site_units": [int(u) for u in order], "direction": w}


class PostSelectRidge:
    """Select-then-estimate (the H2 candidate): choose the support with a
    selection method (lasso by default), then re-estimate the direction with
    ridge ON THE SUPPORT ONLY — L1 shrinks coefficients (biased directions,
    cos 0.845-0.998); an unpenalized post-selection fit removes that bias
    while keeping the support's sparsity."""

    def __init__(self, d_model, k, selector="lasso"):
        self.d, self.k = d_model, k
        self.selector = selector

    def propose(self, X, y, z_head_direction=None):
        from src.eval.probes import ridge_fit
        if self.selector == "lasso":
            claim = LassoProbe(self.d, self.k).propose(X, y)
            if claim.get("abstained"):
                return claim
            support = claim["site_units"]
        else:  # ablation selector needs attrs; harness passes precomputed — skip
            claim = RidgeTopK(self.d, self.k).propose(X, y)
            support = claim["site_units"]
        # ridge on the support columns only, then embed back into d-vector
        Xs = X[:, support]
        w_s, _ = ridge_fit(Xs, y)
        w = np.zeros(self.d)
        for i, u in enumerate(support):
            w[u] = w_s[i]
        order = sorted(range(self.d), key=lambda u: -abs(w[u]))[:self.k]
        return {"site_units": [int(u) for u in order], "direction": w}


class AblationLOO:
    """Leave-one-out ablation importance (model-driven; the harness computes
    per-unit probe-margin drops and calls propose_from_attr)."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose_from_attr(self, attr):
        order = np.argsort(-np.abs(attr))[:self.k]
        return {"site_units": [int(i) for i in order],
                "direction": np.asarray(attr, dtype=np.float64).copy()}
