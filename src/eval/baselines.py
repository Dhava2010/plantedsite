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


class PostSelectOLS:
    """Post-selection UNPENALIZED fit (lstsq) on the lasso support: ridge's
    λ was shrinking the direction — with a correct 8-unit support and 8k
    rows, OLS should recover the planted direction nearly exactly. The
    site claim stays lasso's support; only the direction is re-estimated."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose(self, X, y, z_head_direction=None):
        claim = LassoProbe(self.d, self.k).propose(X, y)
        if claim.get("abstained"):
            return claim
        support = claim["site_units"]
        Xs = X[:, support]
        w_s, _, _, _ = np.linalg.lstsq(Xs, y, rcond=None)
        w = np.zeros(self.d)
        for i, u in enumerate(support):
            w[u] = w_s[i]
        order = sorted(range(self.d), key=lambda u: -abs(w[u]))[:self.k]
        return {"site_units": [int(u) for u in order], "direction": w}


class ElasticStability:
    """Day-5 H2 candidate: elastic-net direction (L2 stabilizes coefficients
    without pure-L1's shrinkage bias) + bootstrap-stability support (majority
    of B lasso refits — fixes lasso's occasional wrong unit)."""

    def __init__(self, d_model, k, n_boot=15, seed=0):
        self.d, self.k = d_model, k
        self.n_boot, self.seed = n_boot, seed

    def propose(self, X, y, z_head_direction=None):
        from sklearn.linear_model import ElasticNet, Lasso
        # direction: elastic-net on full space (mild L2)
        en = ElasticNet(alpha=0.002, l1_ratio=0.5, max_iter=5000)
        en.fit(X, y)
        w_dir = en.coef_[:self.d]
        # site: bootstrap lasso stability (majority support)
        rng = np.random.default_rng(self.seed)
        n = len(X)
        votes = np.zeros(self.d)
        for _ in range(self.n_boot):
            idx = rng.choice(n, size=n, replace=True)
            m = Lasso(alpha=0.005, max_iter=5000)
            m.fit(X[idx], y[idx])
            supp = np.flatnonzero(np.abs(m.coef_[:self.d]) > 1e-8)
            votes[supp] += 1
        # stable units first; fall back to |elastic-net w| for ties/shortfalls
        order = sorted(range(self.d),
                       key=lambda u: (-votes[u], -abs(w_dir[u])))
        support = order[:self.k]
        if sum(votes[support]) < self.k:  # too few stable units -> abstain-ish
            support = list(np.argsort(-np.abs(w_dir))[:self.k])
        w = np.zeros(self.d)
        for u in support:
            w[u] = w_dir[u]
        return {"site_units": [int(u) for u in support], "direction": w}


class PostSelectLogit:
    """The structurally-correct direction estimator: z = σ(h·w) by
    construction (sigmoid of the z-head), so UNPENALIZED logistic regression
    on the lasso support is the consistent MLE of the planted direction —
    OLS fits the wrong link (linear on {0,1}), L1/L2 shrink. Site = lasso
    support; direction = logit MLE weights embedded back into d-space."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose(self, X, y, z_head_direction=None):
        from sklearn.linear_model import LogisticRegression
        claim = LassoProbe(self.d, self.k).propose(X, y)
        if claim.get("abstained"):
            return claim
        support = claim["site_units"]
        lr = LogisticRegression(penalty=None, max_iter=2000, solver="lbfgs")
        lr.fit(X[:, support], y.astype(int))
        w = np.zeros(self.d)
        coef = lr.coef_[0]
        for i, u in enumerate(support):
            w[u] = coef[i]
        order = sorted(range(self.d), key=lambda u: -abs(w[u]))[:self.k]
        return {"site_units": [int(u) for u in order], "direction": w}


class InterventionAnchoredLasso:
    """Day-5 H2 method (ARCHITECTURE: counterfactual intervention-consistency):
    lasso support + logit-MLE direction + ABSTENTION-ANCHORED support repair —
    ablation drops (the counterfactual: zero unit u, watch the probe margin)
    rank the claimed units; any claimed unit scoring below the best unclaimed
    candidate is swapped out. Fixes lasso's occasional wrong unit."""

    def __init__(self, d_model, k, ablation_drops):
        self.d, self.k = d_model, k
        self.drops = np.asarray(ablation_drops, dtype=np.float64)

    def propose(self, X, y, z_head_direction=None):
        from sklearn.linear_model import LogisticRegression
        claim = LassoProbe(self.d, self.k).propose(X, y)
        if claim.get("abstained"):
            return claim
        support = set(claim["site_units"])
        # intervention-anchored repair: swap claimed-low for unclaimed-high
        for _ in range(self.k):  # at most k swaps
            if not support:
                break
            worst = min(support, key=lambda u: self.drops[u])
            outside = [u for u in range(self.d) if u not in support]
            best_out = max(outside, key=lambda u: self.drops[u])
            if self.drops[best_out] > self.drops[worst]:
                support.discard(worst)
                support.add(best_out)
            else:
                break
        support = sorted(support)
        # direction: unpenalized logistic MLE on the repaired support
        lr = LogisticRegression(penalty=None, max_iter=2000, solver="lbfgs")
        lr.fit(X[:, support], y.astype(int))
        w = np.zeros(self.d)
        for i, u in enumerate(support):
            w[u] = lr.coef_[0][i]
        order = sorted(range(self.d), key=lambda u: -abs(w[u]))[:self.k]
        return {"site_units": [int(u) for u in order], "direction": w}


class DictionaryIntervention:
    """ARCHITECTURE's original H2 shape, at the DICTIONARY level: train an
    SAE, then counterfactually zero each latent (decode -> probe margin
    drop) — causal latents' decoder loadings ARE directions in unit space
    (dense, unlike ablation's magnitude-only scores). Site = top-k units by
    |pooled causal loading|; direction = the pooled loading vector."""

    def __init__(self, d_model, k, n_latents=128, steps=500, l1=0.01, seed=0):
        self.d, self.k = d_model, k
        self.n_latents, self.steps, self.l1, self.seed = n_latents, steps, l1, seed

    def propose(self, X, y, z_head_direction=None):
        from src.eval.probes import ridge_fit
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        m = self.n_latents
        W = rng.normal(size=(m, d)) / np.sqrt(d)
        Dec = rng.normal(size=(d, m)) / np.sqrt(m)
        bd = np.zeros(d)
        b = np.zeros(m)
        lr = 0.01
        Xs = X[:min(n, 4096)]
        for _ in range(self.steps):
            idx = rng.choice(len(Xs), size=min(512, len(Xs)), replace=False)
            xb = Xs[idx]
            lat = np.maximum(xb @ W.T + b, 0)
            rec = lat @ Dec.T + bd
            err = np.clip(rec - xb, -5.0, 5.0)  # bounded updates: no NaN drift
            Dec -= lr * (err.T @ lat / len(xb))
            bd -= lr * err.mean(axis=0)
            delta = np.clip((err @ Dec), -5.0, 5.0) * (lat > 0)
            W -= lr * (delta.T @ xb / len(xb) + self.l1 * np.sign(W) / m)
            b -= lr * delta.mean(axis=0)
        lat = np.maximum(X @ W.T + b, 0)
        rec = lat @ Dec.T + bd
        if not np.isfinite(rec).all():
            return RandomMethod(self.d, self.k, seed=99).propose(None) | {
                "abstained": True}
        # counterfactual margin drops per latent (through the decoder):
        # probe fit on the RECONSTRUCTION (the method judges its own
        # representation — fitting on raw X gives a margin the SAE never
        # preserves, so every drop is noise)
        lat = np.maximum(X @ W.T + b, 0)
        rec = lat @ Dec.T + bd
        w, _ = ridge_fit(rec, y)
        w = w[:d]  # slope part only (ridge_fit appends the intercept)
        margin_clean = float(np.mean((rec @ w) * (2 * y - 1)))
        drops = np.zeros(m)
        for i in range(m):
            rec_i = rec - np.outer(lat[:, i], Dec[:, i])
            drops[i] = margin_clean - float(
                np.mean((rec_i @ w) * (2 * y - 1)))
        # causal latents: positive drops, pooled decoder loadings
        causal = [i for i in range(m) if drops[i] > 0]
        if not causal:
            return RandomMethod(self.d, self.k, seed=99).propose(None) | {
                "abstained": True}
        order = sorted(causal, key=lambda i: -drops[i])[: max(self.k, 8)]
        direction = np.zeros(self.d)
        for i in order:
            direction += max(drops[i], 0) * Dec[:, i]
        if np.linalg.norm(direction) < 1e-12:
            return RandomMethod(self.d, self.k, seed=99).propose(None) | {
                "abstained": True}
        site = [int(u) for u in np.argsort(-np.abs(direction))[:self.k]]
        return {"site_units": site, "direction": direction}


class AblationLOO:
    """Leave-one-out ablation importance (model-driven; the harness computes
    per-unit probe-margin drops and calls propose_from_attr)."""

    def __init__(self, d_model, k):
        self.d, self.k = d_model, k

    def propose_from_attr(self, attr):
        order = np.argsort(-np.abs(attr))[:self.k]
        return {"site_units": [int(i) for i in order],
                "direction": np.asarray(attr, dtype=np.float64).copy()}
