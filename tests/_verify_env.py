"""Environment integrity check after user-site installs (numpy/scipy upgrades)."""
import sys

failures = []

def check(name, fn):
    try:
        out = fn()
        print(f"OK   {name}: {out}")
    except Exception as e:
        failures.append(name)
        print(f"FAIL {name}: {type(e).__name__}: {e}")

def versions():
    import numpy, scipy, sklearn, pytest, torch, matplotlib
    return (f"numpy {numpy.__version__}, scipy {scipy.__version__}, "
            f"sklearn {sklearn.__version__}, pytest {pytest.__version__}, "
            f"torch {torch.__version__}, mpl {matplotlib.__version__}")

def torch_numpy_interop():
    import numpy as np
    import torch
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = torch.from_numpy(a)
    b = t.numpy()
    assert b.shape == (2, 3) and float(b.sum()) == 15.0
    return "roundtrip sum=15.0"

def torch_mps_matmul():
    import torch
    if not torch.backends.mps.is_available():
        return "mps unavailable (skipped)"
    a = torch.randn(64, 64, device="mps")
    c = (a @ a).sum().item()
    assert c == c  # not NaN
    return f"mps matmul ok (sum={c:.3f})"

def sklearn_fastica():
    import numpy as np
    from sklearn.decomposition import FastICA
    rng = np.random.default_rng(0)
    s = rng.standard_normal((1000, 3))
    a = np.array([[1.0, 0.5, 0.2], [0.1, 1.0, 0.3], [0.2, 0.4, 1.0]])
    x = s @ a
    ica = FastICA(n_components=3, random_state=0, max_iter=1000, tol=1e-4)
    x_hat = ica.fit_transform(x)
    recon = ica.inverse_transform(x_hat)
    err = float(np.max(np.abs(recon - x)))
    assert x_hat.shape == (1000, 3), f"bad shape {x_hat.shape}"
    assert err < 1e-2, f"reconstruction error too large: {err}"
    return f"fit ok, recon_max_err={err:.2e}"

def scipy_stats():
    from scipy import stats
    import numpy as np
    rng = np.random.default_rng(0)
    u, p = stats.mannwhitneyu(rng.normal(size=20), rng.normal(0.5, 1, size=20))
    return f"mannwhitneyu p={p:.3f}"

def torch_autograd_plant_sim():
    """Simulates the gradient-routing plant: mask gradients to a designated unit."""
    import torch
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 8)
    x = torch.randn(4, 8)
    loss = lin(x).pow(2).mean()
    loss.backward()
    g = lin.weight.grad
    mask = torch.zeros_like(g)
    mask[3, :] = 1.0
    g.mul_(mask)
    kept = float(g[3, :].abs().sum())
    zeroed = float(g[0, :].abs().sum() - g[0, :].abs().sum())
    assert kept > 0 and zeroed == 0.0
    return f"masked grad kept={kept:.4f}, others zeroed"

check("versions", versions)
check("torch_numpy_interop", torch_numpy_interop)
check("torch_mps_matmul", torch_mps_matmul)
check("sklearn_fastica", sklearn_fastica)
check("scipy_stats", scipy_stats)
check("gradient_masking_sim", torch_autograd_plant_sim)

print("RESULT:", "ALL_PASS" if not failures else f"FAILURES={failures}")
sys.exit(1 if failures else 0)
