import sys

print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__)
print("mps_available", torch.backends.mps.is_available())
print("cuda_available", torch.cuda.is_available())
for m in ("numpy", "scipy", "pytest", "sklearn", "matplotlib"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "present"))
    except Exception:
        print(m, "MISSING")
