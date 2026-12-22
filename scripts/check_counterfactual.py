"""Verify PAPER §4.7's counterfactual table against the per-seed JSONs
(results/counterfactual_*.json — mean/min/max over 5 stream seeds).

Checks the fully-qualified rows (A and D: mean AND ranges) plus the
compressed B/C/E means. Exit 0 if all match within 0.0005.

  /usr/bin/python3 scripts/check_counterfactual.py
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
paper = (ROOT / "docs/PAPER.md").read_text()

def load(tag, layer):
    return json.loads(
        (ROOT / f"results/counterfactual_{tag}_L{layer}.json").read_text())

claims = []  # (label, claimed, actual)

# --- A L1 (5-seed CI rows)
a = load("taskA_seed0", 1)
for key, claimed in (("clean", (0.9854, 0.9840, 0.9868)),
                     ("zero_S0", (0.4779, 0.4560, 0.5011)),
                     ("scramble_S0", (0.5066, 0.4989, 0.5160)),
                     ("zero_random", (0.9622, 0.9310, 0.9779))):
    got = (round(a[key]["mean"][0], 4), round(a[key]["min"][0], 4),
           round(a[key]["max"][0], 4))
    claims.append((f"A L1 {key}", claimed, got))

# --- D L1 (both features)
d = load("taskD_o0.0_seed0", 1)
for key, idx, claimed in (
        ("clean", 0, (0.9674, 0.9634, 0.9708)),
        ("clean", 1, (0.9492, 0.9465, 0.9559)),
        ("zero_S0", 0, (0.5304, 0.5046, 0.5456)),
        ("zero_S0", 1, (0.9190, 0.8999, 0.9356)),
        ("zero_S1", 0, (0.9330, 0.9240, 0.9494)),
        ("zero_S1", 1, (0.5057, 0.4975, 0.5130)),
        ("zero_random", 0, (0.9538, 0.9402, 0.9630)),
        ("zero_random", 1, (0.9112, 0.8822, 0.9395))):
    got = (round(d[key]["mean"][idx], 4), round(d[key]["min"][idx], 4),
           round(d[key]["max"][idx], 4))
    claims.append((f"D L1 {key}[z{idx}]", claimed, got))

# --- compressed means for B, C, E (paper quotes single values)
for tag, key, idx, claimed in (
        ("taskB_seed0", "zero_S0", 0, 0.4993),
        ("taskB_seed0", "scramble_S0", 0, 0.4980),
        ("taskB_seed0", "clean", 0, 0.9963),
        ("taskC_seed0", "zero_S0", 0, 0.5052),
        ("taskC_seed0", "scramble_S0", 0, 0.5081),
        ("taskC_seed0", "clean", 0, 0.9728),
        ("taskE_seed0", "zero_S0", 0, 0.6029),
        ("taskE_seed0", "scramble_S0", 0, 0.4924),
        ("taskE_seed0", "clean", 0, 0.9920)):
    j = load(tag, 1)
    got = round(j[key]["mean"][idx], 4)
    claims.append((f"{tag[:6]} L1 {key}", (claimed,), (got,)))

ok = True
for label, claimed, got in claims:
    match = all(abs(c - g) < 0.0005 for c, g in zip(claimed, got))
    ok &= match
    print(f"  {label:28s} paper={claimed} source={got} "
          f"{'MATCH' if match else 'DIFF'}")

# --- L2 diffusion claims (A/B/C/E zero_S0 means + D selectivity)
for tag, layer, key, idx, claimed in (
        ("taskA_seed0", 2, "zero_S0", 0, 0.6081),
        ("taskB_seed0", 2, "zero_S0", 0, 0.6442),
        ("taskC_seed0", 2, "zero_S0", 0, 0.5705),
        ("taskE_seed0", 2, "zero_S0", 0, 0.6761)):
    j = load(tag, layer)
    got = round(j[key]["mean"][idx], 4)
    match = abs(claimed - got) < 0.0005
    ok &= match
    print(f"  {tag[:6]} L2 {key:12s} paper={claimed} source={got} "
          f"{'MATCH' if match else 'DIFF'}")

print("COUNTERFACTUAL CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
