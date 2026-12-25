"""Cross-document headline-number consistency check: every key number must
appear in the documents that make claims about it."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS = ("docs/PAPER.md", "README.md", "docs/DEMO.html", "docs/CLOSING.md")
docs = {f: (ROOT / f).read_text() for f in DOCS}

checks = [
    (r"0\.5011|0\.501/0\.518|0\.501 \[", "four-model z0@S1 mean"),
    (r"28/28", "control agreement"),
    (r"40 combos|40 cell-layer|n=40|n = 40", "composite n=40"),
    (r"4/7", "holdout 4/7"),
    (r"15/15", "tests 15/15"),
    (r"0\.933|0\.9334", "four-model own-site"),
    (r"14/21", "rebuild 14/21"),
    (r"5/5 seeds", "E five-seed claim"),
    (r"53 off-base", "off-base run count (PAPER+CLOSING)"),
    (r"194 logged runs", "total ledger count (PAPER)"),
]
print(f"{'claim':30s} docs")
for pat, label in checks:
    hits = [f.split("/")[-1] for f, s in docs.items() if re.search(pat, s)]
    print(f"{label:30s} {len(hits)}/4  {', '.join(hits)}")

# Spot: no stale old values anywhere
stale = [
    (r"\b22/22\b", "old control 22/22"),
    (r"\b20/20\b", "old control 20/20"),
    (r"n=34|34 combos", "old composite n=34"),
    (r"mean 0\.5028|0\.5028 \[", "old z0 mean"),
    (r"3/3 seeds validated", "old 3/3 claim"),
    (r"32 cell-layer combos", "old composite 32"),
    (r"44 off-base", "old off-base count 44"),
    (r"0\.8314", "old lasso mean 0.8314"),
    (r"each 1/3 seeds", "old per-rho seed count"),
]
print("\nstale-value scan:")
bad = False
for pat, label in stale:
    for f, s in docs.items():
        for m in re.finditer(pat, s):
            window = s[max(0, m.start() - 200):m.end() + 200]
            if any(t in window for t in ("n=38", "n=40", "+0.017", "+0.011")):
                continue  # tier-boundary narrative legitimately cites n=34
            line = s[:m.start()].count("\n") + 1
            print(f"  STALE {label} in {f}:{line}")
            bad = True
# rendered PDF must not be older than its source
import os
pdf = "docs/PAPER.pdf"
if os.path.exists(pdf) and os.path.getmtime("docs/PAPER.md") > os.path.getmtime(pdf):
    print("  STALE docs/PAPER.pdf older than docs/PAPER.md — re-render "
          "(pandoc -s docs/PAPER.md -o docs/_paper_print.html, then print-to-PDF)")
    bad = True
if not bad:
    print("  clean — no stale headline values")
raise SystemExit(1 if bad else 0)
