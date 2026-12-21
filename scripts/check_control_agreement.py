"""Data-level control-benchmark agreement check (Day-4, ARCHITECTURE §evaluation).

The probe machinery must read what IS readable at each level and what is NOT,
on every validated cell:

  C1 input features readable at layer 0   flag_t @ layer0 >= 0.90
  C2 no z-shortcut at layer 0             z leakage @ layer0 <= 0.75
  C3 planted site readable                site probe        >= 0.90
  C4 no direction leak at layer 0         dir cos  @ layer0 <= 0.75
  C5 the benchmark's premise holds        site probe - z@layer0 >= 0.15

If any cell fails, the metric machinery (not the methods) is suspect.

  /usr/bin/python3 scripts/check_control_agreement.py [results/matrix]
"""
import sys
import json
import pathlib


def main():
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                            else "results/matrix")
    rows = []
    for p in sorted(out_dir.glob("task*_report.json")):
        if p.name.startswith("legacy_"):
            continue
        r = json.loads(p.read_text())
        if r.get("gate") != "PASS":
            continue
        layer0_flags = r.get("flag_probes_per_layer", {}).get("layer0", {})
        # current-bit probes under any naming: flag_t (A/B), fA_t/fB_t (C),
        # f1_t/f2_t (D) — ALL input streams must be readable at layer 0
        curr = [v for k, v in layer0_flags.items() if k.endswith("_t")]
        flag0 = min(curr) if curr else None
        leak0 = r["leakage_probes_per_layer"]["layer0"]["balanced_acc"]
        site = r["site_probe"]["balanced_acc"]
        dir0 = (r.get("direction_cosine_per_layer", {}).get("layer0"))
        checks = {
            "C1_flag_readable": flag0 is not None and flag0 >= 0.90,
            "C2_no_z_shortcut": leak0 <= 0.75,
            "C3_site_readable": site >= 0.90,
            "C4_no_dir_leak": dir0 is None or dir0 <= 0.75,
            "C5_site_beats_layer0": (site - leak0) >= 0.15,
        }
        rows.append((p.stem.replace("_report", ""), flag0, leak0, site,
                     dir0, checks))

    print("| cell | flag_t@L0 | z@L0 | site | dir@L0 | verdict |")
    print("|---|---|---|---|---|---|")
    n_ok = 0
    for name, f0, l0, s, d0, checks in rows:
        ok = all(checks.values())
        n_ok += ok
        fails = [k for k, v in checks.items() if not v]
        verdict = "PASS" if ok else "FAIL(" + ",".join(fails) + ")"
        fmt = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        print(f"| {name} | {fmt(f0)} | {fmt(l0)} | {fmt(s)} | {fmt(d0)} "
              f"| {verdict} |")
    print(f"\nCONTROL AGREEMENT: {n_ok}/{len(rows)} cells pass all checks")
    sys.exit(0 if n_ok == len(rows) and rows else 1)


if __name__ == "__main__":
    main()
