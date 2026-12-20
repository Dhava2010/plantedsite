"""Entanglement table (PAPER §4.4): own-site vs cross-site probes per D cell.

Reads results/matrix/taskD_*_report.json (multi-feature cells) and prints
rho | own site (min) | z0@S1 | z1@S0 | gate | CE — the cross-site probes
z_i read at the OTHER feature's planted units are the entanglement diagnostic:
at rho=0 they must sit near chance (disjoint units, independent features), at
rho>0 shared units make cross-readout rise with the overlap.

  /usr/bin/python3 scripts/summarize_entanglement.py [results/matrix]
"""
import sys
import json
import pathlib


def main():
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                            else "results/matrix")
    rows = []
    for p in sorted(out_dir.glob("taskD_*_seed*_report.json")):
        if p.name.startswith("legacy_"):
            continue
        r = json.loads(p.read_text())
        cross = r.get("cross_site_probes") or {}
        # cross keys look like "z0@S1" / "z1@S0" (balanced accs)
        c01 = cross.get("z0@S1", cross.get("z0_at_S1"))
        c10 = cross.get("z1@S0", cross.get("z1_at_S0"))
        own = r["site_probe"]["balanced_acc"]
        # parse rho from tag: taskD_o0.5_seed0
        rho = "?"
        if "_o" in p.stem:
            rho = p.stem.split("_o")[1].split("_")[0]
        rows.append({
            "tag": p.stem.replace("_report", ""), "rho": rho,
            "own_min": own, "z0@S1": c01, "z1@S0": c10,
            "gate": r["gate"], "heldout": r.get("heldout_lm_ce"),
            "n_features": r.get("n_features"),
        })
    if not rows:
        print("no D reports found")
        return
    print("| cell | rho | own site (min) | z0@S1 | z1@S0 | gate | held-out CE |")
    print("|---|---|---|---|---|---|---|")
    for x in rows:
        f = lambda v: f"{v:.4f}" if isinstance(v, (int, float)) else str(v)
        print(f"| {x['tag']} | {x['rho']} | {f(x['own_min'])} | {f(x['z0@S1'])} "
              f"| {f(x['z1@S0'])} | {x['gate']} | {f(x['heldout'])} |")
    (out_dir.parent / "entanglement_table.md").write_text(
        "\n".join([
            "| cell | rho | own site (min) | z0@S1 | z1@S0 | gate | held-out CE |",
            "|---|---|---|---|---|---|---|"] + [
            f"| {x['tag']} | {x['rho']} | {x['own_min']} | {x['z0@S1']} | "
            f"{x['z1@S0']} | {x['gate']} | {x['heldout']} |" for x in rows
        ]) + "\n")
    print(f"\nwrote results/entanglement_table.md ({len(rows)} cells)")


if __name__ == "__main__":
    main()
