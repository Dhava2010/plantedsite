"""Aggregate the counterfactual pattern across ALL L1 cells: zero & scramble
near chance, control intact (>= clean - 0.08)."""
import glob
import json
import pathlib

rows = []
for p in sorted(glob.glob(
        str(pathlib.Path(__file__).resolve().parents[1] /
            "results/counterfactual_*_L1.json"))):
    j = json.loads(pathlib.Path(p).read_text())
    tag = pathlib.Path(p).name.replace("counterfactual_", "").replace(
        "_L1.json", "")
    clean = j["clean"]["mean"][0]
    zero = j["zero_S0"]["mean"][0]
    scr = j["scramble_S0"]["mean"][0]
    ctrl = j["zero_random"]["mean"][0]
    ok = zero <= 0.65 and scr <= 0.65 and ctrl >= clean - 0.08
    rows.append((tag, clean, zero, scr, ctrl, ok))
    print(f"{tag:24s} clean={clean:.4f} zero={zero:.4f} "
          f"scramble={scr:.4f} ctrl={ctrl:.4f} {'PASS' if ok else 'FAIL'}")
n_ok = sum(r[5] for r in rows)
print(f"\n{n_ok}/{len(rows)} cells hold the pattern "
      "(zero<=0.65, scramble<=0.65, control>=clean-0.08)")
