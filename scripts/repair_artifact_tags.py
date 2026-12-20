"""Repair artifacts written under train-seed tags (pre-tag_seed-fix runs).

For every cell in <out>/attempts_log.jsonl whose PASSING attempt trained at
seed+10000*k, the artifacts were written as taskX_seed{train_seed}_*; the
matrix/baselines read taskX_seed{cell}_*. This script renames the PASSING
attempt's files onto the cell tag (overwriting the stale attempt-0 files),
so the report/oracle/model under the cell tag is the validated one.

  /usr/bin/python3 scripts/repair_artifact_tags.py [results/matrix]
"""
import sys
import json
import pathlib
import shutil


def main():
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                            else "results/matrix")
    attempts = [json.loads(x) for x in
                (out_dir / "attempts_log.jsonl").read_text().splitlines() if x]
    # cell -> first PASS attempt
    pass_at = {}
    for a in attempts:
        key = (a["task"], a["seed"])
        if a["gate"] == "PASS" and key not in pass_at:
            pass_at[key] = a
    renamed = 0
    for (task, cell_seed), a in sorted(pass_at.items()):
        train_seed = a["train_seed"]
        if train_seed == cell_seed:
            print(f"{task}-s{cell_seed}: already correct (attempt {a['attempt']})")
            continue
        src_tag = f"task{task}_seed{train_seed}"
        dst_tag = f"task{task}_seed{cell_seed}"
        for suffix in ("_report.json",):
            src, dst = out_dir / f"{src_tag}{suffix}", out_dir / f"{dst_tag}{suffix}"
            if src.exists():
                # GUARD: never clobber with a non-PASS report — fixed-code runs
                # write cell-tags directly, and a stale FAIL file at the old
                # train-seed tag is a poisoned decoy (bit us once).
                try:
                    src_gate = json.loads(src.read_text()).get("gate")
                except Exception:
                    src_gate = None
                if src_gate != "PASS":
                    print(f"  SKIP {src.name} (gate={src_gate}, not PASS)")
                    continue
                shutil.copyfile(src, dst)
                renamed += 1
                print(f"  {src.name} -> {dst.name}")
        for sub, suffix in (("oracles", ".json"), ("models", ".pt")):
            src = out_dir / sub / f"{src_tag}{suffix}"
            dst = out_dir / sub / f"{dst_tag}{suffix}"
            if src.exists():
                shutil.copyfile(src, dst)
                renamed += 1
                print(f"  {sub}/{src.name} -> {sub}/{dst.name}")
    print(f"\nrepaired {renamed} files for {len(pass_at)} validated cells")


if __name__ == "__main__":
    main()
