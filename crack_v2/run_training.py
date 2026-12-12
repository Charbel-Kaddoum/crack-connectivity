"""Run every training job of the plan, one after another (about 70-90 min on an RTX 4060).

    python run_training.py --data "C:/.../DeepCrack" --manifest split_manifest_seed42_audited.json

Stage 1  baseline seed 42, and soft-clDice at weights 0.1, 0.2, 0.5 (seed 42)
Stage 2  choose the soft-clDice weight on VALIDATION only:
         highest validation clDice among weights whose validation Dice is within
         1 point of the seed-42 baseline (otherwise the highest Dice)
Stage 3  baseline seeds 43, 44 and the chosen weight with seeds 43, 44

Finished runs are skipped, so you can stop and restart this script safely.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = (0.1, 0.2, 0.5)
EXTRA_SEEDS = (43, 44)


def name(weight, seed):
    return f"baseline_s{seed}" if weight == 0 else f"cldice_w{weight:g}_s{seed}"


def run(a, weight, seed):
    out = a.runs / name(weight, seed)
    cmd = [sys.executable, str(HERE / "train.py"), "--data", str(a.data), "--manifest", str(a.manifest),
           "--out", str(out), "--cl-weight", str(weight), "--seed", str(seed), "--epochs", str(a.epochs)]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    print("\n=== " + out.name + " ===", flush=True)
    subprocess.run(cmd, check=True)
    return json.loads((out / "run.json").read_text())["best"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--limit", type=int, default=0, help="debug only")
    a = p.parse_args()
    a.runs.mkdir(parents=True, exist_ok=True)

    base = run(a, 0.0, 42)
    soft = {w: run(a, w, 42) for w in WEIGHTS}
    ok = {w: b for w, b in soft.items() if b["val_dice"] >= base["val_dice"] - 0.01}
    pool = ok or soft
    key = "val_cldice" if ok else "val_dice"
    chosen = max(pool, key=lambda w: pool[w][key])
    choice = dict(chosen_weight=chosen, rule="max val clDice among weights with val Dice >= baseline - 1 point",
                  fallback_used=not ok, baseline_seed42=base, candidates={str(w): b for w, b in soft.items()})
    (a.runs / "chosen_weight.json").write_text(json.dumps(choice, indent=2))
    print(f"\nChosen soft-clDice weight: {chosen}  ({choice['rule']})", flush=True)

    for seed in EXTRA_SEEDS:
        run(a, 0.0, seed)
        run(a, chosen, seed)
    print("\nAll training finished. Next: python predict.py ... --split validation")


if __name__ == "__main__":
    main()
