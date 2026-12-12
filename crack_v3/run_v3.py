"""Run the whole v3 training plan, one job after another. Finished runs are skipped, so the
script can be stopped and restarted safely.

    python run_v3.py --data D --manifest M --v2 ..\\crack_v2                       (DeepCrack only)
    python run_v3.py --data D --manifest M --v2 ..\\crack_v2 --external ext\\index.json   (+ pretraining)

Stage 1  seed 42 of three arms, all with the ImageNet ResNet-34 U-Net:
           r34            BCE + soft Dice                 (architecture alone)
           r34_srec       + Skeleton Recall (weight 1.0)   (topology-aware loss)
           r34_srec_aff   + auxiliary affinity head (0.5) (connectivity / separation signal)
Stage 2  choose the arm on VALIDATION (same rule as select_v3.py, matched FP rate, seed 42),
         then seeds 43 and 44 for the chosen arm and for r34 (so the loss effect can be
         separated from the architecture effect). Writes runs_v3/chosen_arm.json.
Stage 3  only with --external: pretrain the chosen arm on the external training images
         (DeepCrack-overlapping images already removed by prepare_external.py), then
         fine-tune on DeepCrack with seeds 42, 43, 44 (arm name ext_<arm>).
Afterwards: predict_v3.py --split validation, then select_v3.py.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {"r34": dict(srec=0.0, aff=0.0),
        "r34_srec": dict(srec=1.0, aff=0.0),
        "r34_srec_aff": dict(srec=1.0, aff=0.5)}
SEEDS = (42, 43, 44)


def train(a, name, arm_cfg, seed, extra=()):
    out = a.runs / f"{name}_s{seed}" if seed is not None else a.runs / name
    cmd = [sys.executable, str(HERE / "train_v3.py"), "--data", str(a.data), "--manifest", str(a.manifest),
           "--out", str(out), "--srec", str(arm_cfg["srec"]), "--aff", str(arm_cfg["aff"]),
           "--seed", str(seed if seed is not None else 42), "--iters", str(a.iters), *map(str, extra)]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    if a.no_imagenet:
        cmd += ["--no-imagenet"]
    print("\n=== " + out.name + " ===", flush=True)
    subprocess.run(cmd, check=True)
    return out


def predict_val(a, only):
    cmd = [sys.executable, str(HERE / "predict_v3.py"), "--data", str(a.data), "--manifest", str(a.manifest),
           "--split", "validation", "--runs", str(a.runs), "--only", *only]
    subprocess.run(cmd, check=True)


def choose_arm(a):
    sys.path.insert(0, str(HERE))
    from common import load_manifest
    from evaluation import load_probs, load_refs
    from select_v3 import choose, evaluate_method, matched_threshold, v2_reference, val_sites
    refs = load_refs(a.data, load_manifest(a.manifest)["validation"])
    sites = val_sites(refs)
    cfg2, v2m = v2_reference(a, refs, sites)
    base = next(m for m in v2m if m["name"] == "v2 Baseline")
    cands = []
    for arm in ARMS:
        probs = {42: load_probs(a.runs / f"{arm}_s42", "validation")}
        t, _ = matched_threshold(list(probs.values()), refs, cfg2["reference_fp_rate"])
        m, _ = evaluate_method(arm, probs, refs, sites, t)
        cands.append(dict(arm=arm, threshold=t, **m))
        print(f"{arm:14s} t={t:.3f} Dice {m['mean_dice']:.4f} continuous {m['continuity_continuous']:.0f} "
              f"merges {m['total_merged_pred_tol']:.0f}")
    best = choose(cands, base)
    info = dict(chosen_arm=best["arm"], rule="select_v3.choose on seed 42, matched FP", v2_baseline=base,
                candidates=cands)
    (a.runs / "chosen_arm.json").write_text(json.dumps(info, indent=2, default=float))
    print(f"Chosen arm: {best['arm']}")
    return best["arm"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--v2", type=Path, required=True, help="crack_v2 folder (runs/ and results/frozen_config.json)")
    p.add_argument("--runs", type=Path, default=Path("runs_v3"))
    p.add_argument("--external", type=Path, help="ext/index.json from prepare_external.py (enables stage 3)")
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--pretrain-iters", type=int, default=6000)
    p.add_argument("--limit", type=int, default=0, help="debug only")
    p.add_argument("--no-imagenet", action="store_true", help="debug/offline only")
    a = p.parse_args()
    a.runs.mkdir(parents=True, exist_ok=True)

    for arm, cfg in ARMS.items():
        train(a, arm, cfg, 42)
    predict_val(a, [f"{arm}_s42" for arm in ARMS])
    chosen_file = a.runs / "chosen_arm.json"
    chosen = json.loads(chosen_file.read_text())["chosen_arm"] if chosen_file.exists() else choose_arm(a)
    for seed in SEEDS[1:]:
        train(a, "r34", ARMS["r34"], seed)
        if chosen != "r34":
            train(a, chosen, ARMS[chosen], seed)
    if a.external:
        pre = train(a, f"pretrain_{chosen}", ARMS[chosen], None,
                    ["--external", a.external, "--iters", a.pretrain_iters, "--val-every", 500])
        for seed in SEEDS:
            train(a, f"ext_{chosen}", ARMS[chosen], seed,
                  ["--init", pre / "last_model.pt", "--lr", 2e-4, "--warmup", 100])
    print("\nAll v3 training finished. Next: python predict_v3.py --split validation ..., then select_v3.py")


if __name__ == "__main__":
    main()
