"""Training curves across seeds (Model Development evidence: training and validation behaviour).

    python ev_curves.py --data D --manifest M [--v2 V2]

Reads history.csv of every finished run (v2: per epoch, v3: every 200 updates).
Writes results_v3/evidence/curves/:
    fig_training_curves.png/.pdf   (a) v2 validation Dice@0.5 per epoch, (b) v3 validation Dice@0.5 per update,
                                   (c) v3 training loss; mean over seeds with min-max band, dots = kept checkpoint
    convergence.md / .csv          per arm: seeds, best val Dice@0.5 (mean ± sd), step of the best checkpoint,
                                   final val Dice, best minus final (a drop means later over-fitting)
--data/--manifest are accepted for a uniform interface; only the run folders are read.
"""
import csv
from pathlib import Path

import numpy as np

from ev_common import COLORS, Ctx, base_parser, md_table, plt_setup, save

ARM_KEY = {"baseline": "v2 Baseline", "r34": "v3 r34 4-view", "r34_srec": "v3 r34_srec 4-view",
           "r34_srec_aff": "v3 r34_srec_aff 4-view", "ext_r34": "v3 ext_r34 4-view"}
ARM_LABEL = {"baseline": "Baseline U-Net", "cldice": "Baseline U-Net + soft-clDice", "r34": "ResNet-34 U-Net",
             "r34_srec": "+ Skeleton Recall", "r34_srec_aff": "+ Skeleton Recall + affinity",
             "ext_r34": "+ external pretraining (fine-tune)"}


def read_hist(f):
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    step = "iter" if "iter" in rows[0] else "epoch"
    return dict(step=np.array([float(r[step]) for r in rows]),
                val=np.array([float(r["val_dice_050"]) for r in rows]),
                loss=np.array([float(r["train_loss"]) for r in rows]))


def collect(folder):
    arms = {}
    if not folder.exists():
        return arms
    for d in sorted(folder.iterdir()):
        f = d / "history.csv"
        if not f.exists() or not (d / "run.json").exists():
            continue
        arm, _, seed = d.name.rpartition("_s")
        if not seed.isdigit():
            arm, seed = d.name, "0"
        h = read_hist(f)
        if h is not None:
            arms.setdefault(arm, {})[int(seed)] = h
    return arms


def band(ax, runs, key, color, label):
    n = min(len(h["step"]) for h in runs.values())
    x = list(runs.values())[0]["step"][:n]
    y = np.stack([h[key][:n] for h in runs.values()])
    ax.plot(x, y.mean(0), color=color, lw=1.2, label=f"{label} (n={len(runs)})")
    if len(runs) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, lw=0)
    if key == "val":
        for h in runs.values():
            i = int(np.argmax(h["val"]))
            ax.plot(h["step"][i], h["val"][i], "o", ms=3, color=color, mec="white", mew=0.4)


def main():
    a = base_parser(__doc__).parse_args()
    ctx = Ctx(a)
    out = ctx.out / "curves"
    out.mkdir(parents=True, exist_ok=True)
    v2 = collect(ctx.v2 / "runs")
    v3 = collect(ctx.runs)
    print("v2 arms:", {k: sorted(v) for k, v in v2.items()})
    print("v3 arms:", {k: sorted(v) for k, v in v3.items()})

    plt = plt_setup()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.2))
    for arm, runs in v2.items():
        c = COLORS["v2 Baseline"] if arm == "baseline" else COLORS["v2 soft-clDice (matched FP)"]
        band(axs[0], runs, "val", c, ARM_LABEL.get(arm, ARM_LABEL["cldice"] if arm.startswith("cldice") else f"Baseline U-Net {arm}"))
    axs[0].set(xlabel="epoch", ylabel="val. Dice @ 0.5", title="(a) Baseline U-Net")
    for arm, runs in v3.items():
        if arm.startswith("pretrain") or arm not in ARM_KEY and not arm.startswith("ext_"):
            continue
        c = COLORS.get(ARM_KEY.get(arm, "v3 ext_r34 4-view"))
        lab = ARM_LABEL.get(arm, ARM_LABEL["ext_r34"] if arm.startswith("ext_") else arm)
        band(axs[1], runs, "val", c, lab)
        band(axs[2], runs, "loss", c, lab)
    axs[1].set(xlabel="update (batch 8)", ylabel="val. Dice @ 0.5", title="(b) ResNet-34 U-Net")
    axs[2].set(xlabel="update (batch 8)", ylabel="training loss (mean of 200 updates)", title="(c) ResNet-34 U-Net training loss")
    for ax in axs[:2]:
        lo = min([min(h["val"][2:].min() if len(h["val"]) > 2 else h["val"].min() for h in r.values())
                  for r in list(v2.values()) + list(v3.values())] or [0.5])
        ax.set_ylim(max(0.0, lo - 0.02), None)
        ax.legend(frameon=False, loc="lower right")
    axs[2].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, out / "fig_training_curves")

    rows = []
    for fam, arms in (("v2", v2), ("v3", v3)):
        for arm, runs in arms.items():
            best = np.array([h["val"].max() for h in runs.values()])
            step = np.array([h["step"][int(np.argmax(h["val"]))] for h in runs.values()])
            last = np.array([h["val"][-1] for h in runs.values()])
            rows.append(dict(family=fam, arm=arm, seeds=len(runs), best_val_dice=best.mean(),
                             best_val_dice_sd=best.std(ddof=1) if len(best) > 1 else 0.0,
                             best_step_mean=step.mean(), best_step_min=step.min(), best_step_max=step.max(),
                             final_val_dice=last.mean(), best_minus_final=(best - last).mean(),
                             budget=max(h["step"][-1] for h in runs.values())))
    from evaluation import write_csv
    write_csv(out / "convergence.csv", rows)
    md = md_table(["Family", "Arm", "Seeds", "Best val Dice@0.5", "Best at step (min-max)", "Budget",
                   "Final val Dice", "Best - final"],
                  [[r["family"], r["arm"], r["seeds"], f"{100 * r['best_val_dice']:.2f} ± {100 * r['best_val_dice_sd']:.2f}",
                    f"{r['best_step_mean']:.0f} ({r['best_step_min']:.0f}-{r['best_step_max']:.0f})", f"{r['budget']:.0f}",
                    f"{100 * r['final_val_dice']:.2f}", f"{100 * r['best_minus_final']:+.2f}"] for r in rows])
    md += ("\n\nVal Dice @ 0.5 is the checkpoint rule used during training (not the FP-matched operating point). "
           "Steps: epochs for v2, updates for v3. A pretraining run (if listed) is scored on DeepCrack validation "
           "without having seen DeepCrack.\n")
    (out / "convergence.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
