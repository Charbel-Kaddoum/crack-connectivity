# Crack segmentation v2: three arms, re-run cleanly (DeepCrack only)

All scripts sit in one folder. Run them from an Anaconda Prompt in that folder.
Set these two once per prompt (adjust if your paths differ):

```
set DATA=C:\Users\Admin\Desktop\Applied ML\Project\Data Collection and Preprocessing\DeepCrack-master\dataset\DeepCrack
set MAN=C:\Users\Admin\Desktop\Applied ML\Project\Model Development\split_manifest_seed42_audited.json
```

Packages: torch, numpy, scipy, scikit-image, opencv-python, pillow, matplotlib.

| Step | Command | Time on RTX 4060 laptop | Output |
|---|---|---|---|
| 1 Train all runs | `python run_training.py --data "%DATA%" --manifest "%MAN%"` | 70-90 min | `runs\` (8 runs + `chosen_weight.json`) |
| 2 Propose test sites | `python make_sites.py propose --data "%DATA%" --manifest "%MAN%" --out sites` | 1 min | `sites\review_sheets\`, `sites\separation_review.csv` |
| 3 Review (you) | fill `decision` = separate / same / unsure for the non-tip-tip rows | 15-20 min | the same CSV |
| 4 Freeze sites | `python make_sites.py freeze --out sites --old-sites "...\reference_scoring_sites.csv"` | seconds | `sites\test_sites_frozen.json` |
| 5 Known-gap check | `python sanity_gap.py --data "%DATA%" --manifest "%MAN%"` | 1 min | `results\sanity_gap.csv/.png` |
| 6 Validation maps | `python predict.py --data "%DATA%" --manifest "%MAN%" --split validation` | 1 min | `runs\*\probs_validation.npz` |
| 7 Choose & freeze settings | `python select_operating_points.py --data "%DATA%" --manifest "%MAN%"` | 5-8 min (CPU) | `results\frozen_config.json`, `val_curves.png` |
| 8 Test maps (once) | `python predict.py --data "%DATA%" --manifest "%MAN%" --split test` | 1 min | `runs\*\probs_test.npz` |
| 9 Score the test set | `python evaluate_test.py --data "%DATA%" --manifest "%MAN%"` | 10-20 min (CPU) | `results\test\` |

Steps 2-5 can run while step 1 trains. Step 8 refuses to run until steps 4 and 7 exist,
so the test set cannot influence any choice.

## What each file does
- `common.py`: data loading, the same CompactUNet (117,041 parameters), BCE + soft Dice,
  soft-clDice (gives 0.16279 on the old broken-line check, same as before), closing, all metrics.
- `train.py`: one run. 80 epochs, Adam 1e-3 with cosine decay to 1e-5, batch 4, flips,
  best validation Dice at 0.5 kept. Same for every arm.
- `run_training.py`: baseline s42, soft-clDice weights 0.1/0.2/0.5 at s42, picks the weight
  (best validation clDice with Dice within 1 point of the baseline), then seeds 43 and 44 of both arms.
- `sites.py`, `make_sites.py`: continuity paths and separation candidates from reference masks only.
- `evaluation.py`: masks from saved probabilities, scoring, summaries.
- `select_operating_points.py`: thresholds and closing (3/5/7) at a matched false-positive rate.
- `evaluate_test.py`: main table (mean ± std over 3 seeds), group-bootstrap differences against the
  baseline, thin/wide and dark/bright subgroups, skeleton sensitivity, overlay figures.
- `sanity_gap.py`: cuts a known gap in 20 validation references and shows which metrics notice.

## Metrics (say which one in the paper)
- Dice, IoU, clDice: mean over images. Precision, recall, accuracy: pooled pixels.
- Missed / fragmented: reference components touched by 0 / at least 2 predicted pieces.
- Merged predictions (strict): a predicted piece touching at least 2 reference components, the
  whole-image false-bridge count. "Gap-tolerant" first joins reference pieces closer than about
  4 px, so filling a small annotation gap is not counted as a bridge.
- Betti-0 / Betti-1 error: difference in the number of pieces / enclosed holes.
- Length error: skeleton length (diagonal steps count sqrt 2) of prediction vs reference, in pixels.
  Pixels are not millimetres, because DeepCrack has no scale calibration.
- Sites: continuous / broken / endpoint missed, and separate / false bridge / endpoint missed.
