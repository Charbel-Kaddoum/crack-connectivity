# Evidence scripts (ev_*.py) for the progress report

All scripts only read saved files (frozen_v3*.json, probability maps, run folders, manifest, ext/index.json).
Nothing is retrained, re-chosen or tuned on a test set. Outputs go to results_v3/evidence/<topic>/.
Primary v3 = results_v3/frozen_v3_before_pretrain.json (r34 4-view). ext_r34 is labelled post hoc (*).

| Script | Produces | Needs a model? |
|---|---|---|
| ev_paired.py | paired bootstrap for ablations (TTA, SkelRecall, affinity, ext pretraining, closing, clDice) | no |
| ev_compute.py | params, training minutes, CPU inference ms/image, hyperparameter + operating-point tables | loads 2 models |
| ev_curves.py | training curves over seeds, convergence table | no |
| ev_threshold.py | validation threshold sensitivity, Dice/recall at every FP rate, topology vs FP rate, calibration | no |
| ev_width.py | annotation width per dataset (incl. CRACK500/CFD), recall by thin/medium/wide, drawn vs annotated width | no |
| ev_errors.py | error anatomy (boundary vs spurious FP, boundary vs missed FN), image-property subgroups | no |
| ev_merges.py | are "false merges" fragmented annotations or real bridges (gap length, bridge darkness) | no |
| ev_gallery.py | best/median/worst galleries with probability + seed-disagreement maps, uncertainty AUROC | no |
| ev_erf.py | effective receptive field and saliency, v2 vs v3 (validation photos) | loads 2 models |

Shared helpers: ev_common.py. Also uses the existing common.py, data.py, models.py, evaluation.py, make_qualitative.py.

## Label update (6 Dec 2026)
Figure labels now use the report's model names: "Baseline U-Net" (was v2 baseline), "ResNet-34 U-Net"
(was v3 r34 4-view), "ResNet-34 U-Net + external pretraining" (was v3 ext-pretrain 4-view *).
All names live in SHORT in ev_common.py. Only legends, titles and tick labels changed; no computation,
threshold, run or image pick changed.
