# Crack segmentation v3: pretrained U-Net, topology-aware loss, extra data, fresh test set

v3 keeps the v2 protocol: same audited split, same metrics, same marked sites, same
equal-false-positive comparison. It changes the model and adds data:

| Piece | What it is | Why |
|---|---|---|
| **Pretrained U-Net** | ResNet-34 encoder (ImageNet weights) trained end to end, 5-level decoder, plus a small full-resolution branch so 1-px cracks keep their detail (`models.py`) | v2's compact U-Net (117k params, from scratch) sees only a small window. The frozen ResNet "spatial correction" in the handoff already gained +3.2 Dice. Training the encoder end to end should gain more. |
| **Skeleton Recall loss** | BCE + soft Dice + 1.0 x recall of the reference centre-line tube (`losses.py`) | Gives extra gradient wherever the centre line is broken. Costs ~8% training time, not the ~90% of clDice (Kirchhoff et al., ECCV 2024). |
| **Affinity head (training only)** | 8 extra outputs: "is the pixel 1 or 3 px away in this direction on the *same* annotated crack?" (`losses.py`) | Tells the network to join faint gaps inside one crack (target 1) and to keep two different cracks 2-3 px apart separate (target 0). Inference ignores the head, so the output is an ordinary probability map. |
| **Training recipe** | Random 352 px crops (half centred on cracks), 4 rotations x mirror, mild scale/colour jitter, AdamW + cosine, mixed precision | The standard modern recipe. v2 used whole images with flips only. |
| **External pretraining (optional)** | Pretrain on CRACK500 (+ your audited CFD train split), then fine-tune on DeepCrack | More varied cracks. Every external photo is screened against all 537 DeepCrack photos first (`prepare_external.py`). |
| **Fresh test set** | CRKWH100 (and optionally CrackLS315): never trained on, never used for any choice | An untouched evaluation, since the DeepCrack test set was already seen. |

Every choice is made on DeepCrack **validation**. The v3 DeepCrack test numbers are a
**follow-up** (that test set was opened for v2). The fresh dataset is the clean, untouched test.

## What you need

* Your `crack_v2` folder with `runs\` (the six final runs and their `probs_validation.npz` /
  `probs_test.npz`), `results\frozen_config.json` and `sites\test_sites_frozen.json`. v3 reads the v2
  reference FP rate and v2 test maps from there and never changes them.
* Python packages you already have: torch, torchvision, numpy, scipy, scikit-image, opencv-python,
  pillow, matplotlib. The first run downloads the ImageNet ResNet-34 weights (83 MB) once.
* About 4 GB of GPU memory at batch 8. If you get "CUDA out of memory", add `--batch 4` in `run_v3.py`'s
  `train()` command or run `train_v3.py` with `--batch 4`.

## Step by step (Windows Jupyter, one cell per step)

Put this folder next to `crack_v2`. In a notebook opened in this folder:

```python
DATA = r"C:\Users\Admin\Desktop\Applied ML\Project\Data Collection and Preprocessing\DeepCrack-master\dataset\DeepCrack"
MAN  = r"C:\Users\Admin\Desktop\Applied ML\Project\Model Development\split_manifest_seed42_audited.json"
V2   = r"C:\path\to\crack_v2"          # the folder that holds runs\, results\, sites\
```

**0. Check the setup (1-2 min).** Then delete `runs_v3\_check`.
```python
!python train_v3.py --data "{DATA}" --manifest "{MAN}" --out runs_v3/_check --iters 40 --val-every 20 --srec 1 --aff 0.5
```
It should print `cuda`-speed lines (a few seconds per 20 updates) and "Done".

**1. Train the DeepCrack plan (main result).** 7 runs, my estimate is 8-12 min each on the RTX 4060.
```python
!python run_v3.py --data "{DATA}" --manifest "{MAN}" --v2 "{V2}"
```
Stage 1 trains `r34`, `r34_srec`, `r34_srec_aff` (seed 42) and picks the loss on validation
(`runs_v3\chosen_arm.json`). Stage 2 adds seeds 43 and 44 for the chosen arm and for `r34`.
You can stop and re-run it: finished runs are skipped.

**2. (Optional but recommended) External data.** Download while step 1 trains:
* **CRACK500** (+ GAPs384, CrackTree200, CFD, AEL in the same zip):
  [github.com/fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection), Google Drive link in the README.
* **CRKWH100** and **CrackLS315**: [github.com/qinnzou/DeepCrack](https://github.com/qinnzou/DeepCrack), OneDrive links in the README.

Index them. The script pairs photos and masks, binarises the masks, removes anything that
matches a DeepCrack photo, and draws preview sheets in `ext\review\`. Open the sheets.
```python
C5 = r"C:\path\to\CRACK500"     # folder holding traincrop, valcrop, testcrop
!python prepare_external.py add --out ext --name crack500 --split train --images "{C5}\traincrop" --masks "{C5}\traincrop" --deepcrack "{DATA}"
!python prepare_external.py add --out ext --name crack500val --split train --images "{C5}\valcrop" --masks "{C5}\valcrop" --deepcrack "{DATA}"
# your audited CFD TRAIN split only, straight from its manifest (its test split stays untouched):
CFDMAN = r"C:\Users\Admin\Desktop\Applied ML\Project\Dataset Extension\splits\cfd_scene_groups_seed42_v1\split_manifest_cfd_seed42_audited.json"
!python prepare_external.py add-manifest --out ext --name cfd --split train --manifest "{CFDMAN}" --from-split train --deepcrack "{DATA}"
# the fresh, untouched test set:
!python prepare_external.py add --out ext --name crkwh100 --split test --images "C:\...\CRKWH100\image" --masks "C:\...\CRKWH100\gt" --deepcrack "{DATA}"
!python prepare_external.py summary --out ext
```
If the CFD manifest's paths are relative to a folder other than its `path_base`, add
`--base "C:\...\Dataset Extension"`. If a folder layout differs, point `--images` and `--masks` at the
folders that hold the photos and the masks. Names like `x_mask.png` / `x_gt.bmp` are matched automatically.

Then pretrain and fine-tune (one pretraining run of about 15-20 min plus 3 fine-tunes):
```python
!python run_v3.py --data "{DATA}" --manifest "{MAN}" --v2 "{V2}" --external ext/index.json
```

**3. Validation maps, then choose and freeze (validation only).**
```python
!python predict_v3.py --data "{DATA}" --manifest "{MAN}" --split validation
!python select_v3.py  --data "{DATA}" --manifest "{MAN}" --v2 "{V2}"
```
`results_v3\frozen_v3.json` now holds every threshold (matched to v2's validation FP rate) and the
primary method. Rule: validation merges <= v2 Baseline and Dice >= v2 Baseline, then the most
continuous validation paths (within 1 path counts as a tie, higher Dice wins).

**4. Fresh dataset (the clean test).**
```python
!python predict_v3.py --data "{DATA}" --manifest "{MAN}" --fresh crkwh100 --v2-runs "{V2}\runs"
!python evaluate_fresh.py --fresh crkwh100
```

**5. DeepCrack test as a follow-up.**
```python
!python predict_v3.py --data "{DATA}" --manifest "{MAN}" --split test
!python evaluate_v3_test.py --data "{DATA}" --manifest "{MAN}"
```
Tables: `results_v3\test\table.md` (mean ± std over seeds), `paired.csv` (group-bootstrap 95%
intervals against the v2 Baseline), `results_v3\fresh_crkwh100\table.md`.

## Files

| File | Role |
|---|---|
| `models.py` | `CrackUNetV3` (ResNet-18/34/50 encoder, full-res stem, optional affinity head) |
| `losses.py` | BCE + Dice, Skeleton Recall, affinity loss, soft-clDice |
| `data.py` | loading, tubed skeletons, crop sampling and augmentation |
| `train_v3.py` | one run (DeepCrack, external pretraining with `--external`, fine-tuning with `--init`) |
| `run_v3.py` | the whole plan in order |
| `prepare_external.py` | external dataset index, mask binarisation, DeepCrack leakage screen, previews |
| `predict_v3.py` | probability maps, 1 view and 4-view; test/fresh refused until `frozen_v3.json` exists |
| `select_v3.py` | matched-FP thresholds and the validation decision rule, freezes everything |
| `evaluate_v3_test.py` | DeepCrack test follow-up with paired bootstrap against v2 |
| `evaluate_fresh.py` | zero-shot fresh dataset: tolerance F1 (2 px), clDice, AP, strict Dice, components |
| `common.py`, `evaluation.py`, `sites.py` | unchanged copies from v2, so the metrics are identical |

## How to read the fresh-dataset numbers

CRKWH100 and CrackLS315 draw cracks thinner than DeepCrack, and the thresholds come from DeepCrack.
So strict Dice there mostly measures annotation width. Use tolerance F1 (2 px), clDice and AP as
the main numbers, and compare models with each other (v2 vs v3), not with published numbers.

## Leakage screen limits

The screen catches whole-image copies, including resized, rotated and mirrored ones (tested: planted
DeepCrack test photos, squashed to 400x400 and rotated, are all caught with similarity 0.9997).
It does not catch a small crop of a DeepCrack photo. That's why the recommended sources are
CRACK500, CFD and CRKWH100, which were collected independently. Merged collections (CrackSeg9k,
Khanh11k, OmniCrack30k, CrackVision12K) contain DeepCrack itself, so they are not used.
