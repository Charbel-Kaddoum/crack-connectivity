# v7: the last overnight run (Dec 11)

Unzip into `crack_v3` (next to the v4/v5/v6 files; needs `score_v4.py`, `metrics_x.py`, `prepare_external.py`).
Open `v7_runs.ipynb` and run the cells in order. Findings and reasoning: `research_v7/v7_findings.md`.

## What runs
| Piece | What | Why |
|---|---|---|
| `r34dino` (3 seeds) | ResNet-34 U-Net + **frozen DINOv2 ViT-B/14 (registers)** features fused at stride 16 and 8 | Frozen self-supervised ViT features transfer to unseen crack sets better than ResNets; the CNN keeps 1-px detail |
| `cnxt` (3 seeds) | **ConvNeXt-Tiny** U-Net (ImageNet-1k), same decoder, stride-2 branch + full-res stem | A different modern CNN for a cross-architecture ensemble |
| `r34b` (seeds 45, 46, if time) | plain R34 | 5-seed R34 ensemble |
| AdaBN (no training) | BatchNorm statistics re-estimated on each set's own unlabelled photos | Domain shift in intensity statistics; main transfer error is missed faint cracks |
| Hysteresis (no training) | map `H` such that `H >= t` is hysteresis (high t, low t/2), threshold matched as usual | Best gap-filling post-process in the v4 sandbox |
| Ensembles | ens_r34dino, ens_cnxt, ens_r34x5, ens_mix (R34 / R34+DINO / ConvNeXt, 1/3 each), ens_mix_adabn, hyst_ens_mix, hyst_ens_r34, ens_r34_adabn | Ensembles gave the only significant transfer gains in v6 |

Training recipe is unchanged from v3 (BCE + soft Dice, 352-px crops, 4,000 updates, AdamW, best validation Dice checkpoint).

## Selection rule (fixed before v7 ran; `select_v7.py`)
1. Pool: ens_r34 (v6 pick) + r34dino, cnxt, ens_r34dino, ens_cnxt, ens_r34x5, ens_mix, ens_r34_adabn, ens_mix_adabn, hyst_ens_r34, hyst_ens_mix.
2. Guards: DeepCrack validation Dice and DeepCrack test Dice each >= plain R34 - 1.0.
3. Score: mean tol-F1 over CRKWH100 + CrackLS315 (transfer-development sets).
4. A v7 candidate replaces ens_r34 only if it is >= 0.5 points better. Overrides need `--reason` and are recorded.
`frozen_final_v7.json` lists plain R34, ens_r34 and the v7 pick, with thresholds, rebuild recipes and checkpoint hashes.

## Sealed test (`prepare_sealed_v7.py`, `score_sealed_v7.py`)
* **LSU iPhone** (Zenodo 22697998, CC BY 4.0): all ground-level iPhone photos, 3 ft and 5 ft, reported overall and per height.
* **Özgenel rest** (optional): the 179 pairs v6 skipped because of EXIF rotation.
* Preprocessing fixed now: checksum, EXIF-aware pairing (with fallbacks, logged), binarisation, crack-free masks excluded,
  long side 1024 px (area; masks >= 25%), DeepCrack leakage screen, preview sheets. Scored once, zero-shot thresholds.

## Tested
CPU smoke test on fake data, end to end: sealing (EXIF-rotated photo, rotated photo without tag, empty mask, checksum),
preflight, the whole chain (all 8 training runs, maps, AdaBN, ensembles, hysteresis, resume), dev scoring,
freezing, sealed scoring, and the guards (second sealed run refused, re-freeze refused, re-seal after freeze refused,
changed sealed index refused). Not tested here: real GPU time/memory (preflight measures them) and the real LSU zip
layout (the pairing is generic; the log and preview show what it found).
