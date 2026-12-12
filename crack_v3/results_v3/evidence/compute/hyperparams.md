## v3 (AdamW, linear warm-up then cosine, random 352-px crops, dihedral + photometric augmentation, checkpoint = best validation Dice at 0.5)

| Arm | Mode | Encoder | Updates | Batch | Crop | Decoder LR | Encoder LR x | Weight decay | Warm-up | SkelRecall w | Affinity w | Init from pretrain | External sets |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ext_r34 | deepcrack | resnet34 | 4000 | 8 | 352 | 0.0002 | 0.25 | 0.0001 | 100 | 0.0 | 0.0 | yes |  |
| pretrain_r34 | pretrain | resnet34 | 6000 | 8 | 352 | 0.0004 | 0.25 | 0.0001 | 150 | 0.0 | 0.0 | no |  |
| r34 | deepcrack | resnet34 | 4000 | 8 | 352 | 0.0004 | 0.25 | 0.0001 | 150 | 0.0 | 0.0 | no |  |
| r34_srec_aff | deepcrack | resnet34 | 4000 | 8 | 352 | 0.0004 | 0.25 | 0.0001 | 150 | 1.0 | 0.5 | no |  |
| r34_srec | deepcrack | resnet34 | 4000 | 8 | 352 | 0.0004 | 0.25 | 0.0001 | 150 | 1.0 | 0.0 | no |  |

## v2 (Adam, cosine, whole images, flips; checkpoint = best validation Dice at 0.5)

| Arm | Epochs | Batch | LR | LR min | soft-clDice w | Skeleton iters |
|---|---|---|---|---|---|---|
| baseline | 80 | 4 | 0.001 | 1e-05 | 0.0 | 10 |
| cldice_w0.1 | 80 | 4 | 0.001 | 1e-05 | 0.1 | 10 |
| cldice_w0.2 | 80 | 4 | 0.001 | 1e-05 | 0.2 | 10 |
| cldice_w0.5 | 80 | 4 | 0.001 | 1e-05 | 0.5 | 10 |

Operating points (all chosen on DeepCrack validation, FP rate matched to the v2 baseline's 0.827 %):

| Method | Threshold | Closing kernel | Views |
|---|---|---|---|
| v2 Baseline | 0.65 | 0 | 1 |
| v2 Closing 7x7 (matched FP) | 0.71 | 7 | 1 |
| v2 soft-clDice (matched FP) | 0.5 | 0 | 1 |
| v3 ext_r34 | 0.0745 | 0 | 1 |
| v3 ext_r34 4-view | 0.149 | 0 | 4 |
| v3 r34 | 0.0706 | 0 | 1 |
| v3 r34 4-view | 0.149 | 0 | 4 |
| v3 r34_srec | 0.4471 | 0 | 1 |
| v3 r34_srec 4-view | 0.4471 | 0 | 4 |
| v3 r34_srec_aff | 0.3765 | 0 | 1 |
| v3 r34_srec_aff 4-view | 0.4274 | 0 | 4 |
