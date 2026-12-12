| Family | Arm | Seeds | Best val Dice@0.5 | Best at step (min-max) | Budget | Final val Dice | Best - final |
|---|---|---|---|---|---|---|---|
| v2 | baseline | 3 | 80.04 ± 0.65 | 51 (40-62) | 80 | 79.38 | +0.66 |
| v2 | cldice_w0.1 | 1 | 80.39 ± 0.00 | 44 (44-44) | 80 | 79.35 | +1.04 |
| v2 | cldice_w0.2 | 1 | 80.59 ± 0.00 | 46 (46-46) | 80 | 79.75 | +0.83 |
| v2 | cldice_w0.5 | 3 | 80.74 ± 0.78 | 53 (48-60) | 80 | 79.87 | +0.87 |
| v3 | ext_r34 | 3 | 85.71 ± 0.09 | 2467 (1400-4000) | 4000 | 85.53 | +0.17 |
| v3 | pretrain_r34 | 1 | 81.81 ± 0.00 | 5500 (5500-5500) | 6000 | 81.13 | +0.69 |
| v3 | r34 | 3 | 85.21 ± 0.37 | 2733 (2000-3600) | 4000 | 84.79 | +0.41 |
| v3 | r34_srec_aff | 1 | 84.84 ± 0.00 | 2800 (2800-2800) | 4000 | 84.67 | +0.17 |
| v3 | r34_srec | 1 | 84.31 ± 0.00 | 2600 (2600-2600) | 4000 | 84.25 | +0.06 |

Val Dice @ 0.5 is the checkpoint rule used during training (not the FP-matched operating point). Steps: epochs for v2, updates for v3. A pretraining run (if listed) is scored on DeepCrack validation without having seen DeepCrack.
