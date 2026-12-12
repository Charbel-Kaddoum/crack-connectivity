Per-image values averaged over seeds, then paired; * = interval excludes 0. merges_tip is per image (positive = more merges).

| Comparison (B vs A) | Dataset | Metric | B - A [95% group-bootstrap CI] |
|---|---|---|---|
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | DeepCrack test | dice | +0.56 [+0.33, +0.78] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | DeepCrack test | cldice | +0.55 [+0.33, +0.78] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | DeepCrack test | tolf1 | +0.50 [+0.25, +0.76] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.00 [-0.01, +0.01] |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | crkwh100 | tolf1 | +1.18 [+0.66, +1.77] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | +1.11 [+0.60, +1.68] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | crackls315 | tolf1 | +0.77 [+0.49, +1.06] * |
| Ensemble R34 (3 seeds) vs ResNet-34 U-Net | crackls315 | skel_tolf1 | +0.80 [+0.52, +1.08] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | DeepCrack test | dice | +0.42 [+0.17, +0.72] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | DeepCrack test | cldice | +0.41 [+0.20, +0.66] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | DeepCrack test | tolf1 | +0.34 [+0.09, +0.65] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | DeepCrack test | merges_tip | +0.02 [+0.01, +0.03] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | crkwh100 | tolf1 | +2.05 [+1.18, +3.02] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | crkwh100 | skel_tolf1 | +2.10 [+1.22, +3.08] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | crackls315 | tolf1 | +2.04 [+1.54, +2.59] * |
| Ensemble R34 + DG (3 seeds) vs R34 + DG augmentation | crackls315 | skel_tolf1 | +2.10 [+1.59, +2.65] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +1.46 [+0.44, +3.03] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +1.08 [+0.26, +2.33] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +1.17 [+0.22, +2.64] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.00 [+0.00, +0.01] |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | +0.84 [+0.05, +1.69] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | +1.27 [+0.50, +2.10] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -2.51 [-3.07, -2.01] * |
| Blend alpha 0.50 vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -2.14 [-2.72, -1.62] * |
| R34 + hard sampling vs ResNet-34 U-Net | DeepCrack test | dice | -0.05 [-1.07, +0.81] |
| R34 + hard sampling vs ResNet-34 U-Net | DeepCrack test | cldice | -0.13 [-1.29, +0.76] |
| R34 + hard sampling vs ResNet-34 U-Net | DeepCrack test | tolf1 | -0.35 [-1.54, +0.57] |
| R34 + hard sampling vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.01 [-0.01, +0.03] |
| R34 + hard sampling vs ResNet-34 U-Net | crkwh100 | tolf1 | -2.25 [-3.45, -1.16] * |
| R34 + hard sampling vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -2.13 [-3.34, -1.03] * |
| R34 + hard sampling vs ResNet-34 U-Net | crackls315 | tolf1 | -2.17 [-2.76, -1.59] * |
| R34 + hard sampling vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -2.09 [-2.66, -1.54] * |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | DeepCrack test | dice | +0.76 [-0.03, +1.75] |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | DeepCrack test | cldice | +0.67 [-0.02, +1.58] |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | DeepCrack test | tolf1 | +0.61 [-0.18, +1.60] |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.02 [+0.01, +0.04] * |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | crkwh100 | tolf1 | -2.76 [-4.14, -1.47] * |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -2.33 [-3.77, -0.97] * |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | crackls315 | tolf1 | -0.84 [-1.60, -0.06] * |
| R34 + Skeleton Recall 0.25 vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -0.53 [-1.29, +0.24] |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | DeepCrack test | dice | +0.15 [-0.51, +0.83] |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | DeepCrack test | cldice | -0.23 [-0.81, +0.31] |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | DeepCrack test | tolf1 | -0.04 [-0.64, +0.54] |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | DeepCrack test | merges_tip | -0.02 [-0.04, -0.00] * |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | crkwh100 | tolf1 | -2.19 [-3.18, -1.26] * |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | crkwh100 | skel_tolf1 | -3.02 [-3.93, -2.16] * |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | crackls315 | tolf1 | +1.14 [+0.70, +1.58] * |
| R34 + Skeleton Recall 0.25 vs R34 + Skeleton Recall 1.0 | crackls315 | skel_tolf1 | +1.16 [+0.72, +1.59] * |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +0.76 [-0.01, +1.73] |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +0.64 [-0.01, +1.39] |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +0.42 [-0.25, +1.22] |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.00 [-0.02, +0.03] |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -2.08 [-3.36, -1.04] * |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -1.94 [-3.24, -0.90] * |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -1.93 [-2.64, -1.26] * |
| Ensemble R34 + hard (3 seeds) vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -1.85 [-2.52, -1.21] * |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +0.68 [-0.15, +1.71] |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +0.66 [-0.08, +1.60] |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +0.53 [-0.27, +1.53] |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.02 [-0.00, +0.04] |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -3.05 [-4.40, -1.85] * |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -2.57 [-3.92, -1.34] * |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -1.30 [-2.13, -0.51] * |
| Ensemble R34 + SRec 0.25 (3 seeds) vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -0.98 [-1.80, -0.19] * |
