Per-image values averaged over seeds, then paired; * = interval excludes 0. merges_tip is per image (positive = more merges).

| Comparison (B vs A) | Dataset | Metric | B - A [95% group-bootstrap CI] |
|---|---|---|---|
| R34 + multi-scale TTA vs ResNet-34 U-Net | DeepCrack test | dice | -0.46 [-1.41, +0.25] |
| R34 + multi-scale TTA vs ResNet-34 U-Net | DeepCrack test | cldice | -0.51 [-1.31, +0.13] |
| R34 + multi-scale TTA vs ResNet-34 U-Net | DeepCrack test | tolf1 | -0.46 [-1.29, +0.17] |
| R34 + multi-scale TTA vs ResNet-34 U-Net | DeepCrack test | merges_tip | -0.01 [-0.02, +0.00] |
| R34 + multi-scale TTA vs ResNet-34 U-Net | crkwh100 | tolf1 | -3.68 [-4.42, -2.97] * |
| R34 + multi-scale TTA vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -3.74 [-4.45, -3.05] * |
| R34 + multi-scale TTA vs ResNet-34 U-Net | crackls315 | tolf1 | -1.10 [-1.50, -0.68] * |
| R34 + multi-scale TTA vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -1.06 [-1.47, -0.63] * |
| R34 + DG augmentation vs ResNet-34 U-Net | DeepCrack test | dice | +1.91 [+0.52, +3.78] * |
| R34 + DG augmentation vs ResNet-34 U-Net | DeepCrack test | cldice | +1.36 [+0.20, +2.95] * |
| R34 + DG augmentation vs ResNet-34 U-Net | DeepCrack test | tolf1 | +1.54 [+0.22, +3.31] * |
| R34 + DG augmentation vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.01 [-0.03, +0.04] |
| R34 + DG augmentation vs ResNet-34 U-Net | crkwh100 | tolf1 | +0.14 [-1.47, +1.80] |
| R34 + DG augmentation vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | +0.79 [-0.79, +2.41] |
| R34 + DG augmentation vs ResNet-34 U-Net | crackls315 | tolf1 | -6.00 [-7.00, -5.08] * |
| R34 + DG augmentation vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -5.27 [-6.28, -4.33] * |
| R34 + DG aug + EMA vs R34 + DG augmentation | DeepCrack test | dice | +0.03 [-0.41, +0.47] |
| R34 + DG aug + EMA vs R34 + DG augmentation | DeepCrack test | cldice | -0.16 [-0.53, +0.19] |
| R34 + DG aug + EMA vs R34 + DG augmentation | DeepCrack test | tolf1 | -0.19 [-0.65, +0.22] |
| R34 + DG aug + EMA vs R34 + DG augmentation | DeepCrack test | merges_tip | -0.01 [-0.02, +0.01] |
| R34 + DG aug + EMA vs R34 + DG augmentation | crkwh100 | tolf1 | -0.56 [-1.55, +0.39] |
| R34 + DG aug + EMA vs R34 + DG augmentation | crkwh100 | skel_tolf1 | -1.09 [-2.13, -0.13] * |
| R34 + DG aug + EMA vs R34 + DG augmentation | crackls315 | tolf1 | -1.25 [-1.97, -0.55] * |
| R34 + DG aug + EMA vs R34 + DG augmentation | crackls315 | skel_tolf1 | -1.97 [-2.63, -1.33] * |
| R34 + DG aug + EMA vs ResNet-34 U-Net | DeepCrack test | dice | +1.94 [+0.60, +3.74] * |
| R34 + DG aug + EMA vs ResNet-34 U-Net | DeepCrack test | cldice | +1.19 [+0.17, +2.62] * |
| R34 + DG aug + EMA vs ResNet-34 U-Net | DeepCrack test | tolf1 | +1.35 [+0.13, +3.02] * |
| R34 + DG aug + EMA vs ResNet-34 U-Net | DeepCrack test | merges_tip | -0.00 [-0.03, +0.02] |
| R34 + DG aug + EMA vs ResNet-34 U-Net | crkwh100 | tolf1 | -0.42 [-2.33, +1.35] |
| R34 + DG aug + EMA vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -0.30 [-2.19, +1.47] |
| R34 + DG aug + EMA vs ResNet-34 U-Net | crackls315 | tolf1 | -7.25 [-8.54, -6.07] * |
| R34 + DG aug + EMA vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -7.24 [-8.50, -6.07] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | DeepCrack test | dice | -0.34 [-0.95, +0.16] |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | DeepCrack test | cldice | -0.44 [-0.92, -0.07] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | DeepCrack test | tolf1 | -0.40 [-0.92, +0.04] |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | DeepCrack test | merges_tip | -0.02 [-0.04, -0.01] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | crkwh100 | tolf1 | -4.41 [-5.34, -3.54] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | crkwh100 | skel_tolf1 | -4.49 [-5.39, -3.63] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | crackls315 | tolf1 | -1.83 [-2.34, -1.33] * |
| R34 + DG aug + EMA + multi-scale vs R34 + DG aug + EMA | crackls315 | skel_tolf1 | -1.85 [-2.37, -1.34] * |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | DeepCrack test | dice | -0.87 [-2.59, +0.18] |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | DeepCrack test | cldice | -0.92 [-2.53, +0.06] |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | DeepCrack test | tolf1 | -0.86 [-2.62, +0.22] |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | DeepCrack test | merges_tip | +0.00 [-0.02, +0.03] |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | crkwh100 | tolf1 | -2.56 [-3.93, -1.27] * |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | crkwh100 | skel_tolf1 | -2.52 [-3.90, -1.24] * |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | crackls315 | tolf1 | -0.27 [-0.77, +0.22] |
| R50 + DG aug + EMA vs R34 + DG aug + EMA | crackls315 | skel_tolf1 | -0.22 [-0.72, +0.28] |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | DeepCrack test | dice | +0.46 [-1.14, +1.78] |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | DeepCrack test | cldice | -0.43 [-2.03, +0.80] |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | DeepCrack test | tolf1 | -0.32 [-2.02, +0.98] |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | DeepCrack test | merges_tip | -0.01 [-0.05, +0.02] |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | crkwh100 | tolf1 | -6.83 [-9.61, -4.25] * |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -6.77 [-9.51, -4.23] * |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | crackls315 | tolf1 | -9.40 [-10.80, -8.05] * |
| R50 + DG aug + EMA + multi-scale vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -9.32 [-10.70, -8.01] * |
