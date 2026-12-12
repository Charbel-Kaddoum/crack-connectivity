Per-image values averaged over seeds, then paired; * = interval excludes 0. merges_tip is per image (positive = more merges).

| Comparison (B vs A) | Dataset | Metric | B - A [95% group-bootstrap CI] |
|---|---|---|---|
| + Skeleton Recall vs ResNet-34 U-Net | DeepCrack test | dice | +0.62 [-0.44, +1.87] |
| + Skeleton Recall vs ResNet-34 U-Net | DeepCrack test | cldice | +0.91 [-0.05, +2.19] |
| + Skeleton Recall vs ResNet-34 U-Net | DeepCrack test | tolf1 | +0.65 [-0.29, +1.83] |
| + Skeleton Recall vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.05 [+0.02, +0.08] * |
| + Skeleton Recall vs ResNet-34 U-Net | crkwh100 | tolf1 | -0.58 [-1.68, +0.52] |
| + Skeleton Recall vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | +0.69 [-0.49, +1.85] |
| + Skeleton Recall vs ResNet-34 U-Net | crackls315 | tolf1 | -1.97 [-2.67, -1.29] * |
| + Skeleton Recall vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -1.69 [-2.40, -1.00] * |
| + Skeleton Recall + affinity vs + Skeleton Recall | DeepCrack test | dice | +0.19 [-0.53, +0.83] |
| + Skeleton Recall + affinity vs + Skeleton Recall | DeepCrack test | cldice | +0.00 [-0.66, +0.58] |
| + Skeleton Recall + affinity vs + Skeleton Recall | DeepCrack test | tolf1 | +0.06 [-0.62, +0.66] |
| + Skeleton Recall + affinity vs + Skeleton Recall | DeepCrack test | merges_tip | -0.00 [-0.01, +0.01] |
| + Skeleton Recall + affinity vs + Skeleton Recall | crkwh100 | tolf1 | -1.39 [-2.34, -0.54] * |
| + Skeleton Recall + affinity vs + Skeleton Recall | crkwh100 | skel_tolf1 | -1.75 [-2.63, -0.96] * |
| + Skeleton Recall + affinity vs + Skeleton Recall | crackls315 | tolf1 | -2.57 [-3.32, -1.88] * |
| + Skeleton Recall + affinity vs + Skeleton Recall | crackls315 | skel_tolf1 | -2.35 [-3.09, -1.66] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | DeepCrack test | dice | -14.80 [-18.94, -11.03] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | DeepCrack test | cldice | -2.30 [-4.01, -0.88] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | DeepCrack test | tolf1 | -8.74 [-12.33, -5.61] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | DeepCrack test | merges_tip | -0.02 [-0.04, -0.00] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | crkwh100 | tolf1 | -2.57 [-3.74, -1.46] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | crkwh100 | skel_tolf1 | -3.29 [-4.41, -2.24] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | crackls315 | tolf1 | -2.82 [-3.54, -2.15] * |
| + Skeleton Recall, thin target vs + Skeleton Recall | crackls315 | skel_tolf1 | -2.94 [-3.64, -2.30] * |
| + CFD-only pretraining vs ResNet-34 U-Net | DeepCrack test | dice | -0.68 [-1.56, +0.13] |
| + CFD-only pretraining vs ResNet-34 U-Net | DeepCrack test | cldice | -0.73 [-1.68, +0.07] |
| + CFD-only pretraining vs ResNet-34 U-Net | DeepCrack test | tolf1 | -0.61 [-1.51, +0.20] |
| + CFD-only pretraining vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.02 [-0.00, +0.04] |
| + CFD-only pretraining vs ResNet-34 U-Net | crkwh100 | tolf1 | -4.84 [-6.56, -3.06] * |
| + CFD-only pretraining vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -4.64 [-6.42, -2.82] * |
| + CFD-only pretraining vs ResNet-34 U-Net | crackls315 | tolf1 | -3.81 [-4.81, -2.85] * |
| + CFD-only pretraining vs ResNet-34 U-Net | crackls315 | skel_tolf1 | -3.85 [-4.81, -2.92] * |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | DeepCrack test | dice | -2.33 [-4.16, -0.78] * |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | DeepCrack test | cldice | -2.15 [-3.97, -0.69] * |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | DeepCrack test | tolf1 | -2.19 [-4.03, -0.71] * |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | DeepCrack test | merges_tip | +0.00 [-0.03, +0.03] |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | crkwh100 | tolf1 | +0.12 [-2.08, +2.51] |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | crkwh100 | skel_tolf1 | +0.50 [-1.82, +3.05] |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | crackls315 | tolf1 | +2.82 [+1.85, +3.83] * |
| + CFD-only pretraining vs + CRACK500+CFD pretraining | crackls315 | skel_tolf1 | +2.97 [+2.02, +3.94] * |
| ResNet-34 U-Net vs Baseline U-Net | DeepCrack test | dice | +8.78 [+4.90, +12.99] * |
| ResNet-34 U-Net vs Baseline U-Net | DeepCrack test | cldice | +9.98 [+6.61, +13.97] * |
| ResNet-34 U-Net vs Baseline U-Net | DeepCrack test | tolf1 | +8.13 [+4.48, +12.32] * |
| ResNet-34 U-Net vs Baseline U-Net | DeepCrack test | merges_tip | +0.05 [+0.02, +0.10] * |
| ResNet-34 U-Net vs Baseline U-Net | crkwh100 | tolf1 | +44.63 [+39.54, +49.84] * |
| ResNet-34 U-Net vs Baseline U-Net | crkwh100 | skel_tolf1 | +44.60 [+39.56, +49.78] * |
| ResNet-34 U-Net vs Baseline U-Net | crackls315 | tolf1 | +29.44 [+26.52, +32.48] * |
| ResNet-34 U-Net vs Baseline U-Net | crackls315 | skel_tolf1 | +30.00 [+26.99, +33.12] * |
