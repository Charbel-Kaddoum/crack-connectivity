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
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | DeepCrack test | dice | +2.74 [+1.24, +4.79] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | DeepCrack test | cldice | +2.15 [+0.82, +3.99] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | DeepCrack test | tolf1 | +2.48 [+1.06, +4.44] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.03 [-0.01, +0.08] |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | crkwh100 | tolf1 | +7.00 [+5.07, +9.18] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | +7.54 [+5.50, +9.88] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | crackls315 | tolf1 | +14.63 [+12.84, +16.41] * |
| R34 + DINOv2 (frozen) vs ResNet-34 U-Net | crackls315 | skel_tolf1 | +14.44 [+12.66, +16.22] * |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | DeepCrack test | dice | +1.14 [-0.49, +2.59] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | DeepCrack test | cldice | +0.80 [-0.76, +2.08] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | DeepCrack test | tolf1 | +0.76 [-0.78, +2.14] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | DeepCrack test | merges_tip | -0.00 [-0.03, +0.02] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | crkwh100 | tolf1 | -0.87 [-2.14, +0.36] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | -0.74 [-2.02, +0.49] |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | crackls315 | tolf1 | +2.51 [+1.45, +3.61] * |
| ConvNeXt-T U-Net vs ResNet-34 U-Net | crackls315 | skel_tolf1 | +2.30 [+1.29, +3.35] * |
| R34 + AdaBN vs ResNet-34 U-Net | DeepCrack test | dice | -1.61 [-3.11, -0.29] * |
| R34 + AdaBN vs ResNet-34 U-Net | DeepCrack test | cldice | -0.60 [-1.95, +0.45] |
| R34 + AdaBN vs ResNet-34 U-Net | DeepCrack test | tolf1 | -0.73 [-2.13, +0.43] |
| R34 + AdaBN vs ResNet-34 U-Net | DeepCrack test | merges_tip | +0.00 [-0.02, +0.02] |
| R34 + AdaBN vs ResNet-34 U-Net | crkwh100 | tolf1 | +4.89 [+0.97, +9.06] * |
| R34 + AdaBN vs ResNet-34 U-Net | crkwh100 | skel_tolf1 | +6.57 [+2.77, +10.60] * |
| R34 + AdaBN vs ResNet-34 U-Net | crackls315 | tolf1 | +5.17 [+1.86, +8.49] * |
| R34 + AdaBN vs ResNet-34 U-Net | crackls315 | skel_tolf1 | +6.23 [+3.05, +9.38] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +2.40 [+0.96, +4.43] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +1.80 [+0.54, +3.57] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +2.08 [+0.75, +3.98] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.03 [-0.01, +0.07] |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | +6.38 [+4.51, +8.60] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | +7.00 [+5.01, +9.39] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | +14.20 [+12.34, +16.06] * |
| Ensemble R34 + DINOv2 vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | +13.98 [+12.13, +15.81] * |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +1.16 [+0.08, +2.35] * |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +0.86 [+0.02, +1.79] * |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +0.88 [+0.07, +1.89] * |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | -0.00 [-0.03, +0.02] |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -1.18 [-2.52, +0.09] |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -1.07 [-2.39, +0.17] |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | +4.48 [+3.35, +5.66] * |
| Ensemble ConvNeXt-T vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | +4.15 [+3.09, +5.27] * |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | dice | -0.05 [-0.37, +0.23] |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | -0.09 [-0.37, +0.16] |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | -0.13 [-0.40, +0.10] |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.00 [-0.01, +0.01] |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -0.49 [-0.93, -0.05] * |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -0.23 [-0.67, +0.20] |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -0.65 [-0.99, -0.34] * |
| Ensemble R34 (5 seeds) vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -0.60 [-0.93, -0.28] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +2.30 [+1.12, +4.16] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +1.86 [+0.87, +3.40] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +1.93 [+0.85, +3.63] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.01 [-0.01, +0.03] |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | +3.63 [+2.27, +5.34] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | +3.92 [+2.51, +5.69] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | +9.17 [+8.07, +10.33] * |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | +8.92 [+7.83, +10.06] * |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | DeepCrack test | dice | -0.87 [-2.49, +0.59] |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | -0.04 [-1.42, +1.06] |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | -0.03 [-1.48, +1.22] |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.01 [-0.01, +0.04] |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | +8.77 [+5.10, +12.70] * |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | +10.80 [+7.18, +14.66] * |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | +12.90 [+10.00, +15.72] * |
| Ensemble R34 + AdaBN vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | +13.71 [+10.98, +16.39] * |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | dice | -0.13 [-0.87, +0.61] |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | cldice | +0.16 [-0.52, +0.70] |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | tolf1 | +0.23 [-0.46, +0.88] |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | merges_tip | +0.00 [-0.02, +0.02] |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crkwh100 | tolf1 | +9.47 [+6.30, +12.86] * |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crkwh100 | skel_tolf1 | +10.23 [+6.92, +13.63] * |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crackls315 | tolf1 | +10.58 [+8.65, +12.55] * |
| Ensemble mix + AdaBN vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crackls315 | skel_tolf1 | +10.89 [+8.97, +12.84] * |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +0.01 [-0.05, +0.08] |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +0.08 [-0.06, +0.24] |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | -0.10 [-0.22, +0.02] |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.00 [+0.00, +0.00] |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -2.21 [-2.80, -1.67] * |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -2.16 [-2.74, -1.63] * |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -2.42 [-2.83, -2.03] * |
| Ensemble R34 + hysteresis vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -2.45 [-2.86, -2.06] * |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | dice | +0.02 [-0.05, +0.10] |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | cldice | +0.16 [+0.04, +0.30] * |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | tolf1 | -0.10 [-0.25, +0.02] |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | DeepCrack test | merges_tip | +0.00 [+0.00, +0.00] |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crkwh100 | tolf1 | -2.75 [-3.47, -2.10] * |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crkwh100 | skel_tolf1 | -2.72 [-3.44, -2.07] * |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crackls315 | tolf1 | -3.70 [-4.24, -3.20] * |
| Ensemble mix + hysteresis vs Ensemble mix (R34, R34+DINOv2, ConvNeXt) | crackls315 | skel_tolf1 | -3.62 [-4.15, -3.15] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | DeepCrack test | dice | +0.54 [+0.05, +1.16] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | DeepCrack test | cldice | +0.53 [+0.11, +1.11] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | DeepCrack test | tolf1 | +0.46 [-0.01, +1.06] |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | DeepCrack test | merges_tip | +0.00 [-0.01, +0.02] |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | crkwh100 | tolf1 | -1.31 [-1.97, -0.72] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | crkwh100 | skel_tolf1 | -1.06 [-1.74, -0.45] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | crackls315 | tolf1 | -0.56 [-1.02, -0.09] * |
| Blend ens R34 / ens SRec 0.25 vs Ensemble R34 (3 seeds) | crackls315 | skel_tolf1 | -0.44 [-0.91, +0.04] |
