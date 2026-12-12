| Model | Radius with 50 % of gradient (px) | Radius with 90 % (px) | Crack pixels |
|---|---|---|---|
| Baseline U-Net (0.12 M params) | 7.5 ± 2.0 | 16.1 ± 1.2 | 24 |
| ResNet-34 U-Net (24.5 M params) | 46.7 ± 8.6 | 91.8 ± 4.2 | 24 |

Effective receptive field: |d logit(pixel) / d input| on DeepCrack validation crack pixels, window 193 px. Larger radius = the decision uses more surrounding context.
