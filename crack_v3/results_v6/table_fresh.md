Transfer-DEVELOPMENT sets (CRKWH100, CrackLS315): never trained on, but they have guided choices since v4, so they are no longer untouched tests. Thresholds from DeepCrack validation. tol-F1: 2 px tolerance. Skeleton tol-F1 thins the prediction first, so drawing cracks wider than the 1-px annotation is not penalised. ODS/OIS pick the best threshold on the test images themselves (oracle, literature style).

**crkwh100** (100 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 65.3 ± 2.3 | 65.1 ± 2.3 | 50.6 ± 1.7 | 25.0 ± 2.5 | 32.9 ± 1.0 | 69.0 ± 1.7 | 69.2 ± 1.7 |
| R34 + DG augmentation | 65.4 ± 5.5 | 65.9 ± 5.5 | 50.8 ± 3.8 | 25.5 ± 4.2 | 32.3 ± 2.3 | 68.5 ± 5.1 | 69.0 ± 5.0 |
| R34 + Skeleton Recall 1.0 | 64.7 ± 5.9 | 65.8 ± 6.2 | 49.9 ± 4.1 | 23.2 ± 3.0 | 28.3 ± 1.7 | 69.2 ± 4.2 | 70.6 ± 4.3 |
| Ensemble R34 (3 seeds) | 66.5 | 66.3 | 51.7 | 25.7 | 33.9 | 71.6 | 71.9 |
| Ensemble R34 + DG (3 seeds) | 67.5 | 68.0 | 52.3 | 27.2 | 33.5 | 73.5 | 74.1 |
| Blend alpha 0.75 (R34 weight) | 67.0 | 67.1 | 52.1 | 26.5 | 34.0 | 73.3 | 73.7 |
| Blend alpha 0.50 | 67.3 | 67.5 | 52.2 | 26.5 | 33.9 | 73.8 | 74.3 |
| Blend alpha 0.25 | 67.4 | 67.8 | 52.3 | 27.0 | 33.7 | 73.7 | 74.3 |
| R34 + hard sampling | 63.0 ± 5.1 | 63.0 ± 5.5 | 48.8 ± 3.8 | 24.3 ± 0.5 | 32.1 ± 0.2 | 68.8 ± 3.1 | 69.1 ± 3.3 |
| R34 + Skeleton Recall 0.25 | 62.5 ± 2.2 | 62.8 ± 2.0 | 48.8 ± 1.4 | 22.5 ± 1.5 | 30.2 ± 1.9 | 65.9 ± 2.9 | 66.4 ± 2.6 |
| Ensemble R34 + hard (3 seeds) | 64.4 | 64.3 | 49.8 | 25.4 | 32.6 | 71.5 | 71.9 |
| Ensemble R34 + SRec 0.25 (3 seeds) | 63.4 | 63.7 | 49.8 | 23.3 | 30.8 | 69.3 | 69.8 |
| Baseline U-Net | 20.6 ± 3.1 | 20.5 ± 2.4 | 15.1 ± 2.4 | 5.6 ± 1.9 | 11.1 ± 2.1 | – | – |
| Baseline + closing 7x7 | 20.1 ± 3.0 | 20.1 ± 2.3 | 14.9 ± 2.3 | 5.6 ± 1.9 | 11.0 ± 2.1 | – | – |
| Baseline + soft-clDice | 21.3 ± 6.5 | 22.3 ± 4.5 | 16.8 ± 4.2 | 6.1 ± 3.1 | 11.0 ± 4.0 | – | – |

**crackls315** (315 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 40.1 ± 2.9 | 40.1 ± 3.0 | 28.4 ± 2.2 | 13.7 ± 1.9 | 21.0 ± 1.6 | 43.9 ± 2.9 | 44.2 ± 2.9 |
| R34 + DG augmentation | 34.1 ± 7.3 | 34.8 ± 7.3 | 24.5 ± 5.3 | 10.8 ± 3.0 | 16.8 ± 3.9 | 37.0 ± 8.4 | 38.0 ± 8.2 |
| R34 + Skeleton Recall 1.0 | 38.1 ± 4.1 | 38.4 ± 4.4 | 27.7 ± 3.0 | 13.0 ± 1.1 | 18.8 ± 1.4 | 44.6 ± 3.2 | 45.3 ± 3.4 |
| Ensemble R34 (3 seeds) | 40.9 | 40.9 | 28.9 | 14.5 | 21.5 | 47.0 | 47.4 |
| Ensemble R34 + DG (3 seeds) | 36.1 | 36.9 | 26.0 | 12.3 | 18.0 | 42.9 | 44.3 |
| Blend alpha 0.75 (R34 weight) | 39.6 | 39.8 | 28.3 | 14.1 | 20.7 | 46.3 | 47.3 |
| Blend alpha 0.50 | 38.4 | 38.7 | 27.4 | 13.5 | 19.7 | 45.6 | 46.9 |
| Blend alpha 0.25 | 37.0 | 37.7 | 26.7 | 13.1 | 18.7 | 44.7 | 46.1 |
| R34 + hard sampling | 37.9 ± 4.7 | 38.0 ± 4.9 | 26.9 ± 3.7 | 14.1 ± 1.7 | 19.7 ± 2.1 | 44.2 ± 3.8 | 44.6 ± 3.9 |
| R34 + Skeleton Recall 0.25 | 39.3 ± 2.6 | 39.6 ± 2.4 | 28.2 ± 1.8 | 12.8 ± 0.8 | 19.8 ± 1.3 | 42.7 ± 2.4 | 43.2 ± 2.4 |
| Ensemble R34 + hard (3 seeds) | 38.9 | 39.0 | 27.8 | 15.2 | 20.3 | 46.8 | 47.9 |
| Ensemble R34 + SRec 0.25 (3 seeds) | 39.6 | 39.9 | 28.5 | 13.6 | 20.1 | 46.0 | 46.8 |
| Baseline U-Net | 10.7 ± 1.2 | 10.1 ± 1.2 | 6.8 ± 0.8 | 2.2 ± 0.7 | 5.8 ± 0.5 | – | – |
| Baseline + closing 7x7 | 10.3 ± 1.2 | 9.8 ± 1.2 | 6.6 ± 0.8 | 2.2 ± 0.7 | 5.7 ± 0.5 | – | – |
| Baseline + soft-clDice | 11.1 ± 2.6 | 10.6 ± 2.4 | 7.7 ± 2.0 | 2.9 ± 2.0 | 6.2 ± 1.8 | – | – |
