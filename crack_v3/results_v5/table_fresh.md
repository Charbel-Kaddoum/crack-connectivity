Fresh datasets, never used for training or any choice. Thresholds from DeepCrack validation. tol-F1: 2 px tolerance. Skeleton tol-F1 thins the prediction first, so drawing cracks wider than the 1-px annotation is not penalised. ODS/OIS pick the best threshold on the test images themselves (oracle, literature style).

**crkwh100** (100 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 65.3 ± 2.3 | 65.1 ± 2.3 | 50.6 ± 1.7 | 25.0 ± 2.5 | 32.9 ± 1.0 | 69.0 ± 1.7 | 69.2 ± 1.7 |
| + Skeleton Recall | 64.7 ± 5.9 | 65.8 ± 6.2 | 49.9 ± 4.1 | 23.2 ± 3.0 | 28.3 ± 1.7 | 69.2 ± 4.2 | 70.6 ± 4.3 |
| R34 + multi-scale TTA | 61.6 ± 2.1 | 61.4 ± 2.1 | 48.1 ± 1.3 | 24.9 ± 1.8 | 32.9 ± 1.0 | 69.2 ± 1.1 | 69.5 ± 1.1 |
| R34 + DG augmentation | 65.4 ± 5.5 | 65.9 ± 5.5 | 50.8 ± 3.8 | 25.5 ± 4.2 | 32.3 ± 2.3 | 68.5 ± 5.1 | 69.0 ± 5.0 |
| R34 + DG aug + EMA | 64.9 ± 2.6 | 64.8 ± 2.8 | 50.3 ± 1.9 | 27.0 ± 1.0 | 33.5 ± 0.9 | 70.5 ± 2.4 | 70.9 ± 2.5 |
| R34 + DG aug + EMA + multi-scale | 60.4 ± 3.6 | 60.4 ± 3.8 | 46.9 ± 2.6 | 27.0 ± 0.9 | 33.5 ± 1.1 | 70.3 ± 2.3 | 70.8 ± 2.6 |
| R50 + DG aug + EMA | 62.3 ± 1.1 | 62.3 ± 1.3 | 48.8 ± 1.0 | 25.7 ± 1.0 | 32.5 ± 0.4 | 67.4 ± 1.5 | 67.7 ± 1.5 |
| R50 + DG aug + EMA + multi-scale | 58.4 ± 1.0 | 58.4 ± 1.1 | 45.8 ± 0.9 | 25.5 ± 0.9 | 32.2 ± 0.3 | 67.4 ± 1.3 | 67.8 ± 1.3 |
| R34 + DG aug + multi-scale | 63.2 ± 5.0 | 63.5 ± 5.0 | 49.1 ± 3.5 | 25.7 ± 3.4 | 32.8 ± 2.2 | 69.7 ± 3.9 | 70.4 ± 3.9 |
| Baseline U-Net | 20.6 ± 3.1 | 20.5 ± 2.4 | 15.1 ± 2.4 | 5.6 ± 1.9 | 11.1 ± 2.1 | – | – |
| Baseline + closing 7x7 | 20.1 ± 3.0 | 20.1 ± 2.3 | 14.9 ± 2.3 | 5.6 ± 1.9 | 11.0 ± 2.1 | – | – |
| Baseline + soft-clDice | 21.3 ± 6.5 | 22.3 ± 4.5 | 16.8 ± 4.2 | 6.1 ± 3.1 | 11.0 ± 4.0 | – | – |

**crackls315** (315 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 40.1 ± 2.9 | 40.1 ± 3.0 | 28.4 ± 2.2 | 13.7 ± 1.9 | 21.0 ± 1.6 | 43.9 ± 2.9 | 44.2 ± 2.9 |
| + Skeleton Recall | 38.1 ± 4.1 | 38.4 ± 4.4 | 27.7 ± 3.0 | 13.0 ± 1.1 | 18.8 ± 1.4 | 44.6 ± 3.2 | 45.3 ± 3.4 |
| R34 + multi-scale TTA | 39.0 ± 3.1 | 39.0 ± 3.0 | 27.8 ± 2.3 | 14.3 ± 2.3 | 20.8 ± 1.8 | 46.6 ± 2.8 | 47.2 ± 2.7 |
| R34 + DG augmentation | 34.1 ± 7.3 | 34.8 ± 7.3 | 24.5 ± 5.3 | 10.8 ± 3.0 | 16.8 ± 3.9 | 37.0 ± 8.4 | 38.0 ± 8.2 |
| R34 + DG aug + EMA | 32.9 ± 3.4 | 32.9 ± 3.6 | 23.7 ± 2.4 | 12.0 ± 0.8 | 17.6 ± 1.6 | 38.6 ± 3.1 | 39.0 ± 3.3 |
| R34 + DG aug + EMA + multi-scale | 31.0 ± 4.2 | 31.0 ± 4.4 | 22.4 ± 2.8 | 12.4 ± 1.1 | 17.0 ± 1.9 | 40.6 ± 3.7 | 41.3 ± 4.0 |
| R50 + DG aug + EMA | 32.6 ± 1.0 | 32.6 ± 1.0 | 23.5 ± 0.8 | 12.5 ± 0.8 | 17.5 ± 0.5 | 37.1 ± 0.5 | 37.5 ± 0.5 |
| R50 + DG aug + EMA + multi-scale | 30.7 ± 0.9 | 30.8 ± 0.7 | 22.2 ± 0.6 | 12.6 ± 1.1 | 16.8 ± 0.6 | 38.9 ± 0.6 | 39.5 ± 0.4 |
| R34 + DG aug + multi-scale | 35.1 ± 5.8 | 35.7 ± 5.6 | 25.3 ± 4.3 | 12.1 ± 2.5 | 17.7 ± 3.2 | 41.7 ± 6.8 | 43.3 ± 6.5 |
| Baseline U-Net | 10.7 ± 1.2 | 10.1 ± 1.2 | 6.8 ± 0.8 | 2.2 ± 0.7 | 5.8 ± 0.5 | – | – |
| Baseline + closing 7x7 | 10.3 ± 1.2 | 9.8 ± 1.2 | 6.6 ± 0.8 | 2.2 ± 0.7 | 5.7 ± 0.5 | – | – |
| Baseline + soft-clDice | 11.1 ± 2.6 | 10.6 ± 2.4 | 7.7 ± 2.0 | 2.9 ± 2.0 | 6.2 ± 1.8 | – | – |
