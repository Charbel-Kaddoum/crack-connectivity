Fresh datasets, never used for training or any choice. Thresholds from DeepCrack validation. tol-F1: 2 px tolerance. Skeleton tol-F1 thins the prediction first, so drawing cracks wider than the 1-px annotation is not penalised. ODS/OIS pick the best threshold on the test images themselves (oracle, literature style).

**crkwh100** (100 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 65.3 ± 2.3 | 65.1 ± 2.3 | 50.6 ± 1.7 | 25.0 ± 2.5 | 32.9 ± 1.0 | 69.0 ± 1.7 | 69.2 ± 1.7 |
| + Skeleton Recall | 64.7 ± 5.9 | 65.8 ± 6.2 | 49.9 ± 4.1 | 23.2 ± 3.0 | 28.3 ± 1.7 | 69.2 ± 4.2 | 70.6 ± 4.3 |
| + Skeleton Recall + affinity | 63.3 ± 8.1 | 64.1 ± 8.4 | 49.1 ± 5.1 | 23.0 ± 3.3 | 28.5 ± 2.4 | 68.0 ± 6.3 | 69.5 ± 6.9 |
| + Skeleton Recall, thin target | 62.1 ± 7.5 | 62.5 ± 7.5 | 47.5 ± 5.1 | 22.8 ± 3.0 | 28.3 ± 3.5 | 66.8 ± 7.0 | 67.7 ± 6.8 |
| + CRACK500+CFD pretraining | 60.3 ± 3.0 | 60.0 ± 3.3 | 46.6 ± 2.3 | 22.9 ± 1.3 | 30.1 ± 1.3 | 63.5 ± 2.5 | 63.9 ± 2.5 |
| + CFD-only pretraining | 60.4 ± 7.8 | 60.5 ± 8.2 | 46.6 ± 5.5 | 23.2 ± 2.7 | 31.7 ± 2.0 | 65.7 ± 6.3 | 66.0 ± 6.5 |
| Baseline U-Net | 20.6 ± 3.1 | 20.5 ± 2.4 | 15.1 ± 2.4 | 5.6 ± 1.9 | 11.1 ± 2.1 | – | – |
| Baseline + closing 7x7 | 20.1 ± 3.0 | 20.1 ± 2.3 | 14.9 ± 2.3 | 5.6 ± 1.9 | 11.0 ± 2.1 | – | – |
| Baseline + soft-clDice | 21.3 ± 6.5 | 22.3 ± 4.5 | 16.8 ± 4.2 | 6.1 ± 3.1 | 11.0 ± 4.0 | – | – |

**crackls315** (315 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 40.1 ± 2.9 | 40.1 ± 3.0 | 28.4 ± 2.2 | 13.7 ± 1.9 | 21.0 ± 1.6 | 43.9 ± 2.9 | 44.2 ± 2.9 |
| + Skeleton Recall | 38.1 ± 4.1 | 38.4 ± 4.4 | 27.7 ± 3.0 | 13.0 ± 1.1 | 18.8 ± 1.4 | 44.6 ± 3.2 | 45.3 ± 3.4 |
| + Skeleton Recall + affinity | 35.6 ± 8.7 | 36.1 ± 9.0 | 26.1 ± 6.0 | 12.0 ± 2.0 | 17.4 ± 3.5 | 41.5 ± 7.8 | 42.5 ± 8.4 |
| + Skeleton Recall, thin target | 35.3 ± 6.9 | 35.5 ± 6.9 | 25.3 ± 4.8 | 12.5 ± 2.1 | 17.5 ± 3.2 | 40.9 ± 7.0 | 41.4 ± 7.1 |
| + CRACK500+CFD pretraining | 33.5 ± 4.8 | 33.3 ± 4.7 | 23.5 ± 3.3 | 10.8 ± 1.9 | 17.4 ± 2.5 | 36.5 ± 5.1 | 36.8 ± 5.1 |
| + CFD-only pretraining | 36.3 ± 7.7 | 36.3 ± 8.1 | 25.8 ± 5.6 | 12.7 ± 1.6 | 19.2 ± 3.3 | 40.5 ± 6.8 | 41.0 ± 7.2 |
| Baseline U-Net | 10.7 ± 1.2 | 10.1 ± 1.2 | 6.8 ± 0.8 | 2.2 ± 0.7 | 5.8 ± 0.5 | – | – |
| Baseline + closing 7x7 | 10.3 ± 1.2 | 9.8 ± 1.2 | 6.6 ± 0.8 | 2.2 ± 0.7 | 5.7 ± 0.5 | – | – |
| Baseline + soft-clDice | 11.1 ± 2.6 | 10.6 ± 2.4 | 7.7 ± 2.0 | 2.9 ± 2.0 | 6.2 ± 1.8 | – | – |
