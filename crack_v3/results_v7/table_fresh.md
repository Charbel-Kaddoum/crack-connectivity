Transfer-DEVELOPMENT sets (CRKWH100, CrackLS315): never trained on, but used for choices since v4. Thresholds from DeepCrack validation. tol-F1: 2 px tolerance. Skeleton tol-F1 thins the prediction first, so drawing cracks wider than the 1-px annotation is not penalised. ODS/OIS pick the best threshold on the test images themselves (oracle, literature style).

**crkwh100** (100 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 65.3 ± 2.3 | 65.1 ± 2.3 | 50.6 ± 1.7 | 25.0 ± 2.5 | 32.9 ± 1.0 | 69.0 ± 1.7 | 69.2 ± 1.7 |
| R34 + DG augmentation | 65.4 ± 5.5 | 65.9 ± 5.5 | 50.8 ± 3.8 | 25.5 ± 4.2 | 32.3 ± 2.3 | 68.5 ± 5.1 | 69.0 ± 5.0 |
| Ensemble R34 (3 seeds) | 66.5 | 66.3 | 51.7 | 25.7 | 33.9 | 71.6 | 71.9 |
| R34 + DINOv2 (frozen) | 72.3 ± 0.3 | 72.7 ± 0.4 | 54.5 ± 0.6 | 27.3 ± 0.5 | 34.6 ± 0.6 | 74.2 ± 0.4 | 74.6 ± 0.4 |
| ConvNeXt-T U-Net | 64.4 ± 5.1 | 64.4 ± 4.9 | 49.8 ± 3.7 | 22.3 ± 3.2 | 32.0 ± 3.7 | 65.9 ± 5.3 | 66.0 ± 5.3 |
| Ensemble R34 + DINOv2 | 72.8 | 73.3 | 54.8 | 27.9 | 35.3 | 76.0 | 76.4 |
| Ensemble ConvNeXt-T | 65.3 | 65.2 | 50.3 | 24.0 | 33.3 | 69.7 | 69.8 |
| Ensemble R34 (5 seeds) | 66.0 | 66.0 | 51.4 | 25.2 | 32.7 | 71.9 | 72.3 |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) | 70.1 | 70.2 | 53.6 | 27.5 | 35.3 | 75.8 | 76.1 |
| R34 + AdaBN | 70.2 ± 11.4 | 71.7 ± 10.8 | 52.0 ± 8.5 | 17.3 ± 10.5 | 30.9 ± 7.0 | 70.6 ± 10.9 | 74.7 ± 9.3 |
| R34 + DINOv2 + AdaBN | 70.5 ± 3.0 | 71.9 ± 2.0 | 50.5 ± 2.7 | 25.1 ± 2.1 | 29.3 ± 2.6 | 75.7 ± 1.7 | 80.2 ± 0.9 |
| ConvNeXt-T + AdaBN | 64.9 ± 8.7 | 64.8 ± 8.2 | 48.0 ± 6.9 | 20.6 ± 3.3 | 28.9 ± 4.8 | 66.3 ± 6.6 | 71.0 ± 3.7 |
| Ensemble R34 + AdaBN | 75.2 | 77.0 | 55.3 | 22.6 | 32.1 | 76.1 | 81.3 |
| Ensemble mix + AdaBN | 79.5 | 80.4 | 58.3 | 27.1 | 34.2 | 79.9 | 84.2 |
| Ensemble R34 + hysteresis | 64.2 | 64.1 | 50.6 | 19.9 | 32.9 | 71.9 | 72.6 |
| Ensemble mix + hysteresis | 67.3 | 67.5 | 52.2 | 21.3 | 34.2 | 76.2 | 76.9 |
| Blend ens R34 / ens SRec 0.25 | 65.1 | 65.2 | 51.0 | 24.6 | 32.3 | 71.3 | 71.8 |
| Baseline U-Net | 20.6 ± 3.1 | 20.5 ± 2.4 | 15.1 ± 2.4 | 5.6 ± 1.9 | 11.1 ± 2.1 | – | – |
| Baseline + closing 7x7 | 20.1 ± 3.0 | 20.1 ± 2.3 | 14.9 ± 2.3 | 5.6 ± 1.9 | 11.0 ± 2.1 | – | – |
| Baseline + soft-clDice | 21.3 ± 6.5 | 22.3 ± 4.5 | 16.8 ± 4.2 | 6.1 ± 3.1 | 11.0 ± 4.0 | – | – |

**crackls315** (315 images, zero-shot)

| Method | tol-F1 | skeleton tol-F1 | clDice | AP | strict Dice | ODS (oracle) | OIS (oracle) |
|---|---|---|---|---|---|---|---|
| ResNet-34 U-Net | 40.1 ± 2.9 | 40.1 ± 3.0 | 28.4 ± 2.2 | 13.7 ± 1.9 | 21.0 ± 1.6 | 43.9 ± 2.9 | 44.2 ± 2.9 |
| R34 + DG augmentation | 34.1 ± 7.3 | 34.8 ± 7.3 | 24.5 ± 5.3 | 10.8 ± 3.0 | 16.8 ± 3.9 | 37.0 ± 8.4 | 38.0 ± 8.2 |
| Ensemble R34 (3 seeds) | 40.9 | 40.9 | 28.9 | 14.5 | 21.5 | 47.0 | 47.4 |
| R34 + DINOv2 (frozen) | 54.7 ± 1.5 | 54.5 ± 1.4 | 38.0 ± 0.9 | 19.8 ± 0.5 | 27.2 ± 0.7 | 56.7 ± 1.4 | 57.0 ± 1.3 |
| ConvNeXt-T U-Net | 42.6 ± 8.5 | 42.4 ± 8.2 | 30.3 ± 6.0 | 13.6 ± 3.5 | 22.0 ± 4.6 | 43.8 ± 8.7 | 44.1 ± 8.7 |
| Ensemble R34 + DINOv2 | 55.1 | 54.9 | 38.2 | 20.4 | 27.7 | 58.7 | 59.1 |
| Ensemble ConvNeXt-T | 45.4 | 45.0 | 32.0 | 15.0 | 23.8 | 49.2 | 49.6 |
| Ensemble R34 (5 seeds) | 40.2 | 40.3 | 28.6 | 14.4 | 21.0 | 46.7 | 47.3 |
| Ensemble mix (R34, R34+DINOv2, ConvNeXt) | 50.0 | 49.8 | 34.9 | 18.5 | 26.0 | 57.2 | 57.8 |
| R34 + AdaBN | 45.3 ± 16.3 | 46.3 ± 15.6 | 30.1 ± 10.6 | 11.2 ± 8.7 | 21.1 ± 8.2 | 46.6 ± 15.8 | 52.5 ± 14.4 |
| R34 + DINOv2 + AdaBN | 42.3 ± 5.9 | 44.6 ± 3.4 | 27.2 ± 3.1 | 15.5 ± 1.3 | 17.1 ± 3.6 | 51.5 ± 2.9 | 56.6 ± 2.4 |
| ConvNeXt-T + AdaBN | 38.0 ± 8.6 | 38.3 ± 7.5 | 24.4 ± 5.3 | 12.1 ± 2.6 | 16.4 ± 4.0 | 42.9 ± 5.0 | 48.6 ± 4.2 |
| Ensemble R34 + AdaBN | 53.8 | 54.6 | 35.3 | 15.8 | 24.3 | 56.7 | 63.3 |
| Ensemble mix + AdaBN | 60.6 | 60.7 | 40.2 | 18.8 | 27.9 | 60.8 | 66.8 |
| Ensemble R34 + hysteresis | 38.5 | 38.4 | 28.1 | 12.3 | 20.7 | 47.7 | 48.4 |
| Ensemble mix + hysteresis | 46.3 | 46.2 | 33.4 | 15.7 | 24.7 | 57.8 | 58.8 |
| Blend ens R34 / ens SRec 0.25 | 40.3 | 40.5 | 28.7 | 14.2 | 20.8 | 47.3 | 48.0 |
| Baseline U-Net | 10.7 ± 1.2 | 10.1 ± 1.2 | 6.8 ± 0.8 | 2.2 ± 0.7 | 5.8 ± 0.5 | – | – |
| Baseline + closing 7x7 | 10.3 ± 1.2 | 9.8 ± 1.2 | 6.6 ± 0.8 | 2.2 ± 0.7 | 5.7 ± 0.5 | – | – |
| Baseline + soft-clDice | 11.1 ± 2.6 | 10.6 ± 2.4 | 7.7 ± 2.0 | 2.9 ± 2.0 | 6.2 ± 1.8 | – | – |
