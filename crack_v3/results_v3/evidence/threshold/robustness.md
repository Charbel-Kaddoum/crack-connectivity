| Method | Frozen threshold | Val Dice at it | Dice range, threshold ±25 % | Best possible val Dice @ threshold | Val FP % at it |
|---|---|---|---|---|---|
| Baseline U-Net | 0.650 | 80.12 | 80.01-80.12 | 80.12 @ 0.631 | 0.827 |
| Baseline U-Net + soft-clDice | 0.500 | 80.74 | 80.66-80.77 | 80.77 @ 0.620 | 0.824 |
| ResNet-34 U-Net | 0.149 | 84.68 | 84.45-84.87 | 85.59 @ 0.529 | 0.828 |
| ResNet-34 U-Net + external pretraining | 0.149 | 84.71 | 84.50-84.89 | 85.85 @ 0.502 | 0.829 |

Validation only (50 images, seed mean). 'Best possible' is NOT used for any choice: the frozen thresholds match the v2 baseline's FP rate; this shows how much Dice that equal-FP rule costs or gains.


| Method | ECE (15 bins, all pixels) | Frozen threshold |
|---|---|---|
| Baseline U-Net | 1.02 | 0.650 |
| Baseline U-Net + soft-clDice | 0.99 | 0.500 |
| ResNet-34 U-Net | 0.57 | 0.149 |
| ResNet-34 U-Net + external pretraining | 0.59 | 0.149 |

A low frozen threshold (e.g. 0.07-0.15 for v3) means the network's probabilities are not calibrated for crack pixels; the equal-FP rule corrects for this, a fixed 0.5 cut-off would not.
