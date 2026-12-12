False bridges on human-checked separate crack pairs, transfer sets. Sites frozen 2026-12-12T01:14:45+00:00 (sha 10bc6b10a0c0) from reference masks, labelled before any prediction was viewed. Models frozen; thresholds = frozen DeepCrack-validation thresholds (no tuning). Seed models: mean over seeds. Continuity sites are automatic (two points ~80 px apart on one annotated crack). The labels are a measurement only and were not used for any choice.
Freeze history: extend at 2026-12-12T01:14:45+00:00 (earlier freeze 2026-12-11T22:23:46+00:00, 55 separate pairs, labels kept).

**Rule:** ANCHOR rule (first version): a piece counts as found only if the prediction touches a 3-px disk at its anchor point; joined = a predicted path links the two disks inside the small site crop. Too strict when the prediction stops a few px short of the annotated tip, so it undercounts found pairs.

**Coverage** (sites scored per model; every model should have all of them)

| Model | Sites |
|---|---|
| v2 Baseline U-Net | 1413 / 1413 |
| v2 Baseline + closing 7x7 | 1413 / 1413 |
| v2 Baseline + soft-clDice | 1413 / 1413 |
| ResNet-34 U-Net | 1413 / 1413 |
| R34 + Skeleton Recall | 1413 / 1413 |
| Ensemble R34 (v6 pick) | 1413 / 1413 |
| Ensemble mix + AdaBN (v7 pick) | 1413 / 1413 |
| R34 + DINOv2 | 1413 / 1413 |

**CRKWH100 + CrackLS315 (pooled)**: 24 human-checked separate pairs, 600 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 98.6 | 1.0 | 4.4 | 94.6 | 81.6 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 98.6 | 1.1 | 4.2 | 94.7 | 79.2 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 98.6 | 2.5 | 4.9 | 92.6 | 66.2 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 93.1 | 13.7 | 18.8 | 67.6 | 57.9 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 95.8 | 18.1 | 13.9 | 68.0 | 43.6 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 95.8 | 13.7 | 20.2 | 66.2 | 59.6 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 75.0 | 25.7 | 37.2 | 37.2 | 59.2 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 88.9 | 18.8 | 27.4 | 53.8 | 59.3 |

**crackls315**: 20 human-checked separate pairs, 466 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | – | 100.0 | 0.3 | 3.7 | 96.0 | 92.9 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | – | 100.0 | 0.4 | 3.5 | 96.1 | 89.1 |
| v2 Baseline + soft-clDice | 3 | 0.0 | – | 100.0 | 0.9 | 3.6 | 95.5 | 81.0 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 96.7 | 11.1 | 16.2 | 72.7 | 59.3 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 98.3 | 13.8 | 12.4 | 73.8 | 47.3 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | – | 100.0 | 11.2 | 17.6 | 71.2 | 61.2 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 80.0 | 21.2 | 37.1 | 41.6 | 63.6 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 91.7 | 16.2 | 25.8 | 57.9 | 61.4 |

**crkwh100**: 4 human-checked separate pairs, 134 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 91.7 | 3.5 | 7.0 | 89.6 | 66.7 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 91.7 | 3.5 | 6.7 | 89.8 | 65.9 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 91.7 | 8.2 | 9.2 | 82.6 | 52.9 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 75.0 | 22.6 | 27.9 | 49.5 | 55.2 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 83.3 | 32.8 | 19.4 | 47.8 | 37.1 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 75.0 | 22.4 | 29.1 | 48.5 | 56.5 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 50.0 | 41.0 | 37.3 | 21.6 | 47.6 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 75.0 | 27.6 | 32.8 | 39.6 | 54.3 |

**lsu_iphone (sealed set, already scored once; measurement only)**: 98 human-checked separate pairs, 691 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 97.3 | 6.3 | 24.1 | 69.7 | 79.3 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 97.3 | 8.5 | 21.0 | 70.5 | 71.1 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 96.9 | 9.1 | 21.3 | 69.6 | 70.2 |
| ResNet-34 U-Net | 3 | 0.7 | 2.2 | 69.0 | 37.4 | 30.2 | 32.4 | 44.7 |
| R34 + Skeleton Recall | 3 | 1.0 | 3.9 | 73.8 | 50.6 | 24.7 | 24.7 | 32.8 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 63.3 | 40.4 | 34.7 | 24.9 | 46.2 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 53.1 | 59.5 | 23.9 | 16.6 | 28.6 |
| R34 + DINOv2 | 3 | 1.0 | 2.7 | 62.2 | 53.4 | 23.9 | 22.7 | 31.0 |

**Paired differences (A − B), percentage points, 95% cluster bootstrap over image groups.** \* = interval excludes 0. Discordant = pairs where only A bridges / only B bridges (majority of seeds).

| Block | A | B | Pairs | Δ false bridges | Δ bridges among detected | Discordant A-only / B-only | Δ broken paths |
|---|---|---|---|---|---|---|---|
| CRKWH100 + CrackLS315 | ResNet-34 U-Net | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +14.3 [+11.0, +17.7]\* |
| CRKWH100 + CrackLS315 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -0.2 [-0.5, -0.1]\* |
| CRKWH100 + CrackLS315 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +0.4 [-0.6, +1.4] |
| CRKWH100 + CrackLS315 | R34 + Skeleton Recall | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -4.8 [-6.8, -3.0]\* |
| CRKWH100 + CrackLS315 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.4 [+0.0, +2.8] |
| CRKWH100 + CrackLS315 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +18.4 [+13.9, +22.8]\* |
| CRKWH100 + CrackLS315 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +17.0 [+12.4, +21.5]\* |
| CRKWH100 + CrackLS315 | R34 + DINOv2 | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +8.6 [+5.6, +11.6]\* |
| crackls315 | ResNet-34 U-Net | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | +12.4 [+9.0, +15.9]\* |
| crackls315 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | -0.2 [-0.5, +0.0] |
| crackls315 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | -0.1 [-1.0, +0.8] |
| crackls315 | R34 + Skeleton Recall | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -3.8 [-5.7, -2.0]\* |
| crackls315 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | +1.4 [-0.1, +3.0] |
| crackls315 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +21.0 [+16.0, +25.9]\* |
| crackls315 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | +19.5 [+14.6, +24.5]\* |
| crackls315 | R34 + DINOv2 | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +9.7 [+6.4, +13.1]\* |
| crkwh100 | ResNet-34 U-Net | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +20.9 [+12.2, +29.7]\* |
| crkwh100 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -0.2 [-0.8, +0.0] |
| crkwh100 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +2.2 [-1.2, +5.6] |
| crkwh100 | R34 + Skeleton Recall | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -8.5 [-13.8, -3.1]\* |
| crkwh100 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.2 [-2.1, +4.8] |
| crkwh100 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +9.5 [-0.2, +19.0] |
| crkwh100 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +8.2 [-2.2, +18.5] |
| crkwh100 | R34 + DINOv2 | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +5.0 [-1.0, +11.3] |
| lsu_iphone | ResNet-34 U-Net | v2 Baseline U-Net | 98 | +0.7 [+0.0, +2.4] | +2.2 [+0.0, +7.6] | 1 / 0 | +6.1 [+1.8, +10.4]\* |
| lsu_iphone | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 98 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -3.1 [-4.1, -2.1]\* |
| lsu_iphone | v2 Baseline + soft-clDice | v2 Baseline U-Net | 98 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -2.7 [-4.4, -1.1]\* |
| lsu_iphone | R34 + Skeleton Recall | ResNet-34 U-Net | 98 | +0.3 [+0.0, +1.2] | +1.7 [+0.0, +5.8] | 0 / 0 | -5.5 [-7.4, -3.7]\* |
| lsu_iphone | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 98 | -0.7 [-2.4, +0.0] | -2.2 [-7.6, +0.0] | 0 / 1 | +4.5 [+2.7, +6.2]\* |
| lsu_iphone | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 98 | -0.7 [-2.4, +0.0] | -2.2 [-7.6, +0.0] | 0 / 1 | -6.3 [-9.3, -3.3]\* |
| lsu_iphone | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 98 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -10.9 [-14.3, -7.2]\* |
| lsu_iphone | R34 + DINOv2 | ResNet-34 U-Net | 98 | +0.3 [+0.0, +1.2] | +0.5 [+0.0, +2.0] | 0 / 0 | -6.3 [-8.8, -3.9]\* |
