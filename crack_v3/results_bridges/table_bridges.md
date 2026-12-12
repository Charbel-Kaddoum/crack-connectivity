False bridges on human-checked separate crack pairs, transfer sets. Sites frozen 2026-12-12T01:14:45+00:00 (sha 10bc6b10a0c0) from reference masks, labelled before any prediction was viewed. Models frozen; thresholds = frozen DeepCrack-validation thresholds (no tuning). Seed models: mean over seeds. Continuity sites are automatic (two points ~80 px apart on one annotated crack). The labels are a measurement only and were not used for any choice.
Freeze history: extend at 2026-12-12T01:14:45+00:00 (earlier freeze 2026-12-11T22:23:46+00:00, 55 separate pairs, labels kept).

**Rule:** CENTRE-LINE rule (main): inside the 120 x 120 px window of the review sheets, each reference crack piece is reduced to its centre-line; the piece counts as FOUND if at least 50% of its centre-line (in the window, or within 25 px of its anchor, the part next to the gap) has prediction within (local annotation half-width + 2 px), i.e. the model drew that crack inside its annotation, give or take 2 px. Works for thin (CRKWH100, CrackLS315) and wide (LSU) annotations alike. A pair is JOINED (false bridge) if one 8-connected predicted component in the window comes within 2 px of both pieces. Continuity sites: anchor disks widened to the annotation half-width + 2 px.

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
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 97.2 | 1.0 | 5.4 | 93.6 | 84.3 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 97.2 | 1.2 | 5.1 | 93.7 | 81.4 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 95.8 | 2.6 | 5.9 | 91.5 | 69.9 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 79.2 | 14.1 | 20.8 | 65.1 | 59.6 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 80.6 | 18.7 | 15.4 | 65.9 | 45.2 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 79.2 | 14.0 | 22.5 | 63.5 | 61.6 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 45.8 | 26.7 | 39.7 | 33.7 | 59.8 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 61.1 | 19.1 | 30.3 | 50.6 | 61.4 |

**crackls315**: 20 human-checked separate pairs, 466 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | – | 100.0 | 0.3 | 4.6 | 95.1 | 94.2 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | – | 100.0 | 0.4 | 4.4 | 95.1 | 91.2 |
| v2 Baseline + soft-clDice | 3 | 0.0 | – | 100.0 | 0.9 | 4.9 | 94.3 | 85.0 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 85.0 | 11.5 | 18.1 | 70.4 | 61.1 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 86.7 | 14.5 | 13.6 | 71.9 | 48.3 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 85.0 | 11.4 | 20.0 | 68.7 | 63.7 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 50.0 | 22.1 | 39.9 | 38.0 | 64.4 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 63.3 | 16.6 | 29.0 | 54.4 | 63.6 |

**crkwh100**: 4 human-checked separate pairs, 134 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 83.3 | 3.5 | 8.0 | 88.6 | 69.6 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 83.3 | 3.7 | 7.5 | 88.8 | 66.7 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 75.0 | 8.5 | 9.7 | 81.8 | 53.4 |
| ResNet-34 U-Net | 3 | 0.0 | 0.0 | 50.0 | 23.1 | 30.1 | 46.8 | 56.5 |
| R34 + Skeleton Recall | 3 | 0.0 | 0.0 | 50.0 | 33.1 | 21.6 | 45.3 | 39.5 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 50.0 | 23.1 | 31.3 | 45.5 | 57.5 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 0.0 | 0.0 | 25.0 | 42.5 | 38.8 | 18.7 | 47.7 |
| R34 + DINOv2 | 3 | 0.0 | 0.0 | 50.0 | 27.6 | 35.1 | 37.3 | 56.0 |

**lsu_iphone (sealed set, already scored once; measurement only)**: 98 human-checked separate pairs, 691 automatic continuity sites

| Model | Seeds | False bridges (% of pairs) | Bridges among detected pairs (%) | Pair anchor missed (%) | Paths continuous (%) | Paths broken (%) | Path anchor missed (%) | Broken among detected paths (%) |
|---|---|---|---|---|---|---|---|---|
| v2 Baseline U-Net | 3 | 0.0 | 0.0 | 77.2 | 8.2 | 38.6 | 53.2 | 82.5 |
| v2 Baseline + closing 7x7 | 3 | 0.0 | 0.0 | 77.9 | 10.8 | 35.6 | 53.6 | 76.8 |
| v2 Baseline + soft-clDice | 3 | 0.0 | 0.0 | 75.2 | 11.2 | 34.2 | 54.5 | 75.3 |
| ResNet-34 U-Net | 3 | 0.7 | 1.1 | 36.4 | 43.4 | 37.0 | 19.6 | 46.0 |
| R34 + Skeleton Recall | 3 | 1.0 | 1.5 | 32.0 | 56.2 | 29.3 | 14.6 | 34.3 |
| Ensemble R34 (v6 pick) | 1 | 0.0 | 0.0 | 22.4 | 46.9 | 41.5 | 11.6 | 47.0 |
| Ensemble mix + AdaBN (v7 pick) | 1 | 1.0 | 1.3 | 19.4 | 66.7 | 26.0 | 7.2 | 28.1 |
| R34 + DINOv2 | 3 | 1.0 | 1.4 | 26.2 | 59.7 | 27.2 | 13.1 | 31.3 |

**Paired differences (A − B), percentage points, 95% cluster bootstrap over image groups.** \* = interval excludes 0. Discordant = pairs where only A bridges / only B bridges (majority of seeds).

| Block | A | B | Pairs | Δ false bridges | Δ bridges among detected | Discordant A-only / B-only | Δ broken paths |
|---|---|---|---|---|---|---|---|
| CRKWH100 + CrackLS315 | ResNet-34 U-Net | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +15.4 [+11.8, +19.1]\* |
| CRKWH100 + CrackLS315 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -0.3 [-0.5, -0.1]\* |
| CRKWH100 + CrackLS315 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +0.6 [-0.6, +1.7] |
| CRKWH100 + CrackLS315 | R34 + Skeleton Recall | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -5.4 [-7.4, -3.5]\* |
| CRKWH100 + CrackLS315 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.7 [+0.3, +3.2]\* |
| CRKWH100 + CrackLS315 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +18.9 [+14.3, +23.4]\* |
| CRKWH100 + CrackLS315 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +17.2 [+12.4, +21.9]\* |
| CRKWH100 + CrackLS315 | R34 + DINOv2 | ResNet-34 U-Net | 24 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +9.6 [+6.5, +12.5]\* |
| crackls315 | ResNet-34 U-Net | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | +13.4 [+9.6, +17.2]\* |
| crackls315 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | -0.2 [-0.5, +0.0] |
| crackls315 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 20 | +0.0 [+0.0, +0.0] | – | 0 / 0 | +0.2 [-0.9, +1.3] |
| crackls315 | R34 + Skeleton Recall | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -4.5 [-6.6, -2.5]\* |
| crackls315 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.9 [+0.4, +3.4]\* |
| crackls315 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +21.8 [+16.7, +26.9]\* |
| crackls315 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +20.0 [+14.7, +25.2]\* |
| crackls315 | R34 + DINOv2 | ResNet-34 U-Net | 20 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +10.9 [+7.5, +14.4]\* |
| crkwh100 | ResNet-34 U-Net | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +22.1 [+13.2, +31.3]\* |
| crkwh100 | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -0.5 [-1.2, +0.0] |
| crkwh100 | v2 Baseline + soft-clDice | v2 Baseline U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.7 [-1.7, +5.0] |
| crkwh100 | R34 + Skeleton Recall | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -8.5 [-13.4, -3.6]\* |
| crkwh100 | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +1.2 [-2.3, +5.0] |
| crkwh100 | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +8.7 [-1.0, +18.2] |
| crkwh100 | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +7.5 [-2.3, +17.3] |
| crkwh100 | R34 + DINOv2 | ResNet-34 U-Net | 4 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | +5.0 [-0.9, +10.9] |
| lsu_iphone | ResNet-34 U-Net | v2 Baseline U-Net | 98 | +0.7 [+0.0, +2.4] | +1.1 [+0.0, +3.6] | 1 / 0 | -1.6 [-7.4, +4.0] |
| lsu_iphone | v2 Baseline + closing 7x7 | v2 Baseline U-Net | 98 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -3.0 [-3.8, -2.2]\* |
| lsu_iphone | v2 Baseline + soft-clDice | v2 Baseline U-Net | 98 | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | 0 / 0 | -4.4 [-6.3, -2.4]\* |
| lsu_iphone | R34 + Skeleton Recall | ResNet-34 U-Net | 98 | +0.3 [+0.0, +1.2] | +0.4 [+0.0, +1.6] | 0 / 0 | -7.7 [-9.6, -5.9]\* |
| lsu_iphone | Ensemble R34 (v6 pick) | ResNet-34 U-Net | 98 | -0.7 [-2.4, +0.0] | -1.1 [-3.6, +0.0] | 0 / 1 | +4.5 [+2.2, +6.8]\* |
| lsu_iphone | Ensemble mix + AdaBN (v7 pick) | ResNet-34 U-Net | 98 | +0.3 [-2.0, +3.0] | +0.2 [-3.3, +3.6] | 1 / 1 | -11.0 [-14.0, -7.8]\* |
| lsu_iphone | Ensemble mix + AdaBN (v7 pick) | Ensemble R34 (v6 pick) | 98 | +1.0 [+0.0, +3.3] | +1.3 [+0.0, +4.0] | 1 / 0 | -15.5 [-19.1, -11.8]\* |
| lsu_iphone | R34 + DINOv2 | ResNet-34 U-Net | 98 | +0.3 [+0.0, +1.2] | +0.3 [+0.0, +1.1] | 0 / 0 | -9.8 [-12.0, -7.6]\* |
