# v3 research notes: what was considered, what was picked, and what to expect

Written December 5, 2026. Numbers quoted from papers use their own splits and metrics, so they
show direction only and can't be compared with ours one to one.

## 1. Where the current model loses

The current v2 test numbers (3 seeds, at the baseline's FP rate of about 0.49%) are: Dice 74.3,
clDice 79.2, 35.7 of 343 paths broken, and Betti-0 error 10.0. The handoff's validation diagnosis
found that **27 of 41 path failures missed an endpoint** (a faint piece was not detected at all)
and only 14 were a short break between two detected ends. So closing and gap-filling can only
fix the smaller group, and each of them adds merges (closing 7x7: 32.7 to 47.7 merges).
Most of the remaining gain needs **better detection of faint cracks**, which needs more context
and better features than a 117k-parameter network trained from scratch can give.

Evidence that the backbone is the bottleneck:
* Our own handoff: a frozen ImageNet ResNet-18 feature correction raised test Dice 74.9 to 78.1.
* CrackSCF paper (arXiv 2408.12815), DeepCrack (537 images) table: a plain UNet++ reaches
  ODS 0.842. ODS is close to pooled F1. Our v2 baseline's pooled F1 is about 0.77.
* OmniCrack30k (CVPRW 2024): nnU-Net reaches clIoU(4 px) 82.4 on DeepCrack, and pretraining on a
  merged crack collection raises it to 84.3. Transfer from other crack data helps a little.

## 2. Methods considered

| Method | Cost | Evidence | Decision |
|---|---|---|---|
| **Pretrained encoder U-Net, end-to-end** | ~25M params, ~4 GB at batch 8 | Biggest and most consistent gains in crack benchmarks; our frozen-feature result | **Core of v3** (ResNet-34 + full-res branch for 1-px cracks) |
| **Skeleton Recall loss** (Kirchhoff et al., ECCV 2024) | +8% train time (clDice: +88%) | Better clDice and Betti-0 on DRIVE and Roads; a 2025 crack paper (Future Transportation 5(4):177) and a 2026 IEEE paper use it for thin cracks | **v3 arm** |
| **Affinity / connectivity head** (DconnNet, CVPR 2023; maximin affinity) | Tiny head, used in training only | WPRF (arXiv 2607.07123) adds an affinity + reachability head: +2.6 to +3.0 clDice on DeepCrack for CS-Net and Mask2Former | **v3 arm** in a simpler form: same-crack affinity at 1 and 3 px, which explicitly labels near-touching different cracks as "not connected" |
| WPRF full reachability loss | 2-8x train time, complex DP | Same paper | Not built: too slow and risky for the deadline |
| soft-clDice | +88% time | Already tested in v2: +clDice, but more missed components | Kept only as an option (`--cl`) |
| Betti matching / persistent-homology losses | Very slow on 384x544 images | Strong on small medical crops | Not used |
| SAM / DINOv2 / Mamba crack models (CrackSAM, SCSegamba, CrackSCF) | Heavy; patch-14/16 tokens blur 1-px cracks; harder to train in 8 GB | Strong benchmark numbers but often unclear protocols | Not used: a strong CNN U-Net is the safer bet in the time left |
| Test-time 4-view averaging | 4x inference | v2 and handoff: +0.7 to +0.8 Dice | **Tried for every v3 arm; validation decides** |

## 3. Datasets considered

| Dataset | Size / masks | Annotation style | Terms found | Use in v3 |
|---|---|---|---|---|
| **CRACK500** (Yang et al. 2019) | 500 photos, 3,368 crops 640x360, train/val/test given | Full width, close to DeepCrack | No explicit license; authors ask for citation; academic use is the norm | **Pretraining** (traincrop + valcrop) |
| **CFD** (your audited split) | 117 usable, 480x320 | Thinner | Non-commercial research (already recorded) | **Pretraining, train split only** |
| **CRKWH100** (Zou et al., TIP 2019) | 100, 512x512, visible-light pavement | Thin | No explicit license; from the DeepCrack (Zou) repo | **Fresh untouched test** |
| CrackLS315 | 315, 512x512, laser-lit | Thin | Same | Optional second fresh test (bigger domain shift) |
| CrackTree260 | 260, 800x600 | Very thin (near 1 px) | Same | Not recommended for pretraining: the width mismatch teaches thin outputs |
| GAPs384, AEL | Coarse or few labels | Mixed | Varies | Skipped |
| CrackSeg9k, Khanh11k, OmniCrack30k, CrackVision12K | Large merged collections | Mixed | Varies | **Avoid: they contain DeepCrack itself.** OmniCrack30k even puts 236 DeepCrack test images in its test split. Using them would leak the test set. |
| TUT (2024) | 1,408, 640x640, 8 scene types | Full width | Download and license not stated in the paper | Skipped |

`prepare_external.py` screens every external image against all 537 DeepCrack photos in 8
orientations. It catches resized, rotated and mirrored copies, but not small crops.

## 4. Expected gains (honest)

These are expectations, not measurements. No v3 model has been trained on a GPU yet. This
sandbox has no GPU and can't download ImageNet weights, so I only checked that the pipeline runs
and learns: a random-init v3 model reached validation Dice 0.42 after 200 CPU updates.

* **Pretrained U-Net vs v2 baseline (DeepCrack, equal FP rate):** likely +3 to +6 Dice, with
  fewer missed components and broken paths, because faint pieces get detected. This is the most
  likely real gain.
* **Skeleton Recall:** small. Expect +0 to +1 clDice and a few more continuous paths, with Dice
  about the same. It may also raise merges a little. The selection rule caps merges at v2's level.
* **Affinity head:** uncertain, could be 0. It is the part aimed directly at false bridges, so
  report it either way.
* **External pretraining:** on DeepCrack, 0 to +1.5 Dice. CFD mixing gave about 0 before, but a
  pretrained network uses extra data better. On the fresh dataset the gain should be clearer.
* **Fresh dataset (CRKWH100):** v3 should beat v2 by a wide margin on tolerance F1 and clDice.
  v2 is weak out of domain (zero-shot CFD Dice was 39.9). Expect strict Dice to stay low for
  every model because of the width mismatch.
* **False bridges at the 16 test separation sites:** the denominator is tiny. Don't expect a
  significant difference. Report gap-tolerant merges and Betti-0 as the main bridge evidence.
