| Model | Params | Train min / run | Total min | GPU | CPU ms/img (1 view) | ms/img (4-view) |
|---|---|---|---|---|---|---|
| v2 compact U-Net (baseline) | 0.117 M | 6.3 ± 0.0 (n=3) | 19 | NVIDIA GeForce RTX 4060 Laptop GPU | 6 | 13 |
| v2 compact U-Net + soft-clDice | 0.117 M | 7.8 ± 0.0 (n=5) | 39 | NVIDIA GeForce RTX 4060 Laptop GPU | 6 | 13 |
| v3 ResNet-34 U-Net (r34) | 24.502 M | 28.2 ± 0.2 (n=3) | 85 | NVIDIA GeForce RTX 4060 Laptop GPU | 15 | 49 |
| v3 + Skeleton Recall | 24.502 M | 28.1 | 28 | NVIDIA GeForce RTX 4060 Laptop GPU | 15 | 49 |
| v3 + Skeleton Recall + affinity head | 24.502 M | 29.8 | 30 | NVIDIA GeForce RTX 4060 Laptop GPU | 15 | 49 |
| v3 external pretraining (CRACK500+CFD) | 24.502 M | 42.1 | 42 | NVIDIA GeForce RTX 4060 Laptop GPU | 15 | 49 |
| v3 fine-tune after ext. pretraining | 24.502 M | 28.1 ± 0.1 (n=3) | 84 | NVIDIA GeForce RTX 4060 Laptop GPU | 15 | 49 |
Parameters counted from the model code (v3 encoder alone: 21.28 M, ImageNet initialised; the affinity head is used in training only, so inference cost equals r34). Training minutes from each run.json (wall clock including validation). Inference: mean ms per 384x544 image on NVIDIA GeForce RTX 4060 Laptop GPU, after 2 warm-up images, 10 images, model forward + sigmoid only. v2 trains on whole images for its epoch budget; v3 trains for a fixed number of 352-px crop updates.
