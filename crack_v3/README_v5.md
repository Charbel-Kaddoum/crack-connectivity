# v5: making the ResNet-34 U-Net transfer better (Dec 9)

**Goal.** v4 showed the plain ResNet-34 U-Net is still best on the fresh sets, and its main fresh-set error is
*missed thin cracks*, not width. Every v4 idea that changed the target or the training data hurt. v5 therefore
attacks the domain gap itself, on DeepCrack only, with three cheap, well-supported levers:

| Arm | What changes | Why it should help on CRKWH100 / CrackLS315 |
|---|---|---|
| `r34_ms` (no training) | test-time: average of 4-view maps at 1x and 1.5x | upscaling makes 1-2 px fresh-set cracks look like DeepCrack's wider ones; the gap between your frozen tol-F1 and the oracle ODS (65 vs 69, 40 vs 44) says calibration/scale is part of the loss |
| `r34_dg` | domain-generalisation augmentation: scale 0.5-1.5 with thin-line-safe mask shrinking, 40% grayscale, stronger light/contrast, shadows, blur, noise, JPEG | both fresh sets are grey, DeepCrack is colour; zooming out teaches thin cracks. Data/augmentation beats architecture for cross-dataset transfer (OmniCrack30k, CrackSegFlow) |
| `r34_dg_ema` | + weight EMA 0.999 (checkpoints are the EMA weights) | flatter minima, usually better out-of-domain; also less seed noise |
| `r50_dg_ema` | ResNet-50 encoder, same recipe | more capacity/better ImageNet features once augmentation stops overfitting to DeepCrack colour |
| `*_ms` twins | multi-scale maps of every new arm | stacks with the above at zero training cost |

Same protocol as v3/v4: 4000 updates, batch 8, 352 px crops, best-validation-Dice checkpoint, thresholds
matched on DeepCrack validation to the v2 Baseline FP rate and frozen before any test/fresh map is read.
These are post-hoc follow-ups (test and fresh sets seen before); say so in the report.

**Expected time on the RTX 4060:** ~10 min multi-scale maps for the old R34 seeds, then per seed
35 + 36 + 58 min of training plus ~5 min maps per run, about 6.5-7 h. Order is seed-major and a run that would
overrun the 7 h budget is skipped (logged), so an early stop still leaves every arm with at least one seed.

**Files** (unzip into `crack_v3`; needs `score_v4.py` and `metrics_x.py` from crack_v4, already there):
`train_v5.py`, `run_v5.py`, `score_v5.py`, `v5_runs.ipynb`. Log: `runs_v3\run_v5_log.txt`. Results: `results_v5\`.

**CPU smoke test (sandbox):** fake 128 px data, 4 updates per arm, all 6 runs + maps + multi-scale + scoring
ran end to end and wrote every table and figure. Not tested: real GPU memory for ResNet-50 (if it runs out of
memory, that run is logged as FAILED and the chain continues).

Sources: [OmniCrack30k](https://openaccess.thecvf.com/content/CVPR2024W/VAND/papers/Benz_OmniCrack30k_A_Benchmark_for_Crack_Segmentation_and_the_Reasonable_Effectiveness_CVPRW_2024_paper.pdf),
[CrackSegFlow](https://arxiv.org/pdf/2601.03637), [crack DL review (generalisability)](https://arxiv.org/html/2508.10256v2),
[Coarse-to-fine crack cue for robust detection](https://arxiv.org/pdf/2507.16851).
