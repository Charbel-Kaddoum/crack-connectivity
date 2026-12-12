# Connectivity Versus Separation in Thin-Crack Segmentation

**A controlled study from topology losses to foundation features, with sealed zero-shot tests and a human-labelled false-bridge audit**

Charbel Kaddoum · Gina Cody School of Engineering and Computer Science, Concordia University, Montréal · COEN 6314 Applied Machine Learning, Fall 2026

This repository has the code behind the final report: data audit and splitting, training, prediction, frozen model selection, scoring, the sealed tests, the false-bridge audit, and the figure scripts. **No images, masks, model weights or probability maps are included** (see [Data](#data)).

---

## Abstract

A crack segmenter can score well on pixel overlap while cutting one long crack into fragments. A gap-filling step can repair those fragments, but it can also join cracks that should stay apart. We ask whether a connectivity-aware objective (soft-clDice) reduces broken crack paths *without* adding false bridges, compared with plain training and with morphological closing, on the DeepCrack benchmark.

We built a protocol around that question:
- an audited split that keeps scene groups apart (80,156 thumbnail checks and 3,002 geometric checks);
- every operating point fixed on validation at an equal false-positive rate;
- path-level continuity and separation sites, with tip-aware merge counting;
- a known-gap sanity test;
- paired group-bootstrap intervals.

Over seven rounds (more than 70 trained networks, about 25 GPU-hours), the answer to the original question is **mostly no**. Soft-clDice, closing, Skeleton Recall, hysteresis and learned endpoint linking all trade broken paths for merges. The proposal's three arms differ by less than one Dice point.

The large gains came from the representation:
- An ImageNet ResNet-34 U-Net gained +8.8 Dice and cut broken paths from 35.7 to 15.3.
- Frozen DINOv2 features added +2.7 Dice and +7.0 / +14.6 zero-shot tolerance-F1.

A selection rule frozen before training picked a 9-network ensemble with test-time BatchNorm re-estimation. Scored once on a sealed set of 369 iPhone pavement photos, it reached **73.3 tolerance-F1**, against 61.0 for the ResNet-34 U-Net. On 122 human-checked pairs of separate cracks, every model made at most one false bridge. The stronger models broke far fewer paths (28% vs 46% vs 83%).

## Results at a glance

| Model | DeepCrack test Dice | CRKWH100 tol-F1 | CrackLS315 tol-F1 | Broken paths (of 343) |
|---|---|---|---|---|
| Compact U-Net (proposal baseline, v2) | 74.3 ± 1.2 | 20.6 | 10.7 | 35.7 |
| + closing 7×7 at equal FP | 74.4 ± 1.3 | – | – | 27.0 |
| + soft-clDice (λ = 0.5) | 75.0 ± 0.4 | – | – | 31.0 |
| ResNet-34 U-Net (v3) | 83.0 ± 0.6 | 65.3 ± 2.3 | 40.1 ± 2.9 | 15.3 |
| + Skeleton Recall | 83.7 ± 0.6 | 64.7 | 38.1 | 5.3 |
| R34 + frozen DINOv2 (v7) | 85.8 ± 0.2 | 72.3 | 54.7 | 10.7 |
| **Final: 9-network mix + AdaBN** | **85.8** | **79.5** | **60.6** | 13 |

Sealed tests, each scored once with frozen models:

| Sealed set | ResNet-34 U-Net | v6 ensemble | Final model |
|---|---|---|---|
| Özgenel concrete (279 images) | 88.9 | 89.0 | – |
| LSU iPhone pavement (369 images) | 61.0 | 66.5 | **73.3** |

False-bridge audit on LSU (98 human-checked separate pairs): every model made 0–1 bridges. Broken share among detected paths: v2 models 75–83%, ResNet-34 46%, Skeleton Recall 34%, DINOv2 31%, final ensemble 28%.

---

## Repository structure

```
crack_v1/   data audit, split and first experiments
crack_v2/   proposal re-run: compact U-Net, closing, soft-clDice (3 seeds, equal-FP)
crack_v3/   everything from v3 on (pretrained encoders, v4-v7, sealed tests, bridges, report figures)
```

### `crack_v1/`: data audit and first experiments
- Integrity checks, filename-group quarantine and the independence audit (rotation-aware thumbnails and RANSAC verification).
- `split_manifest_seed42_audited.json`: the audited split (230 train / 50 validation / 237 test; 20 training images quarantined). Every later stage reads this file.
- First compact U-Net, closing, soft-clDice runs, the CrackForest extension, the CPU replication with classical baselines (Frangi, random forest) and the endpoint-linker controls.

### `crack_v2/`: the proposal's three arms
| File | Purpose |
|---|---|
| `train.py`, `run_training.py` | Compact U-Net training (baseline and soft-clDice λ ∈ {0.1, 0.2, 0.5}), seeds 42–44 |
| `predict.py` | Saves probability maps for validation / test |
| `select_operating_points.py` | Matches every method to the baseline validation FP rate (0.827%) and freezes the thresholds |
| `evaluate_test.py`, `evaluation.py` | One-shot test scoring: pixel, skeleton, component, merge and length metrics |
| `make_sites.py`, `sites.py`, `view_sites.py` | Continuity and separation sites |
| `sanity_gap.py` | Known-gap check of the metrics |
| `followup.py` | Paired bootstrap and follow-up analyses |

### `crack_v3/`: pretrained models and everything after
**Core (v3)**
| File | Purpose |
|---|---|
| `models.py`, `losses.py`, `data.py`, `common.py` | ResNet U-Net, Skeleton Recall, affinity head, crop sampler, shared paths |
| `train_v3.py` | Trains every pretrained model (later stages wrap it) |
| `run_v3.py` | v3 chain: R34, Skeleton Recall, affinity, external pretraining |
| `predict_v3.py` | 4-view probability maps |
| `select_v3.py` | Frozen equal-FP thresholds |
| `evaluate_v3_test.py`, `evaluation.py`, `sites.py` | DeepCrack test scoring |
| `prepare_external.py`, `evaluate_fresh.py` | Leakage screen and zero-shot scoring on CRKWH100 / CrackLS315 |
| `ev_*.py`, `make_qualitative.py` | Evidence analysis: paired tests, ERF, merge anatomy, width, error anatomy, galleries |

**Later rounds** (each has its own notebook and README)
| Stage | Files | What it adds |
|---|---|---|
| v4 | `run_v4.py`, `train_v4.py`, `score_v4.py`, `followup_v4.py`, `metrics_x.py`, `linker.py`, `v4_runs.ipynb` | Skeleton Recall seeds, thin target, CFD pretraining, tip-aware merges, linker |
| v5 | `train_v5.py`, `run_v5.py`, `score_v5.py`, `v5_runs.ipynb` | DG augmentation, EMA, ResNet-50, multi-scale TTA |
| v6 | `train_v6.py`, `run_v6.py`, `score_v6.py`, `select_final.py`, `prepare_sealed.py`, `score_sealed.py`, `v6_runs.ipynb` | Ensembles, hard sampling, sealed test 1 (Özgenel) |
| v7 | `models_v7.py`, `train_v7.py`, `run_v7.py`, `post_v7.py`, `preflight_v7.py`, `score_v7.py`, `select_v7.py`, `prepare_sealed_v7.py`, `score_sealed_v7.py`, `v7_runs.ipynb` | R34 + DINOv2, ConvNeXt-T, AdaBN, mixed ensembles, sealed test 2 (LSU + Özgenel rest) |
| Bridges | `make_bridge_sites.py`, `predict_v2_bridges.py`, `predict_missing_bridges.py`, `score_bridges.py`, `show_bridges.py`, `bridges_runs.ipynb` | Human-labelled false-bridge audit (122 pairs, 4 detection rules) |
| Report | `report_figs.py`, `report_figures.ipynb` | Exports curves, PR/ROC/calibration histograms, per-image scores and photo panels |

Frozen files kept with the code: threshold files, `frozen_final*.json` (chosen models, checkpoint SHA-256, thresholds), sealed index hashes and `bridge_sites_frozen.json` (SHA-256 prefix `10bc6b10`).

---

## Environment

- Windows 11, Python 3.13.9
- PyTorch 2.9.1 + CUDA 12.8 (`torch`, `torchvision`)
- NumPy, SciPy, scikit-image, Pillow, Matplotlib, pandas
- DINOv2 ViT-B/14 with registers, loaded through `torch.hub` (needs internet once)
- Hardware used: NVIDIA RTX 4060 Laptop GPU (8 GB), Intel i7-13620H, 16 GB RAM

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy scikit-image pillow matplotlib pandas jupyter
```

Seeds 42, 43 and 44 are used throughout (45 and 46 for the 5-seed ensemble).

## Data

**No dataset files are in this repository.** Download each set from its official source and accept its terms.

| Dataset | Source | Licence / terms | Role |
|---|---|---|---|
| DeepCrack (537 images) | https://github.com/yhlleo/DeepCrack | Non-commercial research and education only | Train / validation / test |
| CrackForest (CFD) | https://github.com/cuilimeng/CrackForest-dataset | Non-commercial research | Pretraining |
| CRACK500 | https://github.com/fyangneil/pavement-crack-detection | No explicit licence; academic use with citation | Pretraining |
| CRKWH100, CrackLS315 | https://github.com/qinnzou/DeepCrack (Zou et al., 2019) | No explicit licence; academic use with citation | Zero-shot, then development sets |
| Özgenel concrete crack segmentation | Mendeley Data (Özgenel, 2019) | CC BY 4.0 | Sealed test 1 |
| LSU iPhone pavement cracks | Zenodo record 22697998 | CC BY 4.0 | Sealed test 2 |

Set the `DATA` path at the top of each notebook to your DeepCrack folder. The preparation scripts recreate the exact external and sealed indexes from the original downloads, including the leakage screen against all 537 DeepCrack photos.

---

## Reproducing the paper

Each stage has a notebook that runs its chain. GPU steps are marked; scoring and figures run on CPU from saved maps.

1. **Split.** Use `crack_v1/split_manifest_seed42_audited.json` as is. The audit scripts in `crack_v1` rebuild it.
2. **v2, the proposal's arms** (GPU, about 1 h): `python crack_v2/run_training.py`, then `predict.py`, then `select_operating_points.py`. After that, run `evaluate_test.py` once.
3. **v3, the ResNet-34 U-Net** (GPU, about 4.5 h): `python crack_v3/run_v3.py`, then `predict_v3.py` and `select_v3.py`, then `evaluate_v3_test.py`. For transfer: `prepare_external.py`, then `evaluate_fresh.py`.
4. **v4–v5 ablations** (GPU, about 6 h + 5.3 h): run `v4_runs.ipynb`, then `v5_runs.ipynb`. Development scores land in `results_v4/` and `results_v5/`.
5. **v6, ensembles and sealed test 1** (GPU, about 4.5 h): run `v6_runs.ipynb`. `select_final.py` writes the frozen selection, and `score_sealed.py` refuses to run twice.
6. **v7, DINOv2 / ConvNeXt / AdaBN and sealed test 2** (GPU, about 4 h): run `v7_runs.ipynb`, then `select_v7.py`, then `score_sealed_v7.py` (one shot).
7. **False-bridge audit** (CPU; GPU only for the missing maps): run `bridges_runs.ipynb`. The order is propose, label, freeze, score, then show.
8. **Report figures** (CPU): run `report_figures.ipynb`. It writes `report_figs.zip`.

Evaluation rules used everywhere:
- Thresholds are matched on DeepCrack validation to a pixel FP rate of 0.827% and frozen before any test map is read.
- Transfer sets use the same thresholds (zero-shot).
- Paired comparisons resample filename groups 10,000 times.

## Citation

```bibtex
@techreport{kaddoum2026crackconnectivity,
  author      = {Kaddoum, Charbel},
  title       = {Connectivity Versus Separation in Thin-Crack Segmentation: A Controlled Study from
                 Topology Losses to Foundation Features, with Sealed Zero-Shot Tests and a
                 Human-Labelled False-Bridge Audit},
  institution = {Concordia University, COEN 6314 Applied Machine Learning},
  year        = {2026},
  url         = {https://github.com/Charbel-Kaddoum/crack-connectivity}
}
```

Please also cite the datasets you use (DeepCrack: Liu et al., *Neurocomputing* 2019; CRKWH100 / CrackLS315: Zou et al., *IEEE TIP* 2019; CFD: Shi et al., *IEEE T-ITS* 2016; CRACK500: Yang et al., *IEEE T-ITS* 2020; Özgenel 2019; LSU 2026). Cite the methods too: soft-clDice (Shit et al., CVPR 2021), Skeleton Recall (Kirchhoff et al., ECCV 2024), DINOv2 (Oquab et al., TMLR 2024).

## Acknowledgements

Thanks to the authors of the public datasets and of the open-source methods used here. An AI assistant helped draft code, analysis scripts and documentation. All experiments were run, labelled and checked by the author.
