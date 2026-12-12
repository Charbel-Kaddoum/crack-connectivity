# Multi-Source Pavement Crack Segmentation Dataset and Trained Models

## Overview

This dataset supports a study of pavement crack segmentation using ground-level and UAV imagery.

The public release contains 3,564 pavement images and 3,564 corresponding segmentation masks, for a total of 7,128 image and mask files.

The dataset includes images captured using GoPro, iPhone, and UAV platforms across multiple capture heights.

**Version:** 1.0.0  
**DOI:** https://doi.org/10.5281/zenodo.22697998

## Dataset Size

- Images: 3,564
- Masks: 3,564
- Image-mask pairs: 3,564
- Total image and mask files: 7,128

## Dataset Archives

### Ground-Level Data

- `01_ground_gopro.zip`
  - GoPro 3 ft
  - GoPro 5 ft

- `02_ground_iphone.zip`
  - iPhone 3 ft
  - iPhone 5 ft

### UAV Data

- `03_uav_low_3_10m.zip`
  - 3 m
  - 6 m
  - 10 m

- `04_uav_mid_15_30m.zip`
  - 15 m
  - 20 m
  - 25 m
  - 30 m

- `05_uav_high_35_100m.zip`
  - 35 m
  - 40 m
  - 45 m
  - 50 m
  - 75 m
  - 100 m

- `06_uav_other.zip`
  - mixed-height UAV imagery
  - Osmo UAV groups

## Trained Models

The release includes the validation-selected checkpoints used for final model evaluation:

- U-Net
- U-Net++
- DeepLabV3+
- SegFormer-style model

The checkpoint files are:

- `unet_best_by_val_dice.pt`
- `unetpp_best_by_val_dice.pt`
- `deeplabv3plus_best_by_val_dice.pt`
- `segformer_best_by_val_dice.pt`

## Data Splits

The `splits` directory contains the train, validation, and test split information used in the study.

The final dataset split contains:

- Training: 2,526 images
- Validation: 542 images
- Test: 496 images
- Total: 3,564 images

## File Integrity

SHA-256 checksums are provided in `SHA256SUMS.txt`.

## Authors

Chaudhry Abu Bakar Imran  
PhD Student  
Bert S. Turner Department of Construction Management  
College of Engineering  
Louisiana State University  
Baton Rouge, Louisiana, United States

Flavia-Ioana Patrascu  
Assistant Professor  
Bert S. Turner Department of Construction Management  
College of Engineering  
Louisiana State University  
Baton Rouge, Louisiana, United States

## Repository

Supporting information is available through the Patrascu FIRST Lab GitHub repository:

https://github.com/patrascu-flavia/Patrascu_First_Lab

## Citation

## Citation

If you use this dataset or the trained models, please cite the Zenodo record:

Imran, Chaudhry Abu Bakar, and Flavia-Ioana Patrascu. (2026).
*Multi-Source Pavement Crack Segmentation Dataset and Trained Deep Learning Models from Ground-Level and UAV Imagery*.
Zenodo. https://doi.org/10.5281/zenodo.22697998

DOI: 10.5281/zenodo.22697998

Please also cite the associated journal article when available.