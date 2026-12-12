# Crack segmentation in surface photographs
## Complete project handoff for another AI or researcher

**COEN 6314 · Applied Machine Learning · Concordia University · Fall 2026**  
**Record through December 4, 2026, Montreal time**  
**Project owner:** Charbel Kaddoum. **Primary dataset:** DeepCrack. **Optional second dataset:** CrackForest, abbreviated CFD. Numerical tables come from the project’s runs. Publication references at the end explain the methods.

### Read this first

The task is to give a computer a surface photograph and obtain a black-and-white tracing of its visible cracks. An annotator’s white pixels form the **reference mask**. The network predicts its own mask from the photo alone. During training, the reference tells the network where it made an error. During evaluation, it tells us how well a prediction worked. For a new photograph the model only needs the photograph.

The professor’s question was more specific than “can we detect cracks?” Suppose a dark crack becomes faint for three pixels and then becomes dark again. Missing the faint pixels splits a single crack into two pieces. Now imagine two separate cracks passing three pixels apart. Drawing a line across that gap creates a **false bridge**. A method that fills all small gaps could fix the first error and create the second. We asked whether a compact segmentation network could recover more genuine paths while keeping distinct traces separate and retaining comparable pixel performance.

**What actually happened.**

1. On the original DeepCrack test, ordinary U-Net traced 7 of 12 marked paths, ordinary U-Net with closing also traced 7, and the U-Net with the extra soft-clDice loss traced 8. Their mean crack Dice scores were 74.91%, 75.03% and 74.74%. The topology-trained network covered more centreline overall but fragmented more reference components. At both separation sites all three missed an endpoint. The original study answered the comparison and found a trade-off. It could not establish that the extra loss generally prevents false bridges.
2. Adding CrackForest training examples helped on CrackForest. The ordinary U-Net rose from **39.90% to 63.17% test Dice**, a **23.26 percentage-point paired gain** using unrounded scores. Its DeepCrack test Dice moved from **74.91% to 74.67%**. Learning the appearance of the second dataset had a large effect there and gave little evidence of an improvement on the first.
3. For the later DeepCrack-only work, **two U-Nets** meant two models trained on DeepCrack with *different losses*. Taking every pixel identified by either reached **76.78% test Dice**. This experiment used no CrackForest labels.
4. The strongest measured **DeepCrack test Dice** came from a multiscale spatial correction to the original U-Net, evaluated using four mirrored views. Dice rose from **74.91% to 78.12%**, or **3.21 percentage points**. Pooled crack precision reached **90.76%**, pooled crack recall **73.20%**, and total pixel accuracy **98.52%**. The result used the same 237 historical test photographs. Independent confirmation on new scenes is still open.
5. A model that marks every pixel as background scores **95.67% test accuracy** on these photographs and finds **zero cracks**. A goal of 95% crack Dice, 95% crack recall, or 95% marked-path recovery is much more demanding. None of those is demonstrated by the final spatial model. The choice of metric changes what “better” means.

### Where to find things

| If you want to know… | Read here | Evidence in the companion ZIP |
|---|---|---|
| Why the project exists, what was approved, ownership | §§1–2 | November progress report in folder 08 |
| Which photos were allowed, excluded or grouped | §§3–4, 8 | Audited manifests, reviews and image-level records in 01 and 03 |
| What the original model predicts and how it learns | §§5–6 | Architecture and losses in 04, original scorer and checkpoint in 02 |
| How to tell a recovered crack from a wrong join | §7 and §§9–13 | Fixed site coordinates, per-site outcomes and crop figures in 02, 04–07 |
| Whether mixed training or a second U-Net helped | §§9–12 | Matched schedules in 04, later controls in 05–07 |
| How to repeat the work or use a saved model | §§14–16 | Stage READMEs, notebooks, Python, weights, hashes and FILE_INDEX.csv |
| What is missing, what a new AI should do first | §§17–18 | Checkpoint fingerprints and the copyable handoff prompt |

The main text can be read on its own. Relative file links open after extracting the ZIP. Result tables in this document use **percent** for scores unless expressly shown on a **0–1** scale. “Points” means percentage points. For example, Dice 0.7491 is 74.91%. Detailed CSVs generally store fractions. A number printed as zero can have a very different interpretation when a method missed an endpoint.

## 1. Scope, approval, deadlines and contributions

The original objective was visible crack segmentation of surfaces such as asphalt and concrete. It did not require estimating physical width, depth, structural severity, or what happens behind an occluder. A picture without a spatial calibration does not establish physical dimensions. Human-drawn masks can also omit a faint branch or break under an object. Throughout this work the reference defines the scoring target.

The dated proposal records email approval by Prof. Morteza Rezanejad on **October 6, 2026**. It says to attach the email separately. The project records reviewed for this handoff include that statement, not the original email or its headers. For a formal submission requiring primary evidence, the student’s dated email is the relevant additional item. The proposal described a compact U-Net, a morphological-closing baseline, one extra connectivity-aware loss, crack overlap and false-bridge measurement, and an optional second dataset. An early plan mentioned approximately 240/60 development photos and initially 256 × 256 patches. The audited counts and native-resolution original runs below describe the implementation.

Instructor feedback on the proposal requested dataset use terms, dated approval evidence and removal of the separate title page. The original student proposal had a title page. A later single-page proposal records the project and approval. Feedback on preprocessing praised the integrity checks, group quarantine and aligned flips. It asked what filename groups imply about independence and how additional scene overlap would be checked before scoring. Sections 3, 4 and 8 document those answers.

| Course milestone, Montreal local time | Deliverable | Share of project score |
|---|---|---:|
| October 11, 2026 | Problem definition and proposal | 5% |
| November 1, 2026 | Data collection and preprocessing progress report, up to two pages | 15% |
| November 22, 2026 | Combined model development and qualitative insights, up to five pages | 15% + 15% |
| December 6, 2026 | Final paper, at least eight IEEE two-column pages excluding references, with supporting code and reproduction details | 35% |
| December 6, 2026 | Individual recorded presentation, 10 minutes | 15% |

The specification gives 11:59 p.m. Montreal local time for the milestones. The November five-page progress report and the later beginner’s learning guide are historical documents. A Moodle submission receipt, finished December IEEE paper and presentation were not available for this handoff. Course requirements are included for continuity, not as evidence of submission.

The dataset authors supplied the photographs and annotations. The student ran the original notebook diagnostics, model training and dataset-extension workflow on the RTX 4060 and shared the logs. ChatGPT helped with code, analysis, figures and drafting. The CFD split record explicitly credits assistant visual review of flagged pairs. The later exploratory work includes CPU training and re-scoring with retained source and weights. These are distinct from the student’s original GPU measurements. The source publications supplied ideas. All performance numbers below are measurements from this project.

## 2. Vocabulary that changes how to read the results

| Term | Meaning for this project |
|---|---|
| DeepCrack | The professor-provided primary dataset associated with Liu et al. The paper also names an architecture “DeepCrack.” Our baseline was our compact U-Net. |
| CrackForest / CFD | A second road-crack dataset selected for the extension. It **does** supply masks for 118 images, as MATLAB annotations. |
| Sample, pair, group | A sample is a photo and its mask. A group contains related or potentially related photos held in the same split. It can include several cropped or rotated views. |
| Train, validation, test | Training masks change network weights. Validation chooses checkpoints, settings or future experiments. Test estimates performance after settings have been fixed. Reopening a past test set changes how confidently later experiments can generalize. |
| Pixel logit, sigmoid, mask | A logit is one unrestricted number for a pixel. Sigmoid maps it into the 0–1 range. Thresholding those scores gives a binary mask. A score of 0.70 is the model’s score cutoff, not proof that exactly 70% of such pixels are cracks. |
| Mixed U-Net | **One network** fine-tuned on labeled images from **both DeepCrack and CFD**. Batches contained one dataset at a time. |
| Two original U-Nets / union | **Two networks**, each trained only on **DeepCrack**. At each pixel, output white if either binary prediction is white. |
| Four-view prediction | **One model** sees the same photo unchanged, mirrored horizontally, mirrored vertically and mirrored both ways. Undo the flips, average the probabilities, then threshold once. |
| Closing | Fixed image processing on a completed binary prediction. It expands and then contracts the white regions with a small kernel. It adds no learned parameters. |
| Soft Dice, soft-clDice, hard clDice | Soft Dice rewards area overlap during training. Soft-clDice rewards overlap of approximate centrelines during training. Hard clDice is computed afterward on binary prediction and reference skeletons. |
| Reference component / skeleton | A component is a connected region of white pixels. A skeleton thins a region to its approximate centreline for analysis. |
| Advance criterion | A rule written before a comparison for deciding whether a candidate warrants further study. A later exploratory result, an advance criterion and a course requirement are different things. |

## 3. DeepCrack acquisition, inventory and preprocessing

The published folders are `train_img`, `train_lab`, `test_img`, `test_lab`. JPEG photos were matched to PNG masks by stem. For example, `train_img/11111.jpg` maps to `train_lab/11111.png`. The complete initial audit covered **537** labelled pairs. All 300 published training photos were 544 × 384 pixels (width × height). Of the 237 published test photos, 190 were 544 × 384 and 47 were 384 × 544. The masks were single-channel, mode `L`, with values 0 and 255. The image and mask of each pair were readable and matched in dimensions. The initial exact decoded-pixel check found no exact duplicates. Subsequent scene checks still found renamed views of the same scenes.

The project recorded DeepCrack’s use terms on **November 16, 2026**. Its authors describe the dataset as available for non-commercial research and education. They identify ownership of part of the photos and all the manually labeled maps. Photos can have third-party provenance, as the watermarked examples show. The CFD repository restricts its dataset to non-commercial research. Its terms were recorded on **November 20, 2026**, with the download pinned to an exact repository revision. Obtain the complete raw datasets from the authors or the student’s authorized project copy. [DeepCrack repository](https://github.com/yhlleo/DeepCrack) · [Pinned CFD repository](https://github.com/cuilimeng/CrackForest-dataset/tree/ed57c2d96754e6c7d105805cd29aeeb3a799f267)

Each color image became RGB float32 in `[0,1]` by dividing by 255. Binary masks became one-channel float32 with 0 for background and 1 for crack. Native resolution preserves one-pixel structures. No filling or smoothing of the DeepCrack reference masks was performed. During original training, horizontal and vertical flips were chosen independently with probability 0.5 and applied identically to image and mask. For validation and test, inference used deterministic preprocessing. One-image test scoring accommodates the portrait images. The four-view research condition is an explicit later inference rule.

The first checked loader batch contained four images shaped `(4,3,384,544)` and masks `(4,1,384,544)`. The 4.41% crack share was for that individual batch. Visual overlays confirmed lateral and vertical flips left the reference tracing aligned. A separate four-image overfit batch contained 3.23% crack pixels. These numbers are not the foreground fraction of the training split.

## 4. Independence audit and the final DeepCrack manifest

**First screen, names and exact content.** Strip the extension and remove one final hyphen followed by digits via the equivalent of `re.sub(r"-\d+$", "", stem)`. Thus `11187-6` and `11187` share a group. The filenames suggested 85 families with repeated base names. Three families crossed the original training/test boundary. Visual review supported overlap for `11142` (one training image) and `11289` (ten training images). One `IMG_6536` training image was excluded as a suspected shared source. Quarantine excluded those records from training and retained the original files. Complete filename families were kept together when splitting the eligible development pool with seed 42.

This provisional split contained 238 training images/83 groups, 50 validation images/15 groups, the original 237 test images/60 groups, and 12 excluded training images. The provisional training masks contained 2.804% foreground, ranging from 0.262% to 19.935% per photo. Validation contained 3.471%, ranging from 0.692% to 7.617%. Neither set had empty masks. Those provisional training statistics explain some values in the early preprocessing report. [Early statistics](01_deepcrack_data/preprocessing_summary.json)

**Second screen, image content.** Rotation-aware thumbnails compared every pair of images across the three provisional splits. The three comparisons were 238 × 50 = 11,900, 238 × 237 = 56,406 and 50 × 237 = 11,850, for **80,156** comparisons. The five highest-ranked candidates from each comparison produced a 15-pair review sheet. A high score was a prompt to inspect, not an automatic reason to delete. A nearly identical train/test pair under unrelated names scored 0.9979. A separate train/test pair had the same distinctive crack, watermark and surrounding texture under a change of orientation.

Local visual features were found in all 238/50/237 images. Retrieval shortlisted 826 training–validation, 1,348 training–test and 827 validation–test pairs, or **3,001 unique pairs**. Both known overlap controls were retrieved. Adding an explicitly uncertain pair gave **3,002** geometric checks. In the retained verification run, `11158.jpg` vs `11216.jpg` had 188 geometric inliers among 190 distinctive matches, with 80.2% and 80.3% coverage. `11187-6.jpg` vs `11236-6.jpg` had 254/254 with 84.9% in each. An earlier illustration used different feature settings and displayed 245/250 and 666/668 respectively. Both checks support the same quarantine decision.

The uncertain validation/test pair `11152.jpg` vs `11240-9.jpg` had 0/3 geometric inliers. Of 25 flagged pairs beyond the two known controls, 22 were covered by the two newly quarantined training families. The three remaining pairs were reviewed: `11152.jpg` vs `11194.jpg` had 22/26 inliers concentrated in a tiny area (about 0.5%/0.4%, consistent with shared watermark detail); `11148.jpg` vs `11189-1.jpg` and `11181.jpg` vs `11197-3.jpg` lacked convincing common scene structure. They were retained. Differences in these decisions are preserved in the CSVs. [Geometric checks](01_deepcrack_data/scene_overlap_geometric_results.csv) · [Final three decisions](01_deepcrack_data/scene_overlap_final_review.csv)

The final audit quarantined training group `11158` (one image) and training group `11187` (seven photos, including the unsuffixed original and suffixes 1–6). It removed eight images from the provisional training set. It preserved all 237 published test pairs. Filename groups help protect against overlapping augmentation, crops or viewpoints. Two different names can show the same scene, and a common group name does not establish camera, owner, date, or physical location. Severe crops or images without stable landmarks can evade both screens. In particular, 20 of the 50 validation photos belong to the single family `7Q3A9060`.

| Final audited DeepCrack partition | Images | Filename groups | White foreground pixels / all pixels | Percent foreground |
|---|---:|---:|---:|---:|
| Training | 230 | 81 | 1,359,444 / 48,046,080 | 2.8295% |
| Validation | 50 | 15 | 362,566 / 10,444,800 | 3.4713% |
| Published test | 237 | 60 | 2,142,263 / 49,508,352 | 4.3271% |
| Quarantined original training pairs | 20 | 5 | Excluded from fitting and scoring | — |

The authoritative split contains the exact path, mask path and group for each record, the seed and exclusion reasons. Total including quarantine is still 537. DeepCrack validation records legitimately use paths beginning `train_img/`. Using the published parent directory to infer training membership would silently put validation images into training. [Audited DeepCrack manifest](01_deepcrack_data/split_manifest_seed42_audited.json)

## 5. Starting the original model on the laptop

The student used Windows, an Intel i7-13620H, 16 GB of system RAM and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GiB of GPU memory. The notebook kernel reported Python 3.13.9 at `C:\Users\Admin\anaconda3\python.exe`. PyTorch 2.9.1+cu128 reported CUDA build 12.8 and `torch.cuda.is_available() == True`. NVIDIA’s driver 591.44 advertised a supported CUDA version of 13.1. These fields describe different software layers. A test convolution and backward pass produced `(1,8,384,544)` with a gradient on `cuda:0`. The 8-channel output came from a hardware diagnostic. The actual trained model began with **16 channels** and produced **one** output channel.

Creating a new Jupyter notebook or project folder did not copy the data, change the splits or start training. The early notebook first failed to import `torch`, then the GPU test succeeded in the specified interpreter. A later cell failed to import `cv2`. Other errors arose after kernel restarts because `confirmed_pairs` or `audited_path` existed only in the previous Python session, or because the audited JSON had not yet been saved. Opening the intended environment, restoring prerequisite definitions in order, and loading the actual saved audited manifest resolved the workflow. The final checks printed 230 training, 50 validation, 237 test and 20 excluded. Batch size four gave **58 training batches per epoch** and **13 validation batches**, compared with 60 and 13 before the second quarantine. Printing batches constructs the loader. A parameter update occurs only when the training loop calls `optimizer.step()`.

### How the compact U-Net turns a picture into a mask

The encoder builds features that respond to increasingly large patterns. A learned 3 × 3 convolution slides a small set of numbers across the image and measures local patterns. ReLU is the simple function `max(0, x)` applied to the result. Max pooling by two shrinks the spatial grid so later features see a larger part of the original image. The decoder enlarges the grid again. At each scale, a **skip connection** concatenates the high-resolution encoder features with decoder features so a narrow crack can be placed precisely.

| Stage for one 384 × 544 photo | Operations | Output tensor, channels × height × width |
|---|---|---|
| Input, then encoder 1 | Two 3 × 3 padded convolutions with ReLU | 16 × 384 × 544 |
| Encoder 2 | 2 × 2 max pool, two 3 × 3 convolutions with ReLU | 32 × 192 × 272 |
| Centre | Pool again, two 3 × 3 convolutions with ReLU | 64 × 96 × 136 |
| Decoder 2 | Learned 2 × 2 transposed convolution to 32, concatenate encoder 2, two 3 × 3 convolutions | 32 × 192 × 272 |
| Decoder 1 | Learned 2 × 2 transposed convolution to 16, concatenate encoder 1, two 3 × 3 convolutions | 16 × 384 × 544 |
| Output | A 1 × 1 convolution gives one logit per location | 1 × 384 × 544 |

There are **117,041 trainable parameters**. The original compact model has neither batch normalization nor a pretrained encoder. Sigmoid converts the output logit `z` into `1/(1 + exp(-z))`. For an individual pixel, logit 0 yields 0.50. A threshold of 0.70 yields a white pixel when the score is at least 0.70. During fitting, gradual probability changes carry learning information even while a pixel stays below the eventual cutoff. The compact architecture in the saved test scorer and the later `CompactUNet` class agree. [Recovered network and objectives](04_mixed_extension/CFD_Train_Controlled_Extension.py) · [Original scorer](02_original_models/score_deepcrack_test.py)

### What “measure the error” actually meant

For a known training photo, consider two pixels. The human mask marks the first as crack and the second as background. If the network gives them probabilities 0.20 and 0.90, it is wrong in both directions. Binary cross-entropy assigns each a large penalty. Moving the scores toward 1 for the crack and toward 0 for the background lowers it. For a crack pixel the contribution is `−log(p)` and for a background pixel `−log(1−p)`. `binary_cross_entropy_with_logits` performs this stably from logits. Do not feed it already-sigmoided inputs. The accompanying soft Dice term compares the two whole masks so a sparse crack also contributes as an object.

```text
p = sigmoid(logits)
soft_Dice(image) = (2 × sum(p × target) + eps) / (sum(p) + sum(target) + eps)
baseline loss = mean pixel BCE + mean over images of (1 − soft_Dice)
soft-clDice training loss = baseline loss + 0.2 × mean soft-centreline loss
eps = 0.000001
```

For the centreline penalty the code uses differentiable pooling to approximate erosion, opening and skeletonization, with 10 thinning iterations. One term asks what fraction of the predicted soft centreline is inside the reference crack. The other asks how much of the reference soft centreline the model covers. Their harmonic mean rewards recovering both. Taking one minus that value gives a loss. This term is **added to BCE plus soft Dice**. The same U-Net architecture is used in both trained arms. Gradients propagate through the loss back to the convolution weights. Adam uses those gradients to update the numbers. Loss magnitudes for different objectives include different terms, so the larger numerical loss of one model does not alone rank its predictions.

The third original arm, morphological closing, takes the ordinary model’s thresholded output, dilates the white region, then erodes it with the same kernel. OpenCV’s 3 × 3 ellipse is a cross-shaped neighbourhood on this pixel grid. Closing can fill a small hole, close a narrow break or thicken a local boundary. It may also connect two distinct traces. It does not learn from additional data.

### Sanity checks before full training

* On the four fixed training photos `11111`, `11113`, `11114` and `11115`, the model could eventually memorize the tiny batch. At updates 0, 10, 20, 30, 40 and 50, loss fell from 1.5714 through 1.4902, 1.1772, 1.0283 and 0.9116 to 0.7149 while hard Dice at 0.50 stayed zero. At update 50 the mean crack probability was 0.277 on annotated cracks and 0.009 on background. A 0.30 threshold already yielded 0.603 Dice, whereas a 0.50 threshold still yielded zero. The network had begun distinguishing the two classes before its scores crossed 0.50.
* At updates 75, 100 and 150, hard Dice at 0.50 reached 0.786, 0.830 and 0.859. At update 150, soft Dice was 0.848, the mean probabilities on cracks/background were 0.858/0.005, and the model labeled 3.30% of pixels as cracks at 0.50. The result justified proceeding to normal training. Memorizing four previously seen images gives no estimate of test performance.
* A synthetic line returned soft-centreline loss 0.0000 when perfect and 0.1628 after seven central pixels were removed. This checked that the implemented penalty responds to a known break. It did not establish what training would do on real surfaces. [All four-image and synthetic-line diagnostics](02_original_models/sanity_checks.csv)

## 6. Original DeepCrack training and validation

Both training runs used the audited 230 images, seed 42, batch size 4, Adam with initial learning rate 0.001, 30 epochs and validation each epoch. That is 1,740 training batches per model. Images in the incomplete last batch still contributed. The user’s GPU log showed about 5.4 seconds per epoch for the ordinary model and 6.5 for soft-clDice, approximately 2 min 44 s and 3 min 15 s total. The longer runtime is consistent with computing skeletons during training.

* Ordinary run: `baseline_20261116_113522_394469`. Epoch 1 validation Dice at 0.50 was 0.000, epoch 2 reached 0.695, epoch 19 reached 0.776 and the selected epoch 29 stored **0.7878005505**. Epoch 30 scored 0.784 at displayed precision.
* Soft-clDice run: `soft_cldice_20261116_114647_566803`. Epoch 1 scored 0.575, epoch 10 scored 0.721, epoch 24 scored 0.765 and epoch 29 scored **0.7848**. Epoch 30 dropped to 0.759. Both methods used the best validation checkpoint, rather than automatically the last epoch.
* `02_original_models/baseline_history_from_console.csv` faithfully transcribes the rounded 30-line user log. `soft_cldice_history.csv` is the machine-saved history. The original authoring notebook for the two 30-epoch runs was unavailable. The architecture, loss code, original ordinary weights, run IDs, checkpoint metadata and subsequent scoring code survive. The new `reconstructed_train.py` uses these records for a repeatable reference implementation. Its fixed learning rate, float32 and explicit single-process loader are reconstruction choices. The original notebook’s complete schedule, random-stream order and training arithmetic cannot be inferred from the printed histories. [Original baseline history](02_original_models/baseline_history_from_console.csv) · [Original soft-clDice history](02_original_models/soft_cldice_history.csv)

**Threshold sweep on the 50 validation images.** The checkpoint was already chosen. A sweep changed the cutoff used to turn its scores into a mask. Values below are percentages.

| Threshold | Ordinary Dice | Ordinary IoU | Ordinary precision | Ordinary recall | Soft-clDice model Dice |
| --- | --- | --- | --- | --- | --- |
| 0.30 | 78.28 | 65.17 | 73.42 | 87.06 | 78.07 |
| 0.40 | 78.57 | 65.56 | 74.40 | 86.37 | 78.30 |
| 0.50 | 78.78 | 65.86 | 75.30 | 85.68 | 78.48 |
| 0.60 | 78.94 | 66.08 | 76.17 | 84.93 | 78.61 |
| 0.70 | 79.12 | 66.35 | 77.20 | 84.06 | 78.67 |

Increasing the threshold removed many low-confidence detections. Baseline precision rose and recall fell. Mean crack Dice rose over this tested range, with 0.70 best among the five tested values for both models. No claim is made that 0.70 is a universal mathematical optimum. At 0.70 the original ordinary validation Dice was **79.12%**. The test result at that threshold was **74.91%**.

| DeepCrack validation at 0.70 | Dice | IoU | Precision | Recall | Centreline precision | Centreline recall | clDice |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary U-Net | 79.12 | 66.35 | 77.20 | 84.06 | 83.43 | 87.06 | 83.96 |
| Ordinary + 3 × 3 closing | 79.12 | 66.35 | 77.01 | 84.27 | 84.11 | 87.25 | 84.46 |
| Ordinary + 5 × 5 closing | 79.11 | 66.33 | 76.58 | 84.71 | — | — | — |
| Soft-clDice U-Net | 78.67 | 66.28 | 79.85 | 81.58 | 84.84 | 85.32 | 82.81 |

Closing with 3 × 3 preserved more precision than 5 × 5 while slightly increasing centreline agreement over the raw baseline. The project fixed 0.70 and the 3 × 3 ellipse for test scoring. In illustrative 65 × 65 validation windows, `7Q3A9060-14.jpg` highlighted 55 correct additions in the selected window, and `7Q3A9060-16.jpg` highlighted 63 incorrect additions in its window. Gray marks the original prediction, green newly added annotated crack, red newly added background. Those illustrative windows come from one filename family. Red added pixels are pixel-level false positives. A false *bridge* requires that they make an incorrect connection. [Two closing examples](08_figures_and_records/validation_closing_examples.png)

## 7. How a run was scored, and what the first test established

Let TP count annotated crack pixels predicted as crack, FP background pixels predicted as crack, FN annotated crack pixels missed, and TN background pixels predicted as background. A binary prediction and reference suffice for a confusion matrix and all fixed-threshold area metrics.

| Measure | Calculation | Question |
|---|---|---|
| Pixel accuracy | (TP + TN) / total | What fraction of all pixels, including pavement, were labeled correctly? |
| Crack precision | TP / (TP + FP) | When the model paints white, how often is that pixel annotated crack? |
| Crack recall | TP / (TP + FN) | How much of the annotated crack did it recover? |
| Crack Dice or F1 | 2TP / (2TP + FP + FN) | How well do the two foreground tracings overlap? |
| Crack IoU | TP / (TP + FP + FN) | How much of the union of predicted and reference foreground overlaps? |
| Hard clDice | Harmonic mean of predicted-centreline precision and reference-centreline recall | Does each tracing run through the other tracing’s foreground? |
| Missed reference component | A connected reference region touching zero predicted regions | Was a whole annotated piece missed? |
| Fragmented reference component | A reference region touched by at least two separate predicted regions | Was one reference region covered by disconnected pieces? |

The original report averaged the per-photo scores equally (**macro over photos**). Later ROC curves, confusion counts and reported final accuracy/precision/recall pool pixels across photos (**micro**). Report the aggregation with the number. The mean of per-image Dice values is not generally the Dice of the pooled confusion matrix or the harmonic mean of separately averaged precision and recall. The historical scorer set an undefined ratio to 0. All 237 DeepCrack test references contained foreground. False-bridge assessment additionally keeps missing endpoints distinct from successful separation.

The original test used 12 reference-selected continuity sites from 12 different groups and two separation sites. A continuity site has two anchors on the same reference path. A separation site has anchors on two different full-image reference components. Each has a fixed crop and two disks of radius three native pixels. A candidate reaches an anchor if its mask touches the disk. The score checks an **8-connected** predicted path within the crop, allowing side or diagonal neighbours. Two detected anchors on one predicted component give “continuous” at a continuity site or “false bridge” at a separation site. Two detected anchors on different predicted components give “broken” or “correctly separate”. If either disk is missed, record “endpoint missed”. The two separation checks are on `11125-1` and `11240-10`. Their coordinates and all 12 continuity cases are preserved. [Reference coordinates](02_original_models/reference_scoring_sites.csv) · [Per-site decisions](02_original_models/test_results/scored_sites.csv)

**Original published DeepCrack test, 237 photos, 992 reference components.** Pixel and centreline scores in this table are image averages expressed as percentages. Missed and fragmented are raw counts of reference components.

| Method | Dice | IoU | Precision | Recall | CL precision | CL recall | clDice | Missed | Fragmented |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 74.91 | 62.67 | 84.68 | 73.08 | 86.30 | 77.06 | 78.27 | 125 | 288 |
| Closing 3x3 | 75.03 | 62.82 | 84.51 | 73.42 | 86.29 | 77.45 | 78.52 | 125 | 260 |
| Soft-clDice | 74.74 | 62.88 | 87.28 | 71.51 | 88.86 | 77.67 | 79.63 | 152 | 341 |

Ordinary closing reduced fragmentation from 288 to 260 and increased Dice by about 0.12 points. It changed none of the 12 marked path classifications: ordinary and closed ordinary each had 7 continuous, 3 broken and 2 missed. Original soft-clDice had 8 continuous, 2 broken and 2 missed. It achieved higher test centreline Dice and higher precision, yet missed 152 components and fragmented 341. All three missed at least one endpoint in each of the two separation cases. You can report zero observed false bridges at those sites and **zero demonstrated correct separations** for these three models. The combination of pixel, component, and endpoint results is the answer to the initial research question. [Original test summary](02_original_models/test_results/summary.csv)

## 8. CrackForest acquisition, annotation conversion and splitting

The extension was created in `C:\Users\Admin\Desktop\Applied ML\Project\Dataset Extension`. Acquisition used CFD commit `ed57c2d96754e6c7d105805cd29aeeb3a799f267`, an approximately 10.15 MB download. The local dated source audit was `audits\20261120T154603_906574Z`. The acquisition notebook archives the README and records the source, revision and use terms. The prepared pool was written to `prepared\cfd_labels24_v1`. [Acquisition notebook](03_crackforest_data/01_CrackForest_Setup_and_Audit.ipynb) · [Mask preparation code](03_crackforest_data/CFD_Cell_5_Prepare_Masks.py)

CFD had **155 JPEG images**, **118 MATLAB mask files**, 118 filename-matched readable pairs and 37 unlabelled images. Every labelled pair was 480 × 320. There were no orphan masks or integrity failures. Checking all 118 original labelled images found zero exact image duplicates within CFD and zero exact matches against all 537 DeepCrack images. The actual annotation matrix is stored in `groundTruth.Segmentation`. There were 96 matrices with classes {1,2}, 17 with {1,2,3} and five with {1,2,3,4}. Binarizing with “all nonzero pixels are cracks” would have marked ordinary background as crack because class 1 is nonzero.

The notebook rendered original colors and label-2 overlays for `001`, `042`, `084`, `093`, `097` and `118`. In the multi-label examples, class 3 fills areas enclosed by crack lines and class 4 includes additional fine crack markings. The adopted project policy maps **2 and 4 to foreground 255, 1 and 3 to background 0**. It preserves **1,352** class-4 pixels. The mask overlay on `042` was displaced relative to the photographed crack and was quarantined. The team did not guess a correction. This yielded **117 eligible binary masks**, with **1.625% foreground** across the pool and about **1.69%** in the eventual training split. Source photos and `.mat` files remained available in their original form. The conversion code cites Augustauskas and Lipnickas for the label discussion and states the actual project-specific binary rule.

CFD numbers such as `001` do not establish independent scenes. The code geometrically checked **all 6,786 within-CFD pairs**. Between 117 CFD and 537 DeepCrack images it compared **62,829** thumbnail pairs and geometrically checked **6,246** shortlisted pairs. This gave **13,032** geometric comparisons in all. The screen included rotations and left–right mirroring, candidate retrieval in both directions, SIFT features (600, contrast threshold 0.02, longest side at most 768), a 0.75 ratio test, FLANN (4 trees, 64 checks), and geometric RANSAC (3 pixels, 3,000 iterations, confidence 0.995). A flag required at least 10 inliers, or six and at least 50% inliers. The stronger candidate flag required at least 20, at least 50% inliers and at least 5% coverage in each image. Decisions used crack layout and surrounding surface detail, rather than a feature count alone. [Audit settings](03_crackforest_data/scene_audit/audit_config.json)

There were **51 flags**, 17 within CFD and 34 across the two datasets. The assistant reviewed the first 48 rendered pairs, verified the other three from hash-matched originals, and reviewed checkerboard warps for weak cases. **Thirteen within-CFD links were confirmed**. Four within-CFD and all 34 cross-dataset flags lacked convincing evidence. This was one visual review. Remaining tiny overlaps, severe viewpoint changes and different images of the same physical site are still possible. The early `review_decisions.csv` is part of the audit output. `scene_overlap_review_completed.csv` records the completed decisions used for splitting. [Completed review](03_crackforest_data/split/scene_overlap_review_completed.csv)

The confirmed links form 105 connected groups: 94 single photos, ten pairs and one triple. Multi-image groups contained `001/095`, `004/008`, `012/013`, `016/028`, `034/102`, `038/103`, `064/067/115`, `066/114`, `073/109`, `075/077` and `084/085`. The script sorts groups by the SHA-256 digest of the seed and group name joined by a colon. The first 21 groups go to test, the next 21 to validation and the remaining 63 to training. Membership used neither masks nor model performance. The resulting split had **68 training images/63 groups, 26 validation/21 and 23 test/21**. Group-based 60/20/20 does not force identical image percentages. One misaligned labelled pair and 37 unlabelled photos are outside the 117. [Audited CFD split](03_crackforest_data/split/split_manifest_cfd_seed42_audited.json)

## 9. Matched extension comparing more DeepCrack training with added CFD

This experiment asked whether CFD contributed useful examples beyond simply training for longer. It started from the selected epoch-29 ordinary and soft-clDice checkpoints. Each parent was fine-tuned in two ways: additional DeepCrack only, or DeepCrack plus CFD. All four conditions reset Adam (learning rate 0.0001, betas 0.9/0.999, epsilon 1e-8, no weight decay) and used the same architecture and parent-specific loss. Every condition completed **20 rounds × 58 successful updates = 1,160 updates**, four photos per batch, **4,640 sample exposures**. Exposure counts can include repeated photos.

The mixed schedule used 895 DeepCrack batches (3,580 exposures) and 265 CFD batches (1,060 exposures), approximately the CFD share of the combined 298-image training pool. The control used 1,160 DeepCrack batches. A batch had a single native resolution. On steps that stayed DeepCrack, mixed and control saw the same DeepCrack samples and flips. On the other steps, CFD took the place of a DeepCrack batch. Seeds 42, 43, 44 and 45 controlled the DeepCrack order, CFD batch positions, CFD order and flip schedule respectively. The GPU implementation used float16 automatic mixed precision for convolutions, gradient scaling, and float32 loss reductions and validation. Equal steps and sample counts do not equalize pixel counts or runtime because the domains have different resolutions.

The selection score was the unweighted average of the two *dataset* validation means at 0.70. DeepCrack and CFD each received half the weight despite different image counts. Round 0 (the parent) was eligible. The earliest equal score won. The code saved a best checkpoint, a last/resume state, per-round history, a sample schedule and configuration/weight fingerprints. The selected round-19 mixed ordinary model represents **1,102 updates**, even though the run completed all 1,160. The validation code logged zero test images loaded or predicted during selection. [Matched configuration](04_mixed_extension/training/config.json) · [Ordered schedule](04_mixed_extension/training/schedule.json) · [Selected weights and scores](04_mixed_extension/training/validation_summary.csv)

| Condition | Selected round | Completed updates | DeepCrack val Dice | CFD val Dice | Equal-domain mean |
| --- | --- | --- | --- | --- | --- |
| Original ordinary | 0 | 0 | 79.12 | 35.51 | 57.31 |
| Original soft-clDice | 0 | 0 | 78.67 | 12.71 | 45.69 |
| Ordinary DC control | 0 | 1160 | 79.12 | 35.51 | 57.31 |
| Mixed ordinary | 19 | 1160 | 78.43 | 64.28 | 71.35 |
| Soft-clDice DC control | 18 | 1160 | 77.63 | 20.75 | 49.19 |
| Mixed soft-clDice | 19 | 1160 | 76.64 | 58.16 | 67.40 |

**Validation at the fixed threshold for every reported configuration.** “Original” means the epoch-29 parent. “DC control” is the matched additional-training condition using only DeepCrack. “Mixed” uses both datasets. “Closing” applies to the corresponding ordinary U-Net’s binary output. The duplicate baseline control rows are intentional: its parent was selected at round 0. Scores are percent, missed/fragmented are counts. Newer pilot CPU reruns can differ slightly from these GPU records.

| Dataset | Method | Dice | IoU | Precision | Recall | clDice | Missed | Fragmented |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepCrack | Original ordinary | 79.12 | 66.35 | 77.20 | 84.06 | 83.96 | 38 | 45 |
| DeepCrack | Original ordinary + closing | 79.12 | 66.35 | 77.01 | 84.27 | 84.46 | 38 | 41 |
| DeepCrack | Original soft-clDice | 78.67 | 66.28 | 79.85 | 81.58 | 82.81 | 53 | 58 |
| DeepCrack | Ordinary DC control | 79.12 | 66.35 | 77.20 | 84.06 | 83.96 | 38 | 45 |
| DeepCrack | Ordinary DC control + closing | 79.12 | 66.35 | 77.01 | 84.27 | 84.46 | 38 | 41 |
| DeepCrack | Mixed ordinary | 78.43 | 65.38 | 77.48 | 83.61 | 80.96 | 31 | 52 |
| DeepCrack | Mixed ordinary + closing | 78.45 | 65.40 | 77.34 | 83.78 | 81.27 | 31 | 50 |
| DeepCrack | Soft-clDice DC control | 77.63 | 64.84 | 79.05 | 81.02 | 81.22 | 55 | 50 |
| DeepCrack | Mixed soft-clDice | 76.64 | 63.31 | 74.96 | 83.23 | 77.74 | 36 | 60 |
| CFD | Original ordinary | 35.51 | 23.70 | 76.50 | 26.67 | 42.99 | 29 | 31 |
| CFD | Original ordinary + closing | 35.62 | 23.79 | 76.45 | 26.79 | 43.17 | 29 | 31 |
| CFD | Original soft-clDice | 12.71 | 8.22 | 63.61 | 8.79 | 15.64 | 48 | 19 |
| CFD | Ordinary DC control | 35.51 | 23.70 | 76.50 | 26.67 | 42.99 | 29 | 31 |
| CFD | Ordinary DC control + closing | 35.62 | 23.79 | 76.45 | 26.79 | 43.17 | 29 | 31 |
| CFD | Mixed ordinary | 64.28 | 48.05 | 70.55 | 62.08 | 76.48 | 24 | 26 |
| CFD | Mixed ordinary + closing | 64.44 | 48.23 | 70.49 | 62.42 | 76.79 | 24 | 25 |
| CFD | Soft-clDice DC control | 20.75 | 13.63 | 76.81 | 14.72 | 25.91 | 39 | 23 |
| CFD | Mixed soft-clDice | 58.16 | 41.85 | 70.97 | 52.24 | 69.47 | 25 | 37 |

**Test at the fixed threshold for those same configurations.** The course project had already evaluated DeepCrack’s 237 images. CFD’s 23 images in 21 groups were a newly held-out set at this stage. There were 992 reference components on DeepCrack and 47 on CFD. Each image has equal weight in its dataset’s percentage scores.

| Dataset | Method | Dice | IoU | Precision | Recall | clDice | Missed | Fragmented |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepCrack | Original ordinary | 74.91 | 62.67 | 84.68 | 73.08 | 78.27 | 125 | 288 |
| DeepCrack | Original ordinary + closing | 75.03 | 62.82 | 84.51 | 73.42 | 78.52 | 125 | 260 |
| DeepCrack | Original soft-clDice | 74.74 | 62.88 | 87.28 | 71.51 | 79.63 | 152 | 341 |
| DeepCrack | Ordinary DC control | 74.91 | 62.67 | 84.68 | 73.08 | 78.27 | 125 | 288 |
| DeepCrack | Ordinary DC control + closing | 75.03 | 62.82 | 84.51 | 73.42 | 78.52 | 125 | 260 |
| DeepCrack | Mixed ordinary | 74.67 | 62.89 | 86.05 | 72.35 | 78.87 | 114 | 287 |
| DeepCrack | Mixed ordinary + closing | 74.78 | 63.03 | 85.92 | 72.63 | 79.00 | 114 | 266 |
| DeepCrack | Soft-clDice DC control | 74.69 | 62.68 | 87.72 | 70.94 | 80.13 | 147 | 318 |
| DeepCrack | Mixed soft-clDice | 74.10 | 61.79 | 84.16 | 72.30 | 78.10 | 120 | 321 |
| CFD | Original ordinary | 39.90 | 28.55 | 72.44 | 32.96 | 48.10 | 20 | 21 |
| CFD | Original ordinary + closing | 40.03 | 28.65 | 72.38 | 33.13 | 48.29 | 20 | 21 |
| CFD | Original soft-clDice | 18.58 | 11.99 | 66.72 | 12.89 | 24.61 | 26 | 18 |
| CFD | Ordinary DC control | 39.90 | 28.55 | 72.44 | 32.96 | 48.10 | 20 | 21 |
| CFD | Ordinary DC control + closing | 40.03 | 28.65 | 72.38 | 33.13 | 48.29 | 20 | 21 |
| CFD | Mixed ordinary | 63.17 | 47.52 | 72.25 | 60.64 | 74.01 | 11 | 23 |
| CFD | Mixed ordinary + closing | 63.26 | 47.61 | 72.13 | 60.87 | 74.21 | 11 | 23 |
| CFD | Soft-clDice DC control | 27.27 | 18.88 | 67.19 | 20.75 | 34.18 | 23 | 20 |
| CFD | Mixed soft-clDice | 59.47 | 44.17 | 74.12 | 54.45 | 70.37 | 13 | 22 |

**What adding CFD changed.** On CFD the mixed baseline improved 21 of 23 photos. Mean recall rose from 32.96% to 60.64% while precision stayed close to 72%. The paired difference in Dice was **+23.26 points**, with a 95% group-resampling interval of **+15.25 to +31.99**. On DeepCrack the paired Dice difference was **−0.24 points** with an interval of **−1.87 to +1.48**. Centreline Dice changed by +25.91 points on CFD and +0.60 on DeepCrack. The intervals use 5,000 paired group resamples, seed 42. They reflect the sampled groups for a single training seed. Equal performance to the last decimal and statistical equivalence are stronger claims than these data establish. [Paired group intervals](04_mixed_extension/test/paired_group_intervals.csv)

**What improved or failed at particular sites.** The DeepCrack test reused its 12 continuity and two separation sites. CFD added one central 100-edge reference-skeleton path in one representative photo per test group (21) plus two separation pairs, for **37 total marked sites across both datasets**. The project fixed reference sites before inspecting the predictions for this comparison. The table explicitly separates the three outcomes for each kind of question.

| Dataset | Condition | Path continuous | Path broken | Path endpoint missed | Pair separate | False bridge | Pair endpoint missed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DeepCrack | Original ordinary | 7 | 3 | 2 | 0 | 0 | 2 |
| DeepCrack | Original ordinary + closing | 7 | 3 | 2 | 0 | 0 | 2 |
| DeepCrack | Original soft-clDice | 8 | 2 | 2 | 0 | 0 | 2 |
| DeepCrack | Ordinary DC control | 7 | 3 | 2 | 0 | 0 | 2 |
| DeepCrack | Ordinary DC control + closing | 7 | 3 | 2 | 0 | 0 | 2 |
| DeepCrack | Mixed ordinary | 8 | 2 | 2 | 1 | 0 | 1 |
| DeepCrack | Mixed ordinary + closing | 8 | 2 | 2 | 1 | 0 | 1 |
| DeepCrack | Soft-clDice DC control | 8 | 3 | 1 | 0 | 0 | 2 |
| DeepCrack | Mixed soft-clDice | 9 | 2 | 1 | 0 | 0 | 2 |
| CFD | Original ordinary | 4 | 4 | 13 | 0 | 0 | 2 |
| CFD | Original ordinary + closing | 4 | 4 | 13 | 0 | 0 | 2 |
| CFD | Original soft-clDice | 0 | 3 | 18 | 0 | 0 | 2 |
| CFD | Ordinary DC control | 4 | 4 | 13 | 0 | 0 | 2 |
| CFD | Ordinary DC control + closing | 4 | 4 | 13 | 0 | 0 | 2 |
| CFD | Mixed ordinary | 7 | 8 | 6 | 1 | 0 | 1 |
| CFD | Mixed ordinary + closing | 7 | 8 | 6 | 1 | 0 | 1 |
| CFD | Soft-clDice DC control | 1 | 4 | 16 | 0 | 0 | 2 |
| CFD | Mixed soft-clDice | 6 | 9 | 6 | 1 | 0 | 1 |

On CFD, mixed ordinary training turned seven of the 13 original endpoint misses into detections at both ends. Six were still broken and one became continuous. It connected two of the original four broken paths and preserved the four already continuous ones. It found nine of the 20 completely missed reference components. Four now overlapped a single predicted component and five overlapped multiple pieces. Three previously fragmented reference components subsequently overlapped just one predicted region. This explains how missed components fell from 20 to 11 while fragmented components rose from 21 to 23. Closing the mixed CFD predictions added 151 reference-crack and 113 background pixels with no change in the 47 components’ classifications. An improvement in one counting scheme can occur without an improvement in another.

**Examples worth showing another reader.**

* CFD `041` had the largest test Dice gain. The original ordinary model missed every annotated crack pixel. The mixed ordinary model reached Dice 0.642 but still missed a marked endpoint. A large area gain can leave the chosen path untraceable.
* On CFD `076`, mixed ordinary followed a faint horizontal crack, closing preserved that connection, and mixed soft-clDice detected both endpoints with a break between them. On CFD `099`, mixed ordinary recovered both cracks and kept the gap. On textured CFD `106` it missed both traces.
* On DeepCrack `11236-2`, soft-clDice recovered the full marked path at a site where the mixed ordinary mask missed an anchor. On `11125-1`, the mixed ordinary model could keep the left separation site distinct while mixed soft-clDice missed an endpoint. The flower in `11308-1` illustrates why a visible crack interrupted by an object needs a precisely stated scoring target.
* The four formal separation sites supply a small denominator. Across both datasets the mixed ordinary model reached both endpoints at two of four, and the mixed soft model at one of four. Each of those evaluable cases stayed separate. The others cannot tell us whether a model would avoid a false join when it actually detects both cracks.

[All frozen test sites](04_mixed_extension/test/reference_sites.csv) · [Per-site outcomes](04_mixed_extension/test/site_outcomes.csv) · [Per-image results](04_mixed_extension/test/test_per_image.csv) · [November illustrated progress report](08_figures_and_records/November_model_progress_report.pdf)

## 10. Probability curves, confusion matrices and what the graphs measure

The fixed-threshold archive stores binary masks. A mask provides a single precision/recall operating point. A full curve requires continuous scores for the same pixels over many possible thresholds. The later evaluation loaded the original ordinary and mixed ordinary checkpoints, re-ran inference, and pooled test pixels separately for each dataset. Ties were grouped. ROC area measures ranking of crack pixels against background. Average precision (AP) weights precision by increases in recall. For rare crack pixels, paying attention to precision helps reveal how many predicted positives are actually cracks.

| Dataset and original binary labels | Model | ROC-AUC (0–1) | Average precision (0–1) |
|---|---|---:|---:|
| DeepCrack, 4.33% test pixels are cracks | Original ordinary | 0.9805 | 0.8462 |
| DeepCrack | Mixed ordinary | 0.9819 | 0.8568 |
| CFD, 1.54% test pixels are cracks | Original ordinary | 0.9612 | 0.5313 |
| CFD | Mixed ordinary | 0.9735 | 0.6728 |

At a common **60% recall on CFD**, approximately 40.8% of the original model’s flagged pixels and 70.4% of the mixed model’s flags were actual annotated cracks. These points are read at matched recall, potentially at different cutoffs. The formal project cutoff remained 0.70. DeepCrack AP improved slightly while mean per-image Dice at 0.70 fell slightly. The rankings over all thresholds and equal-photo overlap at one threshold evaluate different properties.

The interactive HTML contains a threshold slider, ROC and precision–recall curves, confusion counts, per-image and group changes, centerline and site results, and reliability/calibration summaries. Calibration used ten equal-width probability bins and the Brier score, mean squared probability error. The curves use CPU scores from the two probability-generating checkpoints. At 0.70, the CPU masks agreed with the archived laptop masks for 99.9892% of pixel decisions, with 11,427 differences across the two models and both datasets. The largest change in mean image Dice across those four combinations was at most 0.00045. The precise source of the remaining numerical differences was undetermined. The dashboard predates the final spatial model and supplies no ROC-AUC for it. [Interactive evaluation](08_figures_and_records/Crack_evaluation_graphs.html) · [Static probability curves](08_figures_and_records/ROC_and_precision_recall.png)

## 11. November research pilots using the mixed ordinary U-Net

The encouraging CFD gain left the original connectivity problem open. The next experiments asked which failures were simple gaps in confident predictions, which involved missed endpoints, and whether changing inference or the training objective could help. This entire stage used the **50 DeepCrack and 26 CFD validation images**. Its `baseline` in code means the **mixed** ordinary U-Net. The later DeepCrack-only study uses a different reference model. Reused validation analysis cannot produce a fresh final test claim.

A reference-only algorithm broadened the site sample. In the largest by area reference component, it followed the skeleton using a double breadth-first traversal and selected up to three disjoint 100-edge segments. For separation proxies it sought distinct components with at least 30 foreground pixels and at least 12 skeleton pixels, with skeleton anchors 8–35 pixels apart and clean endpoint disks. Up to three nearby pairs per image were retained. The crop included a 20-pixel margin with endpoint disks up to three pixels. DeepCrack supplied **145 continuity + 50 separation**, CFD **71 + 7**, giving **273 total sites**. They are proxies based on annotations. Several sites can be in the same image and several images in the same scene group. These 273 validation judgments differ from the 37 original test sites.

The pilot fixed a screen for following up a possible improvement: at least two net additional traced paths across the two validation domains, no newly bridged sampled separation sites, and at most one mean Dice point lost in either domain relative to the starting mixed model. Changes were also measured against matched training controls to distinguish the impact of a new loss from the impact of showing different examples.

| Pilot code name | Exact change from its comparison |
|---|---|
| `baseline`, `closing` | Original mixed ordinary model at 0.70, and the same predictions after one 3 × 3 elliptical closing. |
| `uniform` | Lower threshold to 0.35 everywhere, with no weight change. |
| `hysteresis` | Keep 0.35-level regions that are 8-connected to at least one 0.70 seed. |
| `directional` | Join skeleton tips on different components if at most 12 pixels apart, both tangents agree within 45° over seven unbranched steps, all line pixels score ≥0.20 and the mean ≥0.35. Prioritize short paths, use each tip once, reject a crossing of a third trace. |
| `flips` | Average the outputs of the original, horizontal, vertical and double-flipped views after reversing the transforms. Apply 0.70. |
| `crop` | Fresh Adam 0.00003, 160 updates of four native 128 × 128 crops. Each batch contained a positive path from each domain, a separation pair and a uniform crop; seeds and crop coordinates were retained. |
| `pair` | Same mixed parent, crops and update sequence as `crop`, plus weight 0.05 on a maximin pair loss. Raise the weakest pixel on the strongest allowed positive path. For a negative pair, reduce the critical background logit on an unwanted connecting route. |
| `replay` | Same budget and parent, with three whole-image updates per targeted crop update. There were 90 full DeepCrack batches, 30 full CFD batches and 40 crop batches. |
| `replay_pair` | Same whole-image/crop schedule as `replay`, plus the pair loss. |
| `skeleton` | Same replay schedule, adding binary Skeleton Recall Loss at weight 0.1. Skeletonize the reference, dilate it with a radius-2 diamond, intersect it with the reference foreground, and reward probability on that target. No extra predictor is needed at inference. |

The maximin idea comes from work on affinity-based segmentation. This project adapted it to pixel logits and annotated anchor pairs. Skeleton Recall adapts the published ECCV 2024 approach to this binary task. In each comparison, the hyperparameters were recorded before the corresponding run. Several follow-ups were conceived after seeing earlier validation outcomes, which makes the overall sequence exploratory. [Pilot protocol](05_mixed_validation_pilots/protocol.txt) · [Paired training protocol](05_mixed_validation_pilots/training_protocol.txt) · [Skeleton Recall protocol](05_mixed_validation_pilots/eccv_protocol.txt)

| Dataset | Method | Dice | clDice | Precision | Recall | Paths connected | Gained / lost | All bridges | New bridges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepCrack | baseline | 78.45 | 80.94 | 77.49 | 83.64 | 108 | 0 / 0 | 13 | 0 |
| DeepCrack | closing | 78.47 | 81.28 | 77.34 | 83.81 | 108 | 0 / 0 | 13 | 0 |
| DeepCrack | uniform | 77.75 | 80.24 | 74.27 | 86.06 | 114 | 6 / 0 | 15 | 2 |
| DeepCrack | hysteresis | 77.80 | 80.58 | 74.36 | 86.04 | 114 | 6 / 0 | 15 | 2 |
| DeepCrack | directional | 78.46 | 80.93 | 77.49 | 83.65 | 109 | 1 / 0 | 14 | 1 |
| DeepCrack | flips | 79.44 | 83.41 | 79.71 | 82.90 | 105 | 1 / 4 | 12 | 0 |
| DeepCrack | crop | 74.07 | 71.83 | 68.30 | 87.02 | 120 | 12 / 0 | 14 | 1 |
| DeepCrack | pair | 72.63 | 69.72 | 65.82 | 87.82 | 122 | 14 / 0 | 14 | 1 |
| DeepCrack | replay | 78.09 | 80.59 | 75.18 | 85.30 | 112 | 4 / 0 | 14 | 2 |
| DeepCrack | replay_pair | 77.83 | 79.74 | 74.74 | 85.45 | 111 | 3 / 0 | 13 | 1 |
| DeepCrack | skeleton | 77.74 | 79.91 | 73.99 | 86.12 | 115 | 7 / 0 | 14 | 2 |
| CFD | baseline | 64.22 | 76.40 | 70.55 | 62.00 | 27 | 0 / 0 | 0 | 0 |
| CFD | closing | 64.39 | 76.76 | 70.50 | 62.35 | 29 | 2 / 0 | 0 | 0 |
| CFD | uniform | 65.02 | 77.83 | 66.98 | 66.55 | 31 | 4 / 0 | 0 | 0 |
| CFD | hysteresis | 65.03 | 77.94 | 67.04 | 66.52 | 31 | 4 / 0 | 0 | 0 |
| CFD | directional | 64.25 | 76.43 | 70.57 | 62.04 | 27 | 0 / 0 | 0 | 0 |
| CFD | flips | 63.49 | 75.76 | 72.57 | 59.34 | 23 | 1 / 5 | 0 | 0 |
| CFD | crop | 64.09 | 74.36 | 62.06 | 70.24 | 34 | 7 / 0 | 0 | 0 |
| CFD | pair | 63.28 | 73.06 | 59.30 | 72.12 | 36 | 9 / 0 | 0 | 0 |
| CFD | replay | 64.00 | 75.88 | 68.43 | 63.40 | 27 | 1 / 1 | 0 | 0 |
| CFD | replay_pair | 64.31 | 76.23 | 68.40 | 63.93 | 27 | 1 / 1 | 0 | 0 |
| CFD | skeleton | 64.39 | 76.65 | 67.13 | 65.26 | 27 | 1 / 1 | 0 | 0 |

In this table “new bridges” and gained/lost paths are paired against the starting mixed ordinary model of the same dataset. The full CSV also gives correctly separated locations and missing separation endpoints. “Zero new” can coexist with old false bridges. [All pilot measurements](05_mixed_validation_pilots/results/summary.csv)

* Small closing passed the advance screen. It retained 108 DeepCrack paths and raised CFD from 27 to 29, with no newly bridged sampled pair. Uniform thresholding and hysteresis gained ten paths across the two domains but created two new DeepCrack bridges. The directional rule gained one DeepCrack path and created one new bridge there.
* Four-view averaging improved DeepCrack Dice by about a point on this **mixed** parent while losing seven net traced paths across the two domains. This is a reason to measure individual site transitions when changing a mask.
* `crop` raised connected counts from 108 to 120 on DeepCrack and 27 to 34 on CFD. `pair` reached 122 and 36. Against its matched crop control the pair loss gained four additional paths across domains, whereas gains against the untouched starting model also include the new crop distribution. The targeted training substantially reduced DeepCrack precision.
* Mixing whole frames back in moderated the precision loss. The replay control connected 112/27 paths, the pair variant 111/27, and the published Skeleton Recall variant 115/27, given as DeepCrack/CFD. The latter introduced two new DeepCrack bridges relative to the mixed starting model. A published loss supplied a defensible testable hypothesis. It did not automatically solve this project’s false-bridge constraint.

## 12. DeepCrack-only experiments after putting CFD on hold

The student asked whether the original domain could be improved first, whether swapping ReLU or sigmoid would help, and whether a neural network was needed. A direct diagnosis of the ordinary U-Net suggested where to spend the experiment budget. Of **145** validation paths it completed **104**. Of the other 41, **27 missed an endpoint** and **14 detected both ends but left a break**. Filling a one-pixel gap can help the latter group. The larger group also needs better detection of faint or interrupted pieces. The project therefore tested ways to combine complementary detections or use a wider part of the photo. No experiment established that swapping the activations would solve these errors.

**Two original neural predictions.** Threshold the ordinary and soft-clDice DeepCrack-only models at 0.70. Their *union* uses a Boolean OR, which retains every pixel predicted by either. It may increase recall at the cost of precision. A restricted repair arm kept only extra soft-clDice pixels within two pixels of the ordinary prediction whose added connected patch touched exactly two distinct original predicted components. Restricting the repair limits where it can act. Combining both networks uses 234,082 parameters and two forward passes. [Exact two-model combination](06_deepcrack_refinement/code/combine.py)

**A wider visual context at each pixel.** The saved ordinary U-Net supplies its final 16-channel detail map and its original one-channel logit. Together with RGB these form 20 native-resolution features. A ResNet-18 pretrained on generic ImageNet images supplies 64, 64, 128 and 256 channels at strides 2, 4, 8 and 16. The generic branch uses ImageNet channel normalization. Bilinear sampling at a native pixel combines local detail with its surroundings, giving **532 features**. A small multilayer network has hidden widths 48 and 24, ReLU, dropout 0.10 and a zero-initialized final output. It learns a correction to add to the old logit, then sigmoid and 0.70 convert the corrected logit to a binary decision. Zero initialization starts it at the original predictor. The original U-Net and the generic feature extractor were frozen in the main point experiment.

The wider predictor has **2,926,610 total parameters**, with **26,785 trained in the main correction head**. A matched control used only RGB, the original logit and local U-Net features. Both saw the same training points. The comparison changes the feature inputs and head parameter count together, so it cannot identify a single causal factor such as pretraining alone.

Each of the 230 training photos contributed the original view and a horizontal flip, or 460 image views. Each view supplied 256 points of annotated crack, 256 background points close to a crack (within five pixels), and 256 other background points, with the code accounting for empty strata. It weighted the sampled strata according to their true areas in the photo, so oversampling cracks helped learning without redefining the target distribution. Feature statistics were estimated on the training points only and the standard deviation was floored at 0.08. The feature cache used float16. The head trained 16 epochs, ten image views per update, with AdamW, starting learning rate 0.002, weight decay 0.001, cosine decay to 0.0002 and gradient norm clipping at 5. Seed 42 was the main run and 43/44 tested sensitivity of the multiscale head. Inference evaluated all native pixels. [Training protocol](06_deepcrack_refinement/code/protocol.txt) · [Extractor and head](06_deepcrack_refinement/code/refinement.py)

**A non-neural alternative.** The project tested whether local darkness, colour, texture contrast and curvature could classify crack pixels directly. Image derivatives at Gaussian scales 1.3, 2.6 and 5.2 pixels supplied two Hessian eigenvalues per scale. A histogram gradient-boosted tree classifier used 64 iterations, up to 15 leaves, and the same area-weighted point sampling. It selected a threshold among 0.10–0.80 in 0.05 steps on **37 held-out training photos by group**, then refit on all 230 training photos. It selected 0.15. This is the one arm whose probability scale and threshold differ from the neural arms. Its 70.64 validation Dice is evidence for this particular non-neural implementation, not a universal ranking of all classical methods. [Classical detector](06_deepcrack_refinement/code/classical.py)

**Matched full-crop adaptation.** Both crop variants started from the same seed-42 multiscale point model. They saw identical 690 native 192 × 192 crops, three per training photo, two uniformly placed and one crack-centred when available. Batch size three gave 230 updates. One trained only the correction head at learning rate 0.0003. The other also trained the generic encoder’s last two used residual stages at 0.0001. They used AdamW, cosine schedule, coupled image/mask flips, full-crop BCE and soft Dice. The original U-Net and the generic encoder batch-normalization statistics remained frozen. [Crop adaptation code](06_deepcrack_refinement/code/adapt.py)

**All 13 DeepCrack-only validation configurations.** Each is evaluated on the same 50 photos, 145 path sites and 50 separation sites. `ordinary_archived` is the original saved GPU prediction. `ordinary` is the CPU float32 rerun from the same ordinary weights. Its mean Dice differed by about 0.005 points, and all 195 marked outcomes agreed. Paired comparisons for original masks use the archived reference. Learned arms use the CPU reference.

| Method | Dice | Precision | Recall | clDice | Paths | Broken | Endpoint missed | All bridges | New bridges | Correctly separate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ordinary_archived | 79.12 | 77.20 | 84.06 | 83.96 | 104 | 14 | 27 | 12 | 0 | 8 |
| closing3 | 79.12 | 77.01 | 84.27 | 84.46 | 105 | 13 | 27 | 12 | 0 | 8 |
| soft_cldice | 78.67 | 79.85 | 81.58 | 82.81 | 99 | 23 | 23 | 4 | 0 | 13 |
| supported_repair | 79.12 | 77.15 | 84.11 | 83.94 | 105 | 13 | 27 | 12 | 0 | 8 |
| union | 78.60 | 74.09 | 87.26 | 82.59 | 114 | 15 | 16 | 12 | 0 | 9 |
| ordinary | 79.11 | 77.16 | 84.08 | 83.94 | 104 | 14 | 27 | 12 | 0 | 8 |
| local_42 | 79.31 | 80.23 | 81.92 | 83.60 | 108 | 16 | 21 | 11 | 0 | 9 |
| multiscale_42 | 81.08 | 80.94 | 84.52 | 86.92 | 111 | 16 | 18 | 11 | 1 | 10 |
| multiscale_43 | 81.06 | 81.43 | 84.02 | 86.67 | 109 | 17 | 19 | 11 | 1 | 9 |
| multiscale_44 | 80.99 | 81.11 | 84.23 | 86.40 | 110 | 22 | 13 | 12 | 2 | 10 |
| classical | 70.64 | 63.94 | 86.49 | 66.39 | 112 | 24 | 9 | 9 | 3 | 13 |
| frozen_crop | 80.83 | 80.04 | 85.21 | 86.71 | 116 | 14 | 15 | 12 | 2 | 10 |
| adapted_crop | 80.11 | 78.74 | 85.56 | 85.58 | 118 | 16 | 11 | 13 | 2 | 8 |

The union improved path coverage from 104 to 114 and kept all ten of its gains without losing any originally continuous path. It created zero *new* marked bridges, although all 12 existing false bridges persisted. Its validation Dice fell by 0.51 points. The baseline + closing arm gained one path. The main wider-view arm improved Dice from 79.11% to **81.08%** and improved 40 of 50 photos. Its 10,000-draw paired filename-group interval for the **+1.97-point** gain was approximately **−0.64 to +3.17**. Multiscale seeds 42, 43 and 44 gave 81.08%, 81.06% and 80.99%. Those three seeds test the sensitivity of the correction head, not independent origins of the entire pipeline.

The advance criterion for a substantial connectivity improvement at this stage was **at least 25% fewer validation path failures**, zero new bridges, no decrease in correctly separated pairs and at most one Dice point lost. Starting from 41 failures, this required at least 115 continuous paths. A separate substantial-overlap target was a gain of three Dice points. The adapted crop arm reached 118 paths but introduced two new bridges. The union had zero new bridges but reached 114. No configuration in this 13-way validation comparison met the complete connectivity rule. Reporting only the total number of bridges conceals whether one new wrong join replaced a different old one. [Detailed paired site transitions](06_deepcrack_refinement/results/per_site.csv) · [Validation examples](06_deepcrack_refinement/results/examples.png)

## 13. The final spatial model and the 95% accuracy question

A point head sees several scales at a location but its small learned correction is applied to each pixel independently once the features have been sampled. A further experiment let adjacent corrections interact. Think of first finding a faint line in the broad surroundings and then progressively narrowing down which high-resolution pixels belong to it. The **feature-pyramid decoder** projects each level to 16 channels via a learned 1 × 1 convolution and GroupNorm with four groups. At each finer level it upsamples the preceding coarse map by bilinear interpolation, adds finer features, and smooths them with ReLU, a 3 × 3 convolution and group normalization. It visits strides 16, 8, 4, 2 and the native image. Its last 1 × 1 output starts at zero and adds a correction to the frozen wider-view predictor. The mechanism is adapted from the feature-pyramid approach of Lin et al. (CVPR 2017). The paper supplied the architectural idea, and the values here come from this project. [Spatial decoder](07_final_spatial_model/code/pyramid.py) · [Advance protocol](07_final_spatial_model/protocol.txt)

The model kept the existing U-Net, generic ResNet features and seed-42 point head fixed. Only the new spatial decoder learned from crack labels, drawn exclusively from the **230 DeepCrack training photos**. The fixed schedule used eight visits per photo, **1,840 native 192 × 192 crops**, batches of four and **460 updates**, seed 640. Half the visits sampled a uniform crop, half positioned an annotated crack pixel within the central half of a crop. Training used a random 0°, 90°, 180° or 270° rotation and a horizontal mirror, applied identically to photo and mask. RGB contrast varied from 0.85 to 1.15 and brightness by up to ±0.045. AdamW began at 0.001 with weight decay 0.001, cosine decay to 0.0001, and gradient clipping at 5. The loss was unweighted BCE plus soft Dice. The final update was saved. The archived training log records the device as **CPU**. Both the model and the code are usable on the student’s laptop. [Run log](07_final_spatial_model/results/training.json)

At inference the final method evaluates four mirrored views, undoes the transforms, averages the probabilities on the original grid and thresholds once at 0.70. The earlier union instead thresholds two different models first and takes the OR. Four-view averaging can remove a spurious edge if its probability drops in other orientations. It can also suppress a faint true branch. The validation controls show the effect of changing the decoder and the view count separately.

| Method | Pixel accuracy | Mean image Dice | Pooled crack precision | Pooled crack recall | Paths connected | False bridges | Correctly separate | Separation endpoint missed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ordinary, CPU rerun | 98.53 | 79.11 | 74.66 | 87.25 | 104 | 12 | 8 | 30 |
| Wider, one view | 98.76 | 81.08 | 78.47 | 88.45 | 111 | 11 | 10 | 29 |
| Spatial, one view | 98.68 | 81.22 | 76.25 | 90.18 | 120 | 13 | 10 | 27 |
| Spatial, four views | 98.83 | 82.04 | 79.54 | 89.37 | 119 | 10 | 11 | 29 |
| Wider, four views | 98.89 | 81.77 | 81.69 | 87.59 | 110 | 10 | 9 | 31 |

There are 145 validation path sites and 50 separation sites in this comparison. The previous wider head went from 81.08 Dice in one view to 81.77 across four. The spatial model went from 81.22 to 82.04. The single-view spatial model had 120 connected paths and 13 total bridges. The four-view model had 119 connected paths and 10 total bridges. Relative to the ordinary CPU model, the latter gained 20 paths and lost five. It removed four old bridges and created **two new** ones. Its net reduction in bridges cannot be equated to meeting the original zero-new-bridge criterion. This explains why highest Dice, largest number of connected paths and zero new false connections point to different choices.

**The retrospective published DeepCrack test, 237 photos in 60 filename groups.** The protocol fixed the new test configuration before scoring, used 0.70 without test threshold tuning, checked the source image/mask hashes for all 237 pairs, and independently reproduced the earlier per-image ordinary and soft-clDice values for all **474** historical model/image rows. The test set had been inspected before the new study. The zero-retraining all-background control assigns every pixel to pavement.

| Method | Pixel accuracy | Mean image Dice | Pooled crack precision | Pooled crack recall | Paths connected | False bridges | Correctly separate | Separation endpoint missed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All background | 95.67 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0 | 2 |
| Original ordinary | 98.15 | 74.91 | 84.76 | 69.87 | 7 | 0 | 0 | 2 |
| Original soft-clDice | 98.28 | 74.74 | 86.93 | 70.99 | 8 | 0 | 0 | 2 |
| Two-model union | 98.29 | 76.78 | 82.52 | 76.70 | 8 | 0 | 0 | 2 |
| Ordinary, CPU rerun | 98.15 | 74.92 | 84.75 | 69.89 | 7 | 0 | 0 | 2 |
| Wider, one view | 98.43 | 76.23 | 90.03 | 71.63 | 8 | 0 | 0 | 2 |
| Spatial, four views | 98.52 | 78.12 | 90.76 | 73.20 | 8 | 0 | 0 | 2 |

Each row’s **Dice is per-image mean** and its **accuracy, precision and recall are pooled pixels**. The class-imbalance control obtains 95.67% accuracy because it correctly calls all 47,366,089 background pixels and misses all 2,142,263 annotated crack pixels. The ordinary U-Net already exceeded 95% total pixel accuracy. Improving crack recognition is a different objective.

| Historical DeepCrack test model | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| All background | 0 | 0 | 2,142,263 | 47,366,089 |
| Original ordinary U-Net | 1,496,713 | 269,067 | 645,550 | 47,097,022 |
| Two original DeepCrack U-Nets, union | 1,643,067 | 348,158 | 499,196 | 47,017,931 |
| Final spatial model, four views | 1,568,104 | 159,563 | 574,159 | 47,206,526 |

The final model recovered **71,391 additional annotated crack pixels** and generated **109,504 fewer false positives** than the archived ordinary model. It improved per-photo Dice on **173/237** photos and reduced it on 64. Its paired mean Dice gain was **+3.2053 points**, with a 95% percentile interval of **+1.39 to +5.28** using 10,000 paired resamples of the 60 filename groups, seed 325. The union improved mean Dice by **+1.87 points** (interval **+0.74 to +3.11**) and had higher pooled recall than the spatial model, 76.70% versus 73.20%. Its extra coverage produced substantially more false positives. The previous wider single-view model gained **+1.32 points** (interval **−0.57 to +3.25**). All these intervals are conditional on the available groups and fitted models. [Final paired differences](07_final_spatial_model/results/test_paired_changes.csv)

Individual photos show the spread behind the average. On `IMG_6469-3.jpg`, ordinary Dice went from 11.11% to 42.71% with the spatial model. On `IMG_6544-2.jpg`, it went from 58.45% to 87.42%. On `11248-2.jpg`, it fell from 84.01% to 65.23%, and on its relative `11248-3.jpg` from 80.95% to 63.96%. Choosing both improving and worsening examples avoids implying that a 3.21-point average gain applied to every surface. Some failures also cluster in a filename group. The final spatial method completed 8/12 test paths versus 7/12 originally. Both separation sites again lacked a detected endpoint. No independent collection has yet confirmed the new architecture’s performance or a low false-bridge rate. [Per-image test evidence](07_final_spatial_model/results/test_per_image.csv) · [Per-site test evidence](07_final_spatial_model/results/test_per_site.csv) · [Test graph](07_final_spatial_model/results/test_scores.png)

## 14. Code map, file contracts and the exact entry points

The ZIP is organized by experiment, not by the order in which the student happened to open Jupyter cells. Each folder keeps stage-specific method names intact. `FILE_INDEX.csv` lists the relative path, byte size and SHA-256 digest of each companion file except the index itself. `Crack_Project_Code_Reference.md` is a text-only view of the Python source and notebook code cells. Byte-identical duplicates are cross-referenced. The runnable originals are in folders 02–07. The `analysis_sources` directories preserve historical figure/summary scripts, some of which expect the historical research workspace layout. Use the packaged CLI scripts or notebooks for portable inference.

| Folder | Code or record | Inputs → outputs |
|---|---|---|
| `01_deepcrack_data` | `split_manifest_seed42_audited.json`, overlap and review CSVs | Relative photo/mask paths with whole-group assignments, frozen for every DeepCrack stage. `preprocessing_summary.json` describes the earlier 238-image training pool. |
| `02_original_models` | `score_deepcrack_test.py`, `original_baseline.pt`, `test_results/`, histories and `reconstructed_train.py` | Frozen epoch-29 predictions → per-image and per-site metrics. The reconstructed trainer can generate a fresh training run from the audited split. |
| `03_crackforest_data` | `01_CrackForest_Setup_and_Audit.ipynb`, `CFD_Cell_5_Prepare_Masks.py` | Raw JPEGs and `.mat` annotations → integrity inventory and verified binary PNG masks. Notebook cells 1–4 set up paths and previews. Its built-in cell 5 packages the early audit. The external preparation cell uses the earlier definitions to create the masks. |
| `03_crackforest_data` | `CFD_Scene_Overlap_Audit.py`, `CFD_Save_Reviewed_Split.py`, `scene_audit/`, `split/` | Content screening and reviewed links → connected groups → immutable seed-42 CFD split. Review figures accompany matched keypoints and decisions. |
| `04_mixed_extension` | `CFD_Train_Controlled_Extension.py` | `CompactUNet`, `soft_erode`, `soft_skeleton`, `cldice_loss`, `objective`, `make_plan`, `train_condition` implement architecture, losses, matched batch sampling, updates and checkpoint selection. `training/` includes the original run-time source snapshot, schedule, histories and exact data fingerprints. |
| `04_mixed_extension` | `CFD_Validation_Connectivity_Review.py`, `CFD_Final_Test.py`, `validation/`, `test/` | Produce per-image, per-group, per-site and group-resampled validation/test records. `test/frozen_before_inference.json` and `test/protocol.json` document frozen choices. `final_test_seed42_v1_results.zip` is preserved byte-for-byte for downstream rescoring, with binary masks, tables and figures. |
| `05_mixed_validation_pilots` | `run_model.py`, `retrain.py`, `skeleton_recall.py`, `evaluate_validation.py` | Frozen mixed ordinary parent → eleven inference/training choices. Weights for the parent and five fitted arms, exact crop/replay schedules, anchor definitions and validation outcomes are included. |
| `06_deepcrack_refinement` | `code/combine.py`, `refinement.py`, `train_experiment.py`, `adapt.py`, `classical.py`, `evaluate.py` | Boolean union, supported repair, point head, dense crop adaptation, tree detector and validation evaluation. `results/validation_masks.npz` holds 650 masks (13 × 50), `per_site.csv` contains 2,535 method/site observations (13 × 195). |
| `07_final_spatial_model` | `code/pyramid.py`, `inference.py`, `measures.py`, `archive_scores.py`, `score.py` | `SpatialCorrection` trains the final residual decoder. `predict_photo` runs one photograph. `archive_scores` checks frozen historical binary masks. `score` runs actual probabilities from the weights, then evaluates fixed thresholds. |
| `08_figures_and_records` | Interactive HTML, PR/ROC figure, early proposals and preprocessing, November progress report, November learning guide | Original reasoning and illustrations from their dates. The older guide predates the December DeepCrack-only model. The copies of early coursework omit the student number. |

**Where the original files lived on Windows.** The main directory was `C:\Users\Admin\Desktop\Applied ML\Project`. Important relative locations were:

```text
Data Collection and Preprocessing\DeepCrack-master\dataset\DeepCrack
Model Development\split_manifest_seed42_audited.json
Model Development\runs\baseline_20261116_113522_394469\best_model.pt
Model Development\runs\soft_cldice_20261116_114647_566803\best_model.pt
Dataset Extension\raw\CrackForest-dataset-ed57c2d96754e6c7d105805cd29aeeb3a799f267
Dataset Extension\prepared\cfd_labels24_v1\cfd_prepared_manifest.json
Dataset Extension\prepared\cfd_labels24_v1\masks
Dataset Extension\splits\cfd_scene_groups_seed42_v1\split_manifest_cfd_seed42_audited.json
Dataset Extension\training\matched_extension_seed42_v1\baseline_plus_cfd\best_model.pt
```

The shared `original_baseline.pt` and `mixed_baseline.pt` are the original ordinary and mixed ordinary checkpoints with descriptive filenames. Folder 05 has inference-only state dictionaries including the mixed parent. A matching set of tensors can have a different file hash if saved in a different wrapper. Raw-file hashes below identify specific files.

| Item | SHA-256 | Availability |
|---|---|---|
| Canonical DeepCrack audited manifest | `65f57e0ef1b7a9dfcc42582031f2f9b51b057ec668b01d38a0b0420eb38f6574` | Included in 01, byte-identical to training snapshot in 04 |
| Canonical CFD audited manifest | `804d11dc104cdee46958e72c8dd9400cb9c0c3c255bf49ef9cd6f773d176392c` | Included in 03, byte-identical to snapshot in 04 |
| Original ordinary U-Net, epoch 29 | `4dc81e83294659f5bad3890fd35afd93c86ec94fb04a9484f7eb4e4246ccc454` | Included in 02 |
| Original soft-clDice U-Net, epoch 29 | `5ba9163d72a99e0dcaa49cffbf1d7b2968a0499ac17fe4e448c15ec0cf80f1fd` | Original path and digest recorded, checkpoint file unavailable in this handoff |
| Mixed ordinary U-Net, round 19 | `b9283b371ed09f5c9bdc648f5403a1e9b2a5e8f197d7d2fbf3edb11840166e13` | Included in 04 |
| Mixed soft-clDice U-Net, round 19 | `3bb7fe1cf312597e32e196e90099a8abb32ce76930736528e99239ae7143e561` | Digest and frozen predictions available, original checkpoint file unavailable here |
| Fingerprint for the matched four-condition configuration | `91d82f8f9dc05449feb5084d9b0bb93cbcc9446605a37266c1de009a66840af1` | Config and exact selected checkpoint identities included in 04 |

The final predictor requires the three files `extractor.pt`, `multiscale_42.pt` and `spatial_correction.pt` in folder 07’s `weights` directory. All three are present. Archive predictions suffice to reproduce the ordinary/soft/union comparisons on the recorded images. Using the original two-model union on a brand-new photo also needs the original soft-clDice checkpoint from the student’s laptop. Reconstructing the group split or the trained models from shuffled directory listings would discard the history this package preserves.

## 15. Repeat the work on Windows, or use it without training

**Read the graphs first.** Extract the ZIP. Open `08_figures_and_records/Crack_evaluation_graphs.html` locally for the original/mixed comparisons. Open `07_final_spatial_model/results/test_scores.png` for the final DeepCrack comparison. Open `06_deepcrack_refinement/Start_Here.ipynb` for the DeepCrack validation study, or `07_final_spatial_model/Start_Here.ipynb` for the final model. Their plots and tables have saved outputs. No raw dataset, CUDA or new training is needed to read the summaries or inspect existing CSVs.

**Reopen the project’s Jupyter.** From an Anaconda Prompt (the Windows command prompt that recognizes Anaconda), the following opens the existing project directory. Select the notebook by filename in the Files page. A view that only shows directories does not identify where an earlier `.ipynb` was saved. The two supplied `Start_Here.ipynb` notebooks are distinguished by their parent folders.

```bat
cd /d "C:\Users\Admin\Desktop\Applied ML\Project"
jupyter notebook
```

**Use the final spatial model on one new photo.** With the working kernel and the extracted `07_final_spatial_model` as the current working directory, a Jupyter cell can run the following. Supply an actual photo path. The model needs the weights, NumPy, Pillow, PyTorch, a matching torchvision and the imported scientific dependencies. A reference mask is needed only if you want a numerical score. Inference uses native coordinates, temporarily pads odd sizes for the multiscale network, then crops back. CUDA is selected automatically if available.

```python
from pathlib import Path
import sys
import numpy as np
from PIL import Image

here = Path.cwd()
sys.path.insert(0, str(here / "code"))
from inference import predict_photo

photo = Path(r"C:\path\to\my_surface_photo.jpg")
rgb, masks = predict_photo(photo, here / "weights")
Image.fromarray(masks["spatial_four"].astype(np.uint8) * 255).save("predicted_cracks.png")
```

**Recompute the historical result tables.** The following are PowerShell commands for a machine with the raw DeepCrack files, not notebook cells. Begin inside the extracted `Crack_Project_Handoff` directory. `07_final_spatial_model/code` works with the dataset from the earlier project and with the original frozen test archive included here. Each command writes to a new output folder. The project used PyTorch 2.9.1. The later experiments used a compatible torchvision 0.24.1. Common dependencies include NumPy, SciPy, Pillow, scikit-image and Matplotlib. The extension audit/closing code also requires OpenCV, and the non-neural model uses scikit-learn. The matched training config records NumPy 2.3.5 on the laptop. Full original package locks for every historical stage were unavailable.

```powershell
$kit = (Get-Location).Path
$project = 'C:\Users\Admin\Desktop\Applied ML\Project'
$data = Join-Path $project 'Data Collection and Preprocessing\DeepCrack-master\dataset\DeepCrack'
$manifest = Join-Path $kit '01_deepcrack_data\split_manifest_seed42_audited.json'
$archive = Join-Path $kit '04_mixed_extension\final_test_seed42_v1_results.zip'
Set-Location (Join-Path $kit '07_final_spatial_model')

python code/archive_scores.py --data "$data" --manifest "$manifest" --archive "$archive" --output recheck_historical
python code/score.py --split validation --data "$data" --manifest "$manifest" --weights weights --correction weights/spatial_correction.pt --output recheck_validation
python code/score.py --split test --data "$data" --manifest "$manifest" --archive "$archive" --weights weights --correction weights/spatial_correction.pt --output recheck_test
```

**Training entry points, if retraining is needed.** Continue in the same PowerShell session with `$kit`, `$data`, `$manifest` and `$project` set. These commands launch distinct experiments. Opening a results notebook or running the inference example above starts none of them.

```powershell
# Fit the original-style objectives, using the explicitly labeled reconstruction.
Set-Location $kit
python 02_original_models/reconstructed_train.py --data "$data" --manifest "$manifest" --loss baseline --output my_original_style_baseline
python 02_original_models/reconstructed_train.py --data "$data" --manifest "$manifest" --loss soft_cldice --output my_original_style_soft

# Fit the wider head and its local control from the original baseline checkpoint.
$ordinary = Join-Path $kit '02_original_models\original_baseline.pt'
Set-Location (Join-Path $kit '06_deepcrack_refinement')
python code/train_experiment.py --data "$data" --manifest "$manifest" --baseline "$ordinary" --out my_wider_training
python code/adapt.py --data "$data" --manifest "$manifest" --starting weights --out my_crop_training
python code/classical.py --data "$data" --manifest "$manifest" --out my_classical_training

# Fit the final spatial correction starting from the supplied frozen wider model.
Set-Location (Join-Path $kit '07_final_spatial_model')
python code/pyramid.py --data "$data" --manifest "$manifest" --weights weights --output my_spatial_training
```

The generic ImageNet extractor is included inside the weights for existing model inference. Fitting the wider model from its original initialization may download the official ResNet-18 ImageNet weights or accept a local copy via `--imagenet`. The primary course training and matched CFD scripts expect the student’s original project tree or their configured `PROJECT_DIR`. They also check expected evidence files and hashes. For a complete reproduction of the original *matched* training, recover both epoch-29 parents and the local prepared CFD data first. For the *pilot* models the bundled weights can already produce masks. The folder-05 README gives commands such as `python run_model.py "myphoto.jpg" "prediction.png" --method closing` and `python evaluate_validation.py "C:\Users\Admin\Desktop\Applied ML\Project" "validation_recheck" --method all`. The latter needs both audited local dataset trees. [Pilot README](05_mixed_validation_pilots/README.txt) · [Wider-view reproduction](06_deepcrack_refinement/README.md) · [Spatial reproduction](07_final_spatial_model/README.md)

## 16. What another AI can verify directly

1. Open `01_deepcrack_data/split_manifest_seed42_audited.json`. Count records and distinct groups per split. Compare the retained checksums with `04_mixed_extension/training/config.json`. Read `03_crackforest_data/split/split_summary.json` and the completed review for the second dataset.
2. For the original paper question, pair `02_original_models/test_results/summary.csv` with `scored_sites.csv`. Inspect the integer endpoint counts before interpreting a zero bridge rate. `05_mixed_validation_pilots/results/sites.json` belongs to the later validation experiment and has a different denominator.
3. For a claim about adding data, compare `baseline_plus_cfd` with `baseline_deepcrack_only` within the same dataset and split. `04_mixed_extension/test/test_per_image.csv` supports paired comparisons. `paired_group_intervals.csv` supplies the uncertainty. The nine reported configurations are built from only four matched fine-tunings, two parents and derived closing outputs.
4. For the 95% question, use `07_final_spatial_model/results/test_summary.csv`. Verify that TP + FN is 2,142,263 for every row, and TP + FP + FN + TN is 49,508,352. Keep `mean_image_dice` separate from `pooled_recall` and `pixel_accuracy`. For site transitions, join the original and candidate rows on image and site. For uncertainty, pair the same images and resample their groups together.
5. For “what was the code?”, open `Crack_Project_Code_Reference.md` or the relevant `.py` in the ZIP. Check each archived `protocol.txt`, `config.json`, `training.json` or `settings.json` for its stage. Exact threshold curves, crop schedules, per-image predictions and logs carry more information than numbers rounded in prose.
6. For human-readable graphs, folder 08 contains original/new-domain comparisons, and folders 06–07 contain the newer DeepCrack-only results. The notes and figures in the November guide are useful for learning concepts and predate the spatial experiment. If an early passage and a later result conflict, first ask whether they concern different dates, datasets, splits, weights, numeric precision or averaging conventions.

## 17. Boundaries of the evidence and worthwhile next work

* **What the evidence establishes.** The matched CFD experiment supports a sizeable benefit on held-out CFD for the ordinary loss. The later degree of improvement in DeepCrack overlap is smaller but measurable on the historical test. Ordinary 3 × 3 closing gives modest continuity effects at minimal cost. Model combinations change the precision–recall trade-off. Additional loss terms and wider decoders do not guarantee correct topology.
* **What limits the interpretation.** Filename/visual groups approximate capture scenes. DeepCrack validation effectively has 15 groups and one contributes 20 images. Most experiments share one parent training seed. The original test had just two DeepCrack separation sites, and the added CFD test had another two. Missing an endpoint can hide a false bridge. Repeated analysis of the same validation and historical test set makes the latest numbers retrospective. None represents verified performance across all pavements, lighting conditions or acquisition sites.
* **How to test the remaining scientific question.** Freeze the chosen weights, threshold, closing policy if used and site rules before scoring images from independent capture locations. Record location/session IDs, hold whole sites together, have reviewers mark genuine paths and nearby distinct traces before viewing model predictions, include faint branches, shadows and close parallel cracks, and report endpoint misses along with correctly separated pairs and new bridges. Keep this work labeled prospective until there are actual new scenes and results.
* **What remains on the student’s computer or outside the archive.** The original compact training/first DeepCrack audit notebooks were not available in the recovered files. Their saved outputs and downstream source are included, and only the new original-style trainer is labeled a reconstruction. Raw dataset downloads, some original and matched soft-clDice checkpoint files, the original approval email, and original full dependency locks are external dependencies. One can rescore the stored hard masks without the missing soft weights. One cannot obtain the missing models’ exact probabilities on a new photograph from binary masks. Approval documentation is also distinct from permission to redistribute raw photographs.
* **Handoff verification.** The compiled package was checked against the two audited manifest fingerprints and the recovered ordinary checkpoints. Recomputing from the historical masks checked all 237 DeepCrack image/reference pairs and reproduced the 474 historical per-image Dice scores. Running the bundled neural scorer separately on all 237 photos reproduced the ordinary CPU, wider single-view and final spatial results, including the final 78.116% mean crack Dice and 98.518% pooled pixel accuracy. A forward/backward smoke test exercised each loss in the reconstructed trainer and validation on actual DeepCrack pairs. The reconstruction was not fitted for 30 epochs or used to replace any recorded score. [Reproduction checks](08_figures_and_records/handoff_verification.json)

## 18. A prompt to give the next AI

> Read this project handoff first. I am the student and want explanations in beginner-friendly terms, with code I can run in Jupyter on my RTX 4060 laptop. Before suggesting work, summarize the professor’s original question, the two validated datasets and splits, what the original three methods established, and what changed in the optional experiments. Use the attached code and CSVs for exact claims. For each score name the dataset, split, model, metric and averaging convention. Distinguish the mixed U-Net, the two DeepCrack-only models joined by OR, and the single spatial model with four mirrored views. Keep completed experiments separate from future ideas. Record missing artifacts explicitly. If I ask for new experiments, give me one reproducible step at a time and keep the historical test set fixed.

### Research and data references

These sources explain the ideas used in the project. A reader looking for performance on these exact splits should use the project tables above.

1. Y. Liu et al., *DeepCrack: A deep hierarchical feature learning architecture for crack segmentation*, Neurocomputing 338 (2019), 139–153. Primary photos, reference annotations, use terms and motivation for multiscale crack features. [Paper](https://doi.org/10.1016/j.neucom.2019.01.036) · [Dataset](https://github.com/yhlleo/DeepCrack)
2. Y. Shi et al., *Automatic Road Crack Detection Using Random Structured Forests*, IEEE Transactions on Intelligent Transportation Systems (2016). The CFD repository also credits L. Cui et al., *Pavement Distress Detection Using Random Decision Forests* (2015). [CFD source and requested citations](https://github.com/cuilimeng/CrackForest-dataset)
3. R. Augustauskas and A. Lipnickas, *Improved Pixel-Level Pavement-Defect Segmentation Using a Deep Autoencoder*, Sensors (2020), §3.1. This informed interpretation of CFD’s raw classes. Our exact 2/4 foreground policy is documented in the preparation script. [Paper](https://doi.org/10.3390/s20092557)
4. O. Ronneberger, P. Fischer and T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI (2015). Encoder–decoder architecture with skip connections. [Paper](https://doi.org/10.1007/978-3-319-24574-4_28)
5. S. Shit et al., *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation*, CVPR (2021). Centreline overlap metric and differentiable approximation. [Paper](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html)
6. S. C. Turaga et al., *Maximin affinity learning of image segmentation*, NeurIPS (2009). Strongest-path/weakest-link idea behind the exploratory pair objective. The project used pixel logits and its own anchor/route rules. [Paper](https://proceedings.neurips.cc/paper_files/paper/2009/hash/68d30a9594728bc39aa24be94b319d21-Abstract.html)
7. Y. Kirchhoff, M. R. Rokuss et al., *Skeleton Recall Loss for Connectivity Conserving and Resource Efficient Segmentation of Thin Tubular Structures*, ECCV (2024). Published centreline-weighting method adapted in the mixed validation pilot. [Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9904_ECCV_2024_paper.php)
8. K. He et al., *Deep Residual Learning for Image Recognition*, CVPR (2016). ResNet features in the later DeepCrack-only models. [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
9. A. Kirillov et al., *PointRend: Image Segmentation as Rendering*, CVPR (2020). Motivation for combining fine and coarse features sampled at image points. The project used its own residual correction head and sampling schedule. [Paper](https://openaccess.thecvf.com/content_CVPR_2020/html/Kirillov_PointRend_Image_Segmentation_As_Rendering_CVPR_2020_paper.html)
10. T.-Y. Lin et al., *Feature Pyramid Networks for Object Detection*, CVPR (2017). Top-down fusion and lateral features adapted to the final crack-segmentation decoder. [Paper](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html)
