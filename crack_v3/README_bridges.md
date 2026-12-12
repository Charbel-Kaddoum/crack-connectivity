# False-bridge test on the transfer sets (no training)

Unzip **into `crack_v3`** (next to `common.py`, `sites.py`, `post_v7.py`, `ext\`, `runs_v3\`). Open `bridges_runs.ipynb`.

| Step | What | Hardware | Time |
|---|---|---|---|
| 1 propose | Candidate pairs from the **reference masks only** on CRKWH100 + CrackLS315 (+ LSU iPhone with `--lsu`); review sheets + CSV | CPU, all cores | a few minutes |
| 2 label | You: `separate` / `same` / `unsure` in `bridges\separation_review.csv`, top to bottom, stop at ~50+ separate | you | your time |
| 3 freeze | `bridges\bridge_sites_frozen.json` with SHA-256 | CPU | seconds |
| 3b fill maps | `predict_v2_bridges.py` (v2 models) + `predict_missing_bridges.py` (R34 + SRec, R34 + DINOv2 on LSU): every model gets a map for every site image | GPU | ~5-10 min |
| 4 score | False bridges + broken paths per frozen model, paired bootstrap, gallery | CPU | 1-3 minutes |

**GPU:** only step 3b (the v2 models were never run on LSU). Every other model already has saved 4-view probability maps for
CRKWH100 and CrackLS315 (`runs_v3\<run>\probs_fresh_*_tta.npz`) and for LSU (`results_sealed_v7\maps\`, read only).
The work left is connected-component geometry on masks, which is CPU code; step 1 uses all your CPU cores.

**Review sheets** look exactly like your DeepCrack ones (sheet_12 ... sheet_25): photo | crack A (cyan) / crack B (orange),
other pieces grey | reference in green on the photo, 120 x 120 px, anchor circles. One change: these sets annotate 1-px
centre-lines, which vanish at that size, so the reference lines in panels 2-3 are drawn 1 px thicker. The CSV has
`photo_path` and `mask_path` for every candidate so you can open the full image.

**Order of candidates** (fixed by reference geometry and a seeded shuffle, never by any model, so stopping early is fair):
P1 side-side, P2 tip-side with gap >= 10 px and the tip not pointing at the other crack, P3 other tip-side,
P4 tip-tip not collinear. Collinear tip-tip pairs (almost always one crack with an annotation gap) are left out.

**Models** (frozen thresholds from results_v7 / v6 / v5 / v4): v2 Baseline U-Net, v2 Baseline + closing 7x7, v2 Baseline + soft-clDice (all 3 seeds, frozen v2 thresholds/closing), plain R34, R34 + Skeleton Recall, ens_r34 (v6 pick),
ens_mix_adabn (v7 pick), R34 + DINOv2. Step 3b fills the maps that were missing, so every model is scored on every site; score_bridges.py prints COMPLETE when it is.
LSU is the v7 sealed set: the extra maps on it are for this bridge measurement only.

**Hygiene:** labels are a measurement only, never used for a choice. Do not look at any prediction of these images
before freezing. Scoring blocks re-freezing. The sealed one-shot scoring is not re-run or touched.

Outputs in `results_bridges\`: `table_bridges.md`, `summary_bridges.csv`, `paired_bridges.csv`, `per_site.csv`,
`fig_bridges_tradeoff.png/.pdf`, `gallery_bridges_XX.png`.
Tested end to end on synthetic data (CPU), including the LSU recipe rebuild and all guards.

`show_bridges.py` (cell 5): one row per site, photo | reference | each model's prediction in red with what happened in words.

**Detection rule (Dec 12, final):** main tables use the CENTRE-LINE rule: inside the 120 px review window each reference crack is reduced to its centre-line; it counts as found if >= 50% of that centre-line (in the window, or within 25 px of the anchor, i.e. next to the gap) has prediction within (local annotation half-width + 2 px). A pair is joined if one predicted component in the window comes within 2 px of both pieces. Continuity anchors are widened to half-width + 2 px. The first ANCHOR rule is kept as `*_anchor_rule.*`, and a STRICT centre-line variant without the 25 px clause as `*_strict_rule.*` (sensitivity check). (A pixel-coverage version, tried once, failed on LSU's wide annotations, because thin correct predictions never cover half of a wide mask, so it was replaced.)
