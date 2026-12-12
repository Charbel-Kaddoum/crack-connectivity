# v6: sealed test sets + three cheap ideas (Dec 10)

Unzip into `crack_v3` (next to the v4/v5 files; needs `score_v4.py`, `metrics_x.py`, `prepare_external.py`).
Open `v6_runs.ipynb` and run the cells in order.

## Why the order matters
DeepCrack test, CRKWH100 and CrackLS315 have guided choices since v4, so from now on they are
**development** sets. Two new sets are **sealed** before any v6 training and scored once at the very end:

| Sealed set | What | Preprocessing (fixed now) |
|---|---|---|
| Stone331 (Zou et al. 2019) | 331 stone-surface photos, 512x512, thin labels | native size; pixels outside the stone-area mask ignored |
| Özgenel concrete (METU, CC BY 4.0) | 458 phone photos of concrete, 4032x3024 | resized once to long side 1024 px; mask kept where >= 25% crack |

Both live in `ext_sealed/` with their own index, so no v4/v5/v6 script can read them by accident.

## GPU chain (`run_v6.py`, about 4.5 h)
1. **Ensembles, no training:** `ens_r34` (3 seeds averaged), `ens_r34_dg`, and blends
   alpha * ens_r34 + (1 - alpha) * ens_r34_dg for alpha = 0.25 / 0.50 / 0.75. Maps are averaged before thresholding.
2. **Training, seeds 42-44:**
   * `r34_hard`: plain R34, crop mix 40% random / 20% crack / 20% thin (<= 3 px) or low-contrast crack /
     20% hard background (dark line-like texture >= 10 px from any crack). From training images only, no
     out-of-fold mining. (`train_v6.py --sample hard`)
   * `r34_srec025`: plain R34 + Skeleton Recall at weight 0.25. It runs on the plain R34, not on DG:
     DG costs 6 tol-F1 on CrackLS315, and the question is whether a lighter weight keeps SRec's fewer
     breaks without its extra merges.
3. **Ensembles** of the new arms.

## Choosing the candidate (`select_final.py`, rule fixed before the runs)
1. Blend weight alpha: best DeepCrack **validation** Dice at its own threshold (alpha = 1, 0.75, 0.5, 0.25, 0).
2. Candidates: r34_hard, r34_srec025, ens_r34, the chosen blend, ens_r34_hard, ens_r34_srec025.
3. Guard: validation Dice no more than 1.0 point below the plain R34's.
4. Highest mean tol-F1 over CRKWH100 + CrackLS315 wins. `--candidate X --reason "..."` overrides, and the override is recorded.

`frozen_final.json` lists three models: plain R34 (v3 primary), R34 + DG, and the candidate, with
thresholds and checkpoint SHA-256 hashes, plus the hash of the sealed index.

## Sealed scoring (`score_sealed.py`, once)
Checks every hash, predicts 4-view maps, and applies the frozen thresholds (zero-shot from DeepCrack validation).
Reports tol-F1 (primary), skeleton tol-F1, clDice, strict Dice and AP, with paired bootstrap CIs against the plain R34.
A second run is refused. `--rerun-after-bug "reason"` exists only for real bugs and is logged in `SCORED.json`.

## Tested
A CPU smoke test on fake data ran every step end to end: sealing, ensembles, training both arms,
scoring, freezing and sealed scoring. It also checked the guards: a second sealed run is refused, and so are
re-freezing and re-sealing after the freeze. Not tested: real GPU timing and memory. r34_hard should cost
about the same as a plain run, plus about 1 min of start-up feature computation.
