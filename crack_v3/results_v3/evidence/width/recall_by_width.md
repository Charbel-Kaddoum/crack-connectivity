| Test set | Method | thin (<=3 px) | medium (3-7 px) | wide (>7 px) |
|---|---|---|---|---|
| DeepCrack test | v2 baseline | 72.8 ± 0.7 (n=45383) | 91.6 ± 1.2 (n=59785) | 82.0 ± 3.8 (n=91569) |
| DeepCrack test | v2 soft-clDice | 72.0 ± 1.2 (n=45383) | 90.8 ± 0.2 (n=59785) | 82.9 ± 2.0 (n=91569) |
| DeepCrack test | v3 r34 4-view (primary) | 82.2 ± 1.4 (n=45383) | 96.1 ± 0.2 (n=59785) | 94.0 ± 0.2 (n=91569) |
| DeepCrack test | v3 ext-pretrain 4-view * | 84.7 ± 3.2 (n=45383) | 96.9 ± 0.6 (n=59785) | 96.4 ± 0.1 (n=91569) |
| CRKWH100 (fresh) | v2 baseline | 17.1 ± 4.2 (n=93578) | n/a | n/a |
| CRKWH100 (fresh) | v2 soft-clDice | 19.6 ± 4.9 (n=93578) | n/a | n/a |
| CRKWH100 (fresh) | v3 r34 4-view (primary) | 53.0 ± 3.1 (n=93578) | n/a | n/a |
| CRKWH100 (fresh) | v3 ext-pretrain 4-view * | 48.7 ± 3.6 (n=93578) | n/a | n/a |
| CrackLS315 (fresh) | v2 baseline | 8.3 ± 1.7 (n=209201) | n/a | n/a |
| CrackLS315 (fresh) | v2 soft-clDice | 9.2 ± 1.2 (n=209201) | n/a | n/a |
| CrackLS315 (fresh) | v3 r34 4-view (primary) | 35.3 ± 2.8 (n=209201) | n/a | n/a |
| CrackLS315 (fresh) | v3 ext-pretrain 4-view * | 29.8 ± 4.1 (n=209201) | n/a | n/a |

Centre-line recall (%): share of reference skeleton pixels within 2 px of a predicted pixel, per width bin; n = reference skeleton pixels in the bin. Mean ± sd over seeds; frozen thresholds.
