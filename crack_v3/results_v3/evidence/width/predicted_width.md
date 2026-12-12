| Test set | Method | Annotated width of found cracks (median px) | Width the model draws there (median px) |
|---|---|---|---|
| DeepCrack test | v2 baseline | 7.0 | 5.9 |
| DeepCrack test | v2 soft-clDice | 7.0 | 6.5 |
| DeepCrack test | v3 r34 4-view (primary) | 7.0 | 7.0 |
| DeepCrack test | v3 ext-pretrain 4-view * | 7.0 | 7.0 |
| CRKWH100 (fresh) | v2 baseline | 1.0 | 2.6 |
| CRKWH100 (fresh) | v2 soft-clDice | 1.0 | 3.2 |
| CRKWH100 (fresh) | v3 r34 4-view (primary) | 1.0 | 3.0 |
| CRKWH100 (fresh) | v3 ext-pretrain 4-view * | 1.0 | 3.0 |
| CrackLS315 (fresh) | v2 baseline | 1.0 | 1.6 |
| CrackLS315 (fresh) | v2 soft-clDice | 1.0 | 3.0 |
| CrackLS315 (fresh) | v3 r34 4-view (primary) | 1.0 | 2.2 |
| CrackLS315 (fresh) | v3 ext-pretrain 4-view * | 1.0 | 2.6 |

Only crack pieces the model found (within 2 px) are measured, so this isolates width disagreement from misses.
