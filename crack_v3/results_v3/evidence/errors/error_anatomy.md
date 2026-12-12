| Test set | Method | FP that are boundary | FN that are boundary | Spurious FP px | Missed-crack FN px | Spurious pieces |
|---|---|---|---|---|---|---|
| DeepCrack test | v2 baseline | 41 % | 33 % | 136,132 | 424,679 | 1766 |
| DeepCrack test | v2 soft-clDice | 44 % | 31 % | 129,688 | 418,973 | 829 |
| DeepCrack test | v3 r34 4-view (primary) | 56 % | 45 % | 108,870 | 197,425 | 498 |
| DeepCrack test | v3 ext-pretrain 4-view * | 57 % | 51 % | 114,616 | 147,160 | 523 |
| CRKWH100 (fresh) | v2 baseline | 3 % | 3 % | 1,028,841 | 77,673 | 462 |
| CRKWH100 (fresh) | v2 soft-clDice | 4 % | 3 % | 1,293,965 | 75,315 | 389 |
| CRKWH100 (fresh) | v3 r34 4-view (primary) | 89 % | 10 % | 12,893 | 44,006 | 53 |
| CRKWH100 (fresh) | v3 ext-pretrain 4-view * | 90 % | 9 % | 10,988 | 48,032 | 30 |
| CrackLS315 (fresh) | v2 baseline | 7 % | 2 % | 387,328 | 191,849 | 1059 |
| CrackLS315 (fresh) | v2 soft-clDice | 6 % | 2 % | 616,252 | 189,893 | 730 |
| CrackLS315 (fresh) | v3 r34 4-view (primary) | 74 % | 7 % | 52,044 | 135,438 | 236 |
| CrackLS315 (fresh) | v3 ext-pretrain 4-view * | 70 % | 5 % | 54,903 | 146,816 | 155 |

Boundary = within 2 px of the other mask, i.e. a width/edge disagreement rather than a wrong or missed crack. Pixel counts summed over the test set, mean over seeds.
