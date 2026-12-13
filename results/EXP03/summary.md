# EXP03 summary: ensemble of 5 models

- Date: 2026-12-13T01:11:35
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- Training time per seed (min): seed 0 18.6, seed 1 8.9, seed 2 9.4, seed 3 9.0, seed 4 9.1 (seed 0 trained in EXP01)
- Fold 9 halves and greedy order from EXP02; fold 10 not used

## Single models on all of fold 9 (macro AUROC)

| seed | all 8 | chest (V1-V6) | limb (I+II) | random 1 | random 4 |
|---|---|---|---|---|---|
| 0 | 0.9257 | 0.9062 | 0.8826 | 0.8379 | 0.9054 |
| 1 | 0.9264 | 0.9075 | 0.8849 | 0.8410 | 0.9063 |
| 2 | 0.9245 | 0.9063 | 0.8817 | 0.8374 | 0.9050 |
| 3 | 0.9263 | 0.9085 | 0.8883 | 0.8396 | 0.9079 |
| 4 | 0.9254 | 0.9064 | 0.8840 | 0.8390 | 0.9058 |
| mean ± std | 0.9256 ± 0.0007 | 0.9070 ± 0.0009 | 0.8843 ± 0.0023 | 0.8390 ± 0.0013 | 0.9061 ± 0.0010 |

## Temperatures (tune half)

seed 0 1.28, seed 1 1.27, seed 2 1.29, seed 3 1.28, seed 4 1.31, team 1.25

## Team vs single model (greedy order, test half)

| leads | team AUROC | single AUROC (mean ± std) | team F1 | single F1 (mean ± std) | team exact match |
|---|---|---|---|---|---|
| 2 | 0.9051 | 0.9007 ± 0.0015 | 0.7099 | 0.6883 ± 0.0146 | 0.5537 |
| 3 | 0.9243 | 0.9198 ± 0.0010 | 0.7268 | 0.7149 ± 0.0123 | 0.5895 |
| 4 | 0.9290 | 0.9248 ± 0.0008 | 0.7315 | 0.7204 ± 0.0062 | 0.5989 |
| 8 | 0.9329 | 0.9292 ± 0.0010 | 0.7538 | 0.7393 ± 0.0058 | 0.6243 |

Mean macro AUROC over all 255 lead sets: team 0.9090, single 0.9044 ± 0.0013

## How well each signal spots wrong answers (AUROC, test half)

| lead set | share wrong | disagreement | 1 - new confidence (team) | 1 - old confidence (team) |
|---|---|---|---|---|
| all 8 leads | 0.3757 | 0.7783 | 0.8082 | 0.8147 |
| greedy 2 leads | 0.4463 | 0.7711 | 0.7974 | 0.8080 |
| greedy 3 leads | 0.4105 | 0.7858 | 0.8193 | 0.8330 |
| greedy 4 leads | 0.4011 | 0.7824 | 0.8228 | 0.8226 |

## Comparison at matched points (test half; ★ = best macro F1 in the group)

| match | target | method | value | cost | coverage | macro_auroc | macro_f1 | exact_match | best |
|---|---|---|---|---|---|---|---|---|---|
| same cost | 2.0000 | A seed 0 (2 leads) |  | 2.0000 | 1.0000 | 0.8988 | 0.6922 | 0.5179 |  |
| same cost | 2.0000 | A team (2 leads) |  | 2.0000 | 1.0000 | 0.9051 | 0.7099 | 0.5537 | ★ |
| same cost | 2.0000 | C2 C-old-single | 0.6100 | 1.9831 | 1.0000 | 0.8910 | 0.6888 | 0.5603 |  |
| same cost | 2.0000 | C2 C-new-single | 0.1800 | 2.0254 | 1.0000 | 0.8935 | 0.6996 | 0.5697 |  |
| same cost | 2.0000 | C2 C-new-team | 0.1800 | 1.9407 | 1.0000 | 0.8994 | 0.7048 | 0.5885 |  |
| same cost | 2.0000 | C2 C-dis-team | 0.0750 | 2.0330 | 1.0000 | 0.8928 | 0.6898 | 0.5556 |  |
| same cost | 3.0000 | A seed 0 (3 leads) |  | 3.0000 | 1.0000 | 0.9194 | 0.7257 | 0.5800 |  |
| same cost | 3.0000 | A team (3 leads) |  | 3.0000 | 1.0000 | 0.9243 | 0.7268 | 0.5895 | ★ |
| same cost | 3.0000 | C2 C-old-single | 0.6800 | 2.9783 | 1.0000 | 0.9043 | 0.7115 | 0.5989 |  |
| same cost | 3.0000 | C2 C-new-single | 0.2900 | 2.9454 | 1.0000 | 0.9024 | 0.7123 | 0.5942 |  |
| same cost | 3.0000 | C2 C-new-team | 0.3000 | 2.8804 | 1.0000 | 0.9058 | 0.7231 | 0.6130 |  |
| same cost | 3.0000 | C2 C-dis-team | 0.0600 | 2.9388 | 1.0000 | 0.9041 | 0.7130 | 0.5904 |  |
| same cost | 4.0000 | A seed 0 (4 leads) |  | 4.0000 | 1.0000 | 0.9255 | 0.7270 | 0.5913 |  |
| same cost | 4.0000 | A team (4 leads) |  | 4.0000 | 1.0000 | 0.9290 | 0.7315 | 0.5989 |  |
| same cost | 4.0000 | C2 C-old-single | 0.7500 | 3.8814 | 1.0000 | 0.9107 | 0.7210 | 0.6111 |  |
| same cost | 4.0000 | C2 C-new-single | 0.4300 | 3.9831 | 1.0000 | 0.9102 | 0.7253 | 0.6045 |  |
| same cost | 4.0000 | C2 C-new-team | 0.4400 | 3.8644 | 1.0000 | 0.9152 | 0.7347 | 0.6205 | ★ |
| same cost | 4.0000 | C2 C-dis-team | 0.0500 | 3.8230 | 1.0000 | 0.9116 | 0.7221 | 0.6036 |  |
| same coverage | 0.9000 | B seed 0 + old confidence |  | 8.0000 | 0.9153 | 0.9327 | 0.7457 | 0.6399 |  |
| same coverage | 0.9000 | B team + new confidence |  | 8.0000 | 0.9049 | 0.9355 | 0.7646 | 0.6660 | ★ |
| same coverage | 0.9000 | B team + disagreement |  | 8.0000 | 0.9153 | 0.9378 | 0.7605 | 0.6512 |  |
| same coverage | 0.9000 | C1 C-old-single | 0.6500 | 2.5603 | 0.9011 | 0.9013 | 0.7046 | 0.6228 |  |
| same coverage | 0.9000 | C1 C-new-single | 0.2500 | 2.5857 | 0.9171 | 0.8979 | 0.7088 | 0.6211 |  |
| same coverage | 0.9000 | C1 C-new-team | 0.2600 | 2.5734 | 0.9115 | 0.9011 | 0.7137 | 0.6384 |  |
| same coverage | 0.9000 | C1 C-dis-team | 0.0750 | 2.0330 | 0.9087 | 0.8939 | 0.6870 | 0.5855 |  |
| same coverage | 0.8000 | B seed 0 + old confidence |  | 8.0000 | 0.8277 | 0.9340 | 0.7456 | 0.6871 |  |
| same coverage | 0.8000 | B team + new confidence |  | 8.0000 | 0.8305 | 0.9390 | 0.7780 | 0.6973 | ★ |
| same coverage | 0.8000 | B team + disagreement |  | 8.0000 | 0.8004 | 0.9414 | 0.7680 | 0.6882 |  |
| same coverage | 0.8000 | C1 C-old-single | 0.7100 | 3.3578 | 0.8004 | 0.9066 | 0.7155 | 0.7035 |  |
| same coverage | 0.8000 | C1 C-new-single | 0.3500 | 3.4200 | 0.8051 | 0.9021 | 0.7191 | 0.6854 |  |
| same coverage | 0.8000 | C1 C-new-team | 0.3500 | 3.2618 | 0.8117 | 0.9048 | 0.7244 | 0.6903 |  |
| same coverage | 0.8000 | C1 C-dis-team | 0.0600 | 2.9388 | 0.8023 | 0.9034 | 0.7068 | 0.6561 |  |

## Answers to the three questions

- Q1, 8 leads: team AUROC 0.9329 vs 0.9292 ± 0.0010 (gain +0.0038, larger than the single-model std); F1 0.7538 vs 0.7393 ± 0.0058 (gain +0.0145, larger than the single-model std).
- Q1, 3 leads: team AUROC 0.9243 vs 0.9198 ± 0.0010 (gain +0.0045, larger than the single-model std); F1 0.7268 vs 0.7149 ± 0.0123 (gain +0.0119, within noise (not larger than the std)).
- Q2: with all 8 leads, AUROC for spotting wrong answers: disagreement 0.778, new confidence 0.808, old confidence 0.815. Mean disagreement goes from 0.058 (1 lead) to 0.068 (8 leads).
- Q3, about 2 leads: NO, the best C2 is C2 C-new-team (F1 0.7048, cost 1.94); the best A is A team (2 leads) (F1 0.7099).
- Q3, about 3 leads: NO, the best C2 is C2 C-new-team (F1 0.7231, cost 2.88); the best A is A team (3 leads) (F1 0.7268).
- Q3, about 4 leads: YES, C2 C-new-team (F1 0.7347, cost 3.86) beats the best A, A team (4 leads) (F1 0.7315).

## The bar for the agent (EXP04)

- **Best A** (fixed greedy order): A team (mean macro F1 0.7227 at 2/3/4 leads)
- **Best B** (all 8 leads + abstain): B team + new confidence (mean macro F1 0.7713 at 90%/80% coverage)
- **Best C2** (stop when sure, full coverage): C2 C-new-team (mean macro F1 0.7209 at 2/3/4 leads)
- **Best C1** (stop when sure, else abstain): C1 C-new-team (mean macro F1 0.7191 at 90%/80% coverage)
