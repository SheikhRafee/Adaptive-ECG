# EXP02 summary: baselines

- Date: 2026-12-11T15:04:00
- Model: results/EXP01/model.pt (no new training)
- Fold 9 split by patient: tune half 1094 records, test half 1062 records (fold 10 not used)
- Sanity check: macro AUROC all 8 leads on fold 9 = 0.9257

## Calibration (test half)

T = 1.28 (chosen on the tune half)

| lead sets | ECE before | ECE after |
|---|---|---|
| all 8 leads | 0.0359 | 0.0143 |
| 1 lead (mean of 8 single leads) | 0.0236 | 0.0286 |
| all 255 lead sets | 0.0321 | 0.0113 |

## Class thresholds (tune half, best F1)

NORM 0.44, MI 0.34, STTC 0.38, CD 0.29, HYP 0.30

## Greedy lead order (tune half)

V5 → V1 → II → I → V2 → V3 → V6 → V4

## Comparison at matched points (test half)

| match | target | method | tau | cost | coverage | macro_auroc | macro_f1 | exact_match |
|---|---|---|---|---|---|---|---|---|
| same cost | 2.0000 | A greedy (2 leads) |  | 2.0000 | 1.0000 | 0.8988 | 0.6922 | 0.5179 |
| same cost | 2.0000 | C2 stop when sure | 0.6100 | 1.9831 | 1.0000 | 0.8910 | 0.6888 | 0.5603 |
| same cost | 3.0000 | A greedy (3 leads) |  | 3.0000 | 1.0000 | 0.9194 | 0.7257 | 0.5800 |
| same cost | 3.0000 | C2 stop when sure | 0.6800 | 2.9783 | 1.0000 | 0.9043 | 0.7115 | 0.5989 |
| same cost | 4.0000 | A greedy (4 leads) |  | 4.0000 | 1.0000 | 0.9255 | 0.7270 | 0.5913 |
| same cost | 4.0000 | C2 stop when sure | 0.7500 | 3.8814 | 1.0000 | 0.9107 | 0.7210 | 0.6111 |
| same coverage | 0.9000 | B all 8 + abstain |  | 8.0000 | 0.9153 | 0.9327 | 0.7457 | 0.6399 |
| same coverage | 0.9000 | C1 stop when sure, else abstain | 0.6500 | 2.5603 | 0.9011 | 0.9013 | 0.7046 | 0.6228 |
| same coverage | 0.8000 | B all 8 + abstain |  | 8.0000 | 0.8277 | 0.9340 | 0.7456 | 0.6871 |
| same coverage | 0.8000 | C1 stop when sure, else abstain | 0.7100 | 3.3578 | 0.8004 | 0.9066 | 0.7155 | 0.7035 |

## What the numbers show

- Temperature scaling (T = 1.28) changed the ECE with all 8 leads from 0.0359 to 0.0143; the AUROC did not change (0.9298).
- The greedy lead order is V5, V1, II, I, V2, V3, V6, V4.
- At about 2 leads: A (greedy) macro F1 0.692 vs C2 macro F1 0.689 (C2 cost 1.98).
- At about 3 leads: A (greedy) macro F1 0.726 vs C2 macro F1 0.711 (C2 cost 2.98).
- At about 4 leads: A (greedy) macro F1 0.727 vs C2 macro F1 0.721 (C2 cost 3.88).
- At about 90% coverage: B macro F1 0.746 at cost 8 (coverage 0.915) vs C1 macro F1 0.705 at cost 2.56 (coverage 0.901).
- At about 80% coverage: B macro F1 0.746 at cost 8 (coverage 0.828) vs C1 macro F1 0.716 at cost 3.36 (coverage 0.800).
