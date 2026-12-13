# EXP04 summary: the assistant (agent)

- Date: 2026-12-13T02:10:01
- CPU only; team of 5 from EXP03 (never retrained); fold 9 halves from EXP02; fold 10 not used

## Sanity check against EXP03 (test half)

| target | method | F1 here | F1 EXP03 | max diff |
|---|---|---|---|---|
| 2.000000 | A team (2 leads) | 0.709917 | 0.709917 | 0.000000 |
| 3.000000 | A team (3 leads) | 0.726790 | 0.726790 | 0.000000 |
| 4.000000 | A team (4 leads) | 0.731456 | 0.731456 | 0.000000 |
| 0.900000 | B team + new confidence | 0.764639 | 0.764639 | 0.000000 |
| 0.800000 | B team + new confidence | 0.778044 | 0.778044 | 0.000000 |
| 3.000000 | C2 C-new-team | 0.723102 | 0.723102 | 0.000000 |

## Helper checks (test half)

- Spearman, guessed vs true gain: 0.176
- Spotting wrong answers with all 8 leads (AUROC): risk helper 0.795, new confidence 0.808, disagreement 0.778; risk helper over all lead sets 0.809
- Helper training time (min): value (full) 1.8, risk 0.6, value (blind) 1.3, value (no-dis) 1.7
- Per-class greedy orders (Worry-first): NORM: V5 → II → I → V1 → V6 → V3 → V2 → V4; MI: V5 → V2 → II → I → V1 → V3 → V4 → V6; STTC: V5 → I → II → V1 → V6 → V3 → V2 → V4; CD: V5 → V1 → II → V2 → V6 → I → V3 → V4; HYP: V5 → V1 → I → V3 → II → V4 → V6 → V2

## Test 1: lead choice (same number of leads, full coverage)

| k | method | macro_auroc | macro_f1 | exact_match | F1 diff vs A team [95% CI] |
|---|---|---|---|---|---|
| 2 | A team | 0.9051 | 0.7099 | 0.5537 |  |
| 2 | Agent-full-k | 0.9069 | 0.7034 | 0.5574 | -0.0065 [-0.0227, +0.0094] |
| 2 | Agent-blind-k | 0.9051 | 0.7099 | 0.5537 |  |
| 2 | Oracle-k (cheats) | 0.9653 | 0.8253 | 0.7090 |  |
| 3 | A team | 0.9243 | 0.7268 | 0.5895 |  |
| 3 | Agent-full-k | 0.9182 | 0.7141 | 0.5904 | -0.0127 [-0.0275, -0.0001] |
| 3 | Agent-blind-k | 0.9243 | 0.7268 | 0.5895 |  |
| 3 | Oracle-k (cheats) | 0.9785 | 0.8666 | 0.7787 |  |
| 4 | A team | 0.9290 | 0.7315 | 0.5989 |  |
| 4 | Agent-full-k | 0.9233 | 0.7231 | 0.5998 | -0.0084 [-0.0227, +0.0060] |
| 4 | Agent-blind-k | 0.9290 | 0.7315 | 0.5989 |  |
| 4 | Oracle-k (cheats) | 0.9807 | 0.8739 | 0.7891 |  |

## Test 2: stopping (one more lead where the method stopped)

| method | leads at stop | records | fixes | causes | net (fixes - causes) | fixes / causes |
|---|---|---|---|---|---|---|
| Agent-full (cost ~3) | 1 | 171 | 6 | 2 | 4 | 3.0000 |
| Agent-full (cost ~3) | 2 | 232 | 20 | 13 | 7 | 1.5385 |
| Agent-full (cost ~3) | 3 | 303 | 29 | 25 | 4 | 1.1600 |
| Agent-full (cost ~3) | 4 | 233 | 23 | 15 | 8 | 1.5333 |
| Agent-full (cost ~3) | 5 | 74 | 9 | 5 | 4 | 1.8000 |
| Agent-full (cost ~3) | 6 | 33 | 4 | 2 | 2 | 2.0000 |
| Agent-full (cost ~3) | 7 | 15 | 4 | 2 | 2 | 2.0000 |
| Agent-full (cost ~3) | all | 1061 | 95 | 64 | 31 | 1.4844 |
| A team (3 leads) | 3 | 1062 | 97 | 77 | 20 | 1.2597 |
| A team (3 leads) | all | 1062 | 97 | 77 | 20 | 1.2597 |
| C2 C-new-team (cost ~3, tau 0.30) | 1 | 508 | 33 | 20 | 13 | 1.6500 |
| C2 C-new-team (cost ~3, tau 0.30) | 2 | 154 | 26 | 13 | 13 | 2.0000 |
| C2 C-new-team (cost ~3, tau 0.30) | 3 | 107 | 2 | 1 | 1 | 2.0000 |
| C2 C-new-team (cost ~3, tau 0.30) | 4 | 52 | 0 | 4 | -4 | 0.0000 |
| C2 C-new-team (cost ~3, tau 0.30) | 5 | 50 | 0 | 1 | -1 | 0.0000 |
| C2 C-new-team (cost ~3, tau 0.30) | 6 | 22 | 0 | 0 | 0 |  |
| C2 C-new-team (cost ~3, tau 0.30) | 7 | 20 | 1 | 1 | 0 | 1.0000 |
| C2 C-new-team (cost ~3, tau 0.30) | all | 913 | 62 | 40 | 22 | 1.5500 |

## Test 3: abstaining by disease

| target | method | coverage | cost | cov_NORM | cov_MI | cov_STTC | cov_CD | cov_HYP | coverage gap (max - min) |
|---|---|---|---|---|---|---|---|---|---|
| 0.900 | B team + new confidence | 0.905 | 8.000 | 0.962 | 0.845 | 0.847 | 0.871 | 0.838 | 0.124 |
| 0.900 | C1 C-new-team | 0.911 | 2.573 | 0.973 | 0.868 | 0.827 | 0.871 | 0.794 | 0.179 |
| 0.900 | Agent-full + risk (cost ~3) | 0.895 | 2.973 | 0.954 | 0.868 | 0.835 | 0.858 | 0.743 | 0.211 |
| 0.900 | Agent-full + risk (cost ~4) | 0.907 | 3.902 | 0.964 | 0.868 | 0.831 | 0.875 | 0.779 | 0.185 |
| 0.900 | Agent-full + new confidence (cost ~3) | 0.911 | 2.973 | 0.968 | 0.857 | 0.859 | 0.887 | 0.838 | 0.130 |
| 0.800 | B team + new confidence | 0.831 | 8.000 | 0.931 | 0.755 | 0.739 | 0.742 | 0.735 | 0.195 |
| 0.800 | C1 C-new-team | 0.812 | 3.262 | 0.939 | 0.717 | 0.643 | 0.721 | 0.632 | 0.307 |
| 0.800 | Agent-full + risk (cost ~3) | 0.806 | 2.973 | 0.928 | 0.706 | 0.663 | 0.696 | 0.566 | 0.362 |
| 0.800 | Agent-full + risk (cost ~4) | 0.808 | 3.902 | 0.943 | 0.679 | 0.663 | 0.675 | 0.588 | 0.355 |
| 0.800 | Agent-full + new confidence (cost ~3) | 0.813 | 2.973 | 0.916 | 0.728 | 0.715 | 0.754 | 0.676 | 0.239 |

## Comparison at matched points (test half; ★ = best non-cheating macro F1 in the group)

| match | target | method | value | cost | coverage | macro_auroc | macro_f1 | exact_match | best |
|---|---|---|---|---|---|---|---|---|---|
| same cost | 2.0000 | A team |  | 2.0000 | 1.0000 | 0.9051 | 0.7099 | 0.5537 |  |
| same cost | 2.0000 | C2 C-new-team | 0.1800 | 1.9407 | 1.0000 | 0.8994 | 0.7048 | 0.5885 |  |
| same cost | 2.0000 | Worry-first | 0.1800 | 1.9322 | 1.0000 | 0.8984 | 0.7027 | 0.5932 |  |
| same cost | 2.0000 | Agent-blind | 0.1375 | 2.0000 | 1.0000 | 0.9051 | 0.7099 | 0.5537 |  |
| same cost | 2.0000 | Agent-no-dis | 0.1548 | 1.9746 | 1.0000 | 0.9083 | 0.7115 | 0.5791 |  |
| same cost | 2.0000 | Agent-full | 0.1490 | 2.0659 | 1.0000 | 0.9070 | 0.7117 | 0.5847 | ★ |
| same cost | 2.0000 | Agent-full-k | 2.0000 | 2.0000 | 1.0000 | 0.9069 | 0.7034 | 0.5574 |  |
| same cost | 2.0000 | Oracle-k (ceiling, cheats) | 2.0000 | 2.0000 | 1.0000 | 0.9653 | 0.8253 | 0.7090 |  |
| same cost | 3.0000 | A team |  | 3.0000 | 1.0000 | 0.9243 | 0.7268 | 0.5895 |  |
| same cost | 3.0000 | C2 C-new-team | 0.3000 | 2.8804 | 1.0000 | 0.9058 | 0.7231 | 0.6130 |  |
| same cost | 3.0000 | Worry-first | 0.3100 | 2.9586 | 1.0000 | 0.9049 | 0.7202 | 0.6121 |  |
| same cost | 3.0000 | Agent-blind | 0.0805 | 3.0000 | 1.0000 | 0.9243 | 0.7268 | 0.5895 |  |
| same cost | 3.0000 | Agent-no-dis | 0.0773 | 2.9859 | 1.0000 | 0.9170 | 0.7308 | 0.6045 | ★ |
| same cost | 3.0000 | Agent-full | 0.0783 | 2.9727 | 1.0000 | 0.9171 | 0.7276 | 0.6008 |  |
| same cost | 3.0000 | Agent-full-k | 3.0000 | 3.0000 | 1.0000 | 0.9182 | 0.7141 | 0.5904 |  |
| same cost | 3.0000 | Oracle-k (ceiling, cheats) | 3.0000 | 3.0000 | 1.0000 | 0.9785 | 0.8666 | 0.7787 |  |
| same cost | 4.0000 | A team |  | 4.0000 | 1.0000 | 0.9290 | 0.7315 | 0.5989 |  |
| same cost | 4.0000 | C2 C-new-team | 0.4400 | 3.8644 | 1.0000 | 0.9152 | 0.7347 | 0.6205 |  |
| same cost | 4.0000 | Worry-first | 0.4300 | 3.7674 | 1.0000 | 0.9120 | 0.7308 | 0.6186 |  |
| same cost | 4.0000 | Agent-blind | 0.0361 | 4.0000 | 1.0000 | 0.9290 | 0.7315 | 0.5989 |  |
| same cost | 4.0000 | Agent-no-dis | 0.0418 | 3.9736 | 1.0000 | 0.9242 | 0.7374 | 0.6083 | ★ |
| same cost | 4.0000 | Agent-full | 0.0429 | 3.9021 | 1.0000 | 0.9257 | 0.7347 | 0.6055 |  |
| same cost | 4.0000 | Agent-full-k | 4.0000 | 4.0000 | 1.0000 | 0.9233 | 0.7231 | 0.5998 |  |
| same cost | 4.0000 | Oracle-k (ceiling, cheats) | 4.0000 | 4.0000 | 1.0000 | 0.9807 | 0.8739 | 0.7891 |  |
| same coverage | 0.9000 | B team + new confidence | 0.0583 | 8.0000 | 0.9049 | 0.9355 | 0.7646 | 0.6660 | ★ |
| same coverage | 0.9000 | C1 C-new-team | 0.2600 | 2.5734 | 0.9115 | 0.9011 | 0.7137 | 0.6384 |  |
| same coverage | 0.9000 | Worry-first (C1 style) | 0.2600 | 2.5895 | 0.9030 | 0.8981 | 0.7104 | 0.6423 |  |
| same coverage | 0.9000 | Agent-full + risk (cost ~3) | 0.8346 | 2.9727 | 0.8955 | 0.9208 | 0.7251 | 0.6551 |  |
| same coverage | 0.9000 | Agent-full + risk (cost ~4) | 0.8378 | 3.9021 | 0.9068 | 0.9291 | 0.7316 | 0.6521 |  |
| same coverage | 0.9000 | Agent-full + new confidence (cost ~3) | 0.0557 | 2.9727 | 0.9105 | 0.9166 | 0.7172 | 0.6215 |  |
| same coverage | 0.8000 | B team + new confidence | 0.1318 | 8.0000 | 0.8305 | 0.9390 | 0.7780 | 0.6973 | ★ |
| same coverage | 0.8000 | C1 C-new-team | 0.3500 | 3.2618 | 0.8117 | 0.9048 | 0.7244 | 0.6903 |  |
| same coverage | 0.8000 | Worry-first (C1 style) | 0.3500 | 3.2476 | 0.8079 | 0.9018 | 0.7282 | 0.6888 |  |
| same coverage | 0.8000 | Agent-full + risk (cost ~3) | 0.6925 | 2.9727 | 0.8060 | 0.9189 | 0.7205 | 0.6963 |  |
| same coverage | 0.8000 | Agent-full + risk (cost ~4) | 0.6851 | 3.9021 | 0.8079 | 0.9303 | 0.7348 | 0.7016 |  |
| same coverage | 0.8000 | Agent-full + new confidence (cost ~3) | 0.1279 | 2.9727 | 0.8126 | 0.9219 | 0.7409 | 0.6732 |  |

### Paired bootstrap 95% intervals (macro F1 difference, by patient)

| match | target | method | F1 diff [95% CI] |
|---|---|---|---|
| same cost | 2.0000 | Agent-full | vs A team +0.0018 [-0.0162, +0.0182]; vs C2 +0.0068 [-0.0118, +0.0228] |
| same cost | 3.0000 | Agent-full | vs A team +0.0008 [-0.0148, +0.0159]; vs C2 +0.0045 [-0.0143, +0.0232] |
| same cost | 4.0000 | Agent-full | vs A team +0.0032 [-0.0120, +0.0180]; vs C2 -0.0000 [-0.0174, +0.0157] |
| same coverage | 0.9000 | Agent-full + risk (cost ~3) | vs B team -0.0396 [-0.0636, -0.0179] |
| same coverage | 0.9000 | Agent-full + risk (cost ~4) | vs B team -0.0330 [-0.0558, -0.0126] |
| same coverage | 0.8000 | Agent-full + risk (cost ~3) | vs B team -0.0575 [-0.0871, -0.0298] |
| same coverage | 0.8000 | Agent-full + risk (cost ~4) | vs B team -0.0433 [-0.0674, -0.0188] |

## Answers

- 1. Lead choice, 2 leads: Agent-full-k F1 0.7034 vs A team 0.7099 (does not beat A team; difference -0.0065 [-0.0227, +0.0094], interval includes 0 or is below); Agent-blind-k 0.7099 (does not beat A team).
- 1. Lead choice, 3 leads: Agent-full-k F1 0.7141 vs A team 0.7268 (does not beat A team; difference -0.0127 [-0.0275, -0.0001], interval includes 0 or is below); Agent-blind-k 0.7268 (does not beat A team).
- 1. Lead choice, 4 leads: Agent-full-k F1 0.7231 vs A team 0.7315 (does not beat A team; difference -0.0084 [-0.0227, +0.0060], interval includes 0 or is below); Agent-blind-k 0.7315 (does not beat A team).
- 2. Stopping, one more lead: Agent-full (cost ~3): fixes 95, causes 64 (net +31, 1061 records); A team (3 leads): fixes 97, causes 77 (net +20, 1062 records); C2 C-new-team (cost ~3, tau 0.30): fixes 62, causes 40 (net +22, 913 records).
- 3. Abstaining at ~90% coverage, class coverage gap: B team + new confidence 0.124, C1 C-new-team 0.179, Agent-full + risk (cost ~3) 0.211, Agent-full + risk (cost ~4) 0.185, Agent-full + new confidence (cost ~3) 0.130.
- 3. Abstaining at ~80% coverage, class coverage gap: B team + new confidence 0.195, C1 C-new-team 0.307, Agent-full + risk (cost ~3) 0.362, Agent-full + risk (cost ~4) 0.355, Agent-full + new confidence (cost ~3) 0.239.
- 4. Same cost ~2: Agent-full F1 0.7117 (cost 2.07) vs A team 0.7099 and C2 C-new-team 0.7048; vs A team +0.0018 [-0.0162, +0.0182]; vs C2 +0.0068 [-0.0118, +0.0228].
- 4. Same cost ~3: Agent-full F1 0.7276 (cost 2.97) vs A team 0.7268 and C2 C-new-team 0.7231; vs A team +0.0008 [-0.0148, +0.0159]; vs C2 +0.0045 [-0.0143, +0.0232].
- 4. Same cost ~4: Agent-full F1 0.7347 (cost 3.90) vs A team 0.7315 and C2 C-new-team 0.7347; vs A team +0.0032 [-0.0120, +0.0180]; vs C2 -0.0000 [-0.0174, +0.0157].
- 4. Same coverage ~90%: Agent-full + risk (cost ~3) F1 0.7251 with 2.97 leads vs B team 0.7646 with 8 leads; vs B team -0.0396 [-0.0636, -0.0179].
- 4. Same coverage ~90%: Agent-full + risk (cost ~4) F1 0.7316 with 3.90 leads vs B team 0.7646 with 8 leads; vs B team -0.0330 [-0.0558, -0.0126].
- 4. Same coverage ~80%: Agent-full + risk (cost ~3) F1 0.7205 with 2.97 leads vs B team 0.7780 with 8 leads; vs B team -0.0575 [-0.0871, -0.0298].
- 4. Same coverage ~80%: Agent-full + risk (cost ~4) F1 0.7348 with 3.90 leads vs B team 0.7780 with 8 leads; vs B team -0.0433 [-0.0674, -0.0188].
- 5. Disagreement features, cost ~2: Agent-full F1 0.7117 vs Agent-no-dis 0.7115.
- 5. Disagreement features, cost ~3: Agent-full F1 0.7276 vs Agent-no-dis 0.7308.
- 5. Disagreement features, cost ~4: Agent-full F1 0.7347 vs Agent-no-dis 0.7374.
- 6. Room left, 2 leads: Agent-full-k F1 0.7034 vs Oracle-k (cheats) 0.8253.
- 6. Room left, 3 leads: Agent-full-k F1 0.7141 vs Oracle-k (cheats) 0.8666.
- 6. Room left, 4 leads: Agent-full-k F1 0.7231 vs Oracle-k (cheats) 0.8739.
