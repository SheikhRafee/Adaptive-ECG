# EXP05: Broken photos. Missing and noisy leads

This is a plan for Claude Code. Build **two notebooks** from scratch and run them step by step.
Stop and tell the user if any step fails.

- **Part 1 (GPU):** `experiments/EXP05a_noise_logits.ipynb`. Makes the noisy leads and asks the team about them.
- **Part 2 (CPU):** `experiments/EXP05b_trouble_tests.ipynb`. Runs all the assistants on the broken photos and compares them.

Part 2 needs the files from Part 1. Run Part 1 fully first.

## Goal
In EXP04 the assistant (agent) only **tied** the fixed checklist (A) on clean recordings.
A checklist always asks for the same leads, even when a lead is missing or noisy. The assistant can react.
So in EXP05 we break some leads on purpose and test:

1. **How much does each kind of trouble hurt** each method (and one student vs the team)?
2. With the **same number of leads**, does the assistant beat the checklist **and** a simple "throw away a noisy lead" rule?
3. When we pass patients to a human, do we **catch the broken recordings**? Is it still **fair** across the 5 diseases?
4. Can the noise-aware assistant handle a **kind of noise it never saw** in practice?

The models (the team of 5) are **never retrained**. Temperature and thresholds stay as in EXP03.

## The story (put this in the first markdown cell of both notebooks, in simple words)
- The leads are **photos** of the heart. The team of 5 models is a **team of students**. The assistant is a **helper** who asks for photos.
- **Missing photo:** a wire fell off. Everyone can see this **before** starting, so nobody asks for that photo. It costs nothing.
- **Noisy (blurry) photo:** the wire moved, the patient's muscles shook, or the baseline wandered.
  You only see this **after** you take the photo. So taking it still **costs 1**, even if you throw it away.
- The checklist (A) asks for photos in the same order for everyone. The assistant can skip or throw away bad photos.
- A simple **quality check** gives each photo a score for "how blurry it looks". Every method may use it.

## Words used in this plan (explain them in the notebooks too)
- **Scenario**: one kind of trouble, applied to every fold 9 record with a fixed random seed.
- **SNR (signal-to-noise ratio)** in dB: how strong the heart signal is compared with the noise. 6 dB = mild (signal 4× stronger than noise in power), 0 dB = strong (equal power), -6 dB = severe (noise 4× stronger), -12 dB = extreme (noise 16× stronger).
- **NSTDB**: the MIT-BIH Noise Stress Test Database on PhysioNet. Real ECG noise recordings: `bw` (baseline wander), `ma` (muscle artifact), `em` (electrode motion). Free, a few MB.
- **Quality scores**: 3 simple numbers per lead that grow when a lead is noisy (defined in Part 1, step 6).
- **Flag / drop rule**: a small noise detector (Part 1 step 6) gives each lead a score. A lead is **flagged** if its score is above a bar that flags only 3% of **clean** tune leads. A flagged lead is **dropped** (hidden from the team, as if missing), but its cost still counts.
- **Cost**: number of photos **taken**, including dropped ones. Missing leads are never taken and cost 0.
- Everything else (team probabilities, thresholds, new confidence, disagreement, loss, gain, value helper, risk helper, λ, ρ, τ, OOF, coverage, macro AUROC, macro F1) is as in EXP04.

## Rules (must follow)
1. **Do not use the old code.** Do not import, run or copy from `src/`, `analysis/` or `cache/`.
2. **Never use fold 10.** Do not load it.
3. Same **tune / test halves** (`results/EXP02/fold9_split.csv`). Everything we learn or choose uses the **tune half only**. Every reported number comes from the **test half**.
4. Use the **team** (5 seeds, mean of logits, T = 1.25 and thresholds from EXP03). Do not refit T or thresholds. The single student (seed 0) is used only in the "one student vs team" check.
5. **Practice noise vs exam noise:** each NSTDB recording is cut in half by time. Tune records get noise only from the **first half**, test records only from the **second half**.
6. The noise detector learns from the **tune half with practice noise only**. Its bar is set so that 3% of **clean tune** leads are flagged. Never use the test half or exam noise for it.
7. Helpers use the **fixed EXP04 settings**. No tuning of helper settings. If something works badly, report it. Do not fix it.
8. Copy `score()` and the other EXP03/EXP04 functions **without changes**.
9. Save all outputs in `results/EXP05/`. Do not change `results/EXP01/` to `EXP04/`.
10. Keep the code simple and readable. Same cell style as EXP01 to EXP04: a markdown cell above every code cell (numbered title + 1 to 3 plain sentences), first line of each code cell is a comment with the step number, short "why" comments, and a small printed check at the end of each cell.

## The scenarios
All patterns are drawn **per record** with a fixed seed per scenario (seed = 100 + scenario number). Same rules for tune and test records.

| # | Name | What is broken | Needs GPU? |
|---|---|---|---|
| 0 | clean | nothing (the EXP04 reference) | no |
| 1 | M1 | 1 random lead missing | no |
| 2 | M2 | 2 random leads missing | no |
| 3 | M3 | 3 random leads missing | no |
| 4 | N1-mild | 1 random lead noisy, SNR 6 dB | yes |
| 5 | N1-strong | 1 random lead noisy, SNR 0 dB | yes |
| 6 | N2-mild | 2 random leads noisy, SNR 6 dB | yes |
| 7 | N2-strong | 2 random leads noisy, SNR 0 dB | yes |
| 8 | N1-severe | 1 random lead noisy, SNR -6 dB | yes |
| 9 | N1-extreme | 1 random lead noisy, SNR -12 dB | yes |
| 10 | N2-severe | 2 random leads noisy, SNR -6 dB | yes |
| 11 | N2-extreme | 2 random leads noisy, SNR -12 dB | yes |

**Why scenarios 8 to 11 were added (2026-12-13, after the first full Part 1 run):** at 0 dB the noise barely hurt the team
(fixed checklist, test half, 2 noisy leads: macro F1 72.3 vs 72.7 clean at 3 leads), and throwing the noisy lead away made the score
**worse** (69.6). So the noisy lead still helps, and there is nothing to win by skipping it. -6 dB (noise 4× the signal power) and
-12 dB (16×) show where noise starts to hurt. Scenarios 4 to 7 stay: "the team shrugs off this noise" is a real result too.

- Any of the 8 leads can be broken, **V5 included**.
- Each noisy lead gets one noise type picked at random (`bw`, `ma`, `em`, equal chance) and a random 10-second piece of that noise.
- **Missing leads** do not need new logits: the team's answer for a set of available leads is already in `subset_logits_all_seeds.npz`. Missing leads simply can't be chosen.

---

# Part 1 (GPU): `EXP05a_noise_logits.ipynb`

### 0. Setup
numpy, pandas, matplotlib, json, os, time, scipy.signal, torch, sklearn (`roc_auc_score`), `wfdb` (install with pip if missing).
Seeds 0. Output `results/EXP05/` (create it).

### 1. Settings in one place
Leads, classes, scenarios table above, SNR values, NSTDB records `bw, ma, em`, quality-score bands (step 6), batch size for prediction, `QUICK_TEST`.

### 2. Rebuild the data exactly like EXP03
Copy EXP03 step 2 **without changes** (patient table with fold 10 dropped first, classes, folds, `results/EXP01/signals_100hz_8leads.npz`, age and sex, normalising stats from the **training set only**).
Keep the **raw (not yet normalised)** fold 9 signals too: noise is added to the raw signal, then the EXP01 normalisation is applied.
Load the split file and check the fold 9 record order matches `subset_logits_all_seeds.npz`.

### 3. Load the 5 models and check them
Copy `ResBlock`, `ResNet1D`, `predict` and `macro_auroc` from EXP03 without changes. Load seed 0 (`results/EXP01/model.pt`) and seeds 1 to 4 (`results/EXP03/model_seed{s}.pt`).
**Sanity check:** clean fold 9 logits for all 8 leads, for each seed, must match the all-8 row of `subset_logits_all_seeds.npz` (max difference below 1e-3). If not, stop and tell the user.

### 4. Get the noise (NSTDB)
- Download `bw`, `ma`, `em` from PhysioNet with `wfdb.dl_database('nstdb', 'data/nstdb', records=['bw','ma','em'])`. Skip if already downloaded.
- They are sampled at 360 Hz. Resample to **100 Hz** with `scipy.signal.resample_poly(x, 5, 18)`. Use both channels.
- Cut each recording in half by time: **first half = practice noise (tune)**, **second half = exam noise (test)**.
- **If the download fails**, print a clear warning and use **made-up noise** instead (write this in the summary too):
  `bw` = sum of 3 sine waves with random frequency 0.05 to 0.5 Hz; `ma` = white noise high-pass filtered above 5 Hz;
  `em` = random steps (2 to 4 per 10 s) plus slow drift. Same tune/test split by using different random seeds.
- Plot 10 seconds of each noise type: `results/EXP05/noise_types.png`.

### 5. Make the broken recordings
- Write `make_patterns(scenario)` that returns, per record, the broken leads, the noise type and the noise window start. Save all patterns to `results/EXP05/patterns.npz` (also for M1 to M3, as missing-lead masks).
- Write `add_noise(raw_lead, noise_piece, snr_db)`: remove the mean of both, scale the noise so that
  `power(clean lead) / power(noise) = 10^(snr_db/10)`, add it.
- Plot one example record: the clean lead and the same lead at 6 dB and 0 dB for each noise type: `results/EXP05/noise_examples.png`.
- Print, per scenario, how many records have each lead broken (should be roughly equal across leads).

### 6. Quality scores (the "how blurry" check), version 2
**Why version 2:** in the first quick test (2026-12-13) the 3 simple scores caught only 13% of strong-noise leads
(electrode motion 4%, about the same as the 3% false alarms on clean leads). Clean PTB-XL leads already vary a lot in these 3 numbers,
so a bar on each number alone can't tell noise apart. A rule that catches nothing would make the "+ drop" rivals useless and the comparison unfair.

For every fold 9 record and lead, on the **raw** signal the model would see (clean, or noisy in scenarios 4 to 11), first remove the mean, then compute **6 numbers**:
| Score | What it catches |
|---|---|
| `q_low`: share of power below 0.7 Hz (keep from version 1) | baseline wander |
| `q_high`: share of power above 30 Hz (keep) | muscle noise |
| `q_amp`: (99th − 1st percentile) / median of the same over clean tune records for that lead (keep) | jumps, very large or flat signals |
| `q_period`: the highest autocorrelation of the 0.5 to 40 Hz band-passed lead at lags 0.3 to 2.0 s | heart beats repeat; noise breaks the rhythm |
| `q_kurt`: kurtosis of the band-passed lead | clean ECG is "spiky" (high kurtosis); noise makes it flatter |
| `q_base`: std of a 1-second moving median of the lead / std of the lead | slow drift and steps |

**The detector:** a logistic regression (sklearn, `class_weight='balanced'`, default settings, features standardised, plus the lead one-hot)
that says "is this lead noisy?". Train it on the **tune half only**: clean leads (label 0) and the noisy leads of all noisy scenarios, 4 to 11 (label 1).
These use **practice noise only**, so the test half's exam noise is never seen.
- **Flag bar:** the detector's score above which only **3% of clean tune leads** are flagged. A lead is flagged if its score is above the bar.
- **Check table (test half):** share flagged for clean leads (about 3%), and for noisy leads by noise type and SNR (the catch rate).
  Also print the detector's AUROC (clean vs noisy, test half). Keep version 1's table too, as a row group "version 1", to show the difference.
  Save `results/EXP05/quality_check.csv`. Explain in markdown: mild noise may often not be flagged, and that is fine. Maybe the team does not mind it either.
- **Second detector for Test 4:** train the same detector again **without any `em` noise** (detector-no-em), with its own 3% bar. Save its scores and flags too. In Test 4, A team + drop and Agent-aware-no-em use this detector, so neither has seen electrode motion.
- **Do not tune the detector** after seeing the test numbers. If strong noise is still caught less than 50% of the time, report it and go on.
- Save the 6 scores, the detector score and the flags for all scenarios: `results/EXP05/quality_scores.npz`
  (scores shape (scenarios, records, 8, 6), detector score (scenarios, records, 8), flags).

### 7. Ask the team about the noisy recordings
**Rerun note:** the 4 files from the first run (scenarios 4 to 7) already exist and are loaded, not recomputed. Only scenarios 8 to 11 are new (about 45 minutes).
Steps 5 and 6 must be rerun for all scenarios (new patterns for 8 to 11, and the detector is retrained on all noisy scenarios). The patterns of scenarios 1 to 7 must not change (same seeds): check this against the old `patterns.npz` before overwriting it.
For each noisy scenario (4 to 11) and each seed (0 to 4): logits for **all 255 lead sets** on fold 9, exactly like EXP02 step 5 / EXP03 step 6, with the noisy raw signals (normalised as in EXP01). Same `subsets` order.
- **Check 1:** for each record, every lead set that contains **no** noisy lead must give the same logits as the clean file (max difference below 1e-3). This proves the noise went only where it should.
- **Check 2:** print the team macro AUROC with all 8 leads per scenario (should be below clean 0.933, and lower for strong than mild).
- Save one file per scenario: `results/EXP05/noisy_logits_{name}.npz` with keys `logits` (5, 255, 2156, 5), `subsets`, `ecg_id`, `y`, `seeds`.
- If a file already exists, load it and skip (so a stopped run can continue).
- Print the time per scenario.

### The QUICK_TEST switch (Part 1)
- **True:** steps 0 to 6 run fully. Step 7 runs **one scenario (N1-strong), seed 0, first 200 records only**, runs check 1 on them,
  prints the time and an estimate for the full run (8 scenarios × 5 seeds × 2156 records). Nothing is saved in step 7.
- **False:** everything runs.

### 8. Save and summary (Part 1)
`results/EXP05/run_info_part1.json` (settings, noise source: NSTDB or made-up, times, checks) and a short `results/EXP05/summary_part1.md`.

---

# Part 2 (CPU): `EXP05b_trouble_tests.ipynb`

No torch. Only lookups in the saved logits, like EXP04. Expected 30 to 60 minutes on the CPU.

### 0. Setup and 1. Settings
As EXP04 (same imports, same helper settings, same λ grid rule, τ grid, coverage targets 90% and 80%, cost targets 2, 3, 4, bootstrap 1000 by patient, seed 0), plus the scenario table, `QUICK_TEST`.

### 2. Load everything and check it
- EXP03 clean logits, split, greedy order, T, thresholds; the Part 1 files (`noisy_logits_*.npz`, `patterns.npz`, `quality_scores.npz`); `results/EXP04/helper_guesses.npz`.
- Copy from EXP04 **without changes**: `lead_mask`, `score`, `new_confidence`, `disagreement`, `abstain_curve`, `run_C`, the state-table builder, the training-row builder, `run_policy`.
- **Sanity check 1:** on the clean scenario, A team, B team + new confidence and C2 C-new-team give exactly the EXP04 numbers (`results/EXP04/comparison.csv`, to 1e-4).
- **Sanity check 2 (reusing EXP04):** retrain the EXP04 value helper and risk helper on the clean tune half with the same settings. Their test guesses must match `G_TEST` and `R_TEST` in `helper_guesses.npz` (Spearman above 0.999, and Agent-full at cost ~3 gives the EXP04 F1 0.728 ± 0.002). If not, stop and tell the user.
  Explain in markdown: EXP04 saved the guesses, not the helpers. Same data and same settings give the same helpers, so we can rebuild them.

### 3. How each method handles trouble
General rules, same for every method:
- **Missing leads** are never chosen. If **V5 is missing**, start with the first available lead in the greedy order.
- **"+ drop" versions:** after taking a lead, if it is flagged, it is dropped (hidden from the team). Cost still counts. A dropped lead can't be taken again.
- **Never leave the team with no leads:** if every lead taken so far is dropped, the method must take another lead (it can't stop). If nothing is left to take, use all taken leads (flagged ones too).
- The team answer for a set of kept leads is looked up in the clean file (if no kept lead is noisy) or in that scenario's noisy file.

| Name | Picks the next lead | Stops | Uses the quality check? |
|---|---|---|---|
| A team | greedy order, skipping missing leads | after k photos taken | no |
| A team + drop | same | after k photos taken | yes, drop rule |
| B team | all available leads, abstain by new confidence | always takes all | no |
| B team + drop | same, flagged leads dropped | always takes all | yes |
| C-new-team (C1 / C2) | greedy order | new confidence ≥ τ | no |
| C-new-team + drop | same | same | yes |
| Agent-clean | EXP04 value helper (rebuilt in step 2) | best guessed gain < λ | no |
| Agent-clean + drop | same | same | yes, drop rule |
| **Agent-aware** | new value helper (step 4) | best guessed gain < λ | yes, learned keep/drop helper (step 4) |
| Agent-aware-k | same | after exactly k photos | yes |
| Oracle-k (cheats, ceiling) | the best k **kept** leads for this record by true loss, among available leads | after k | sees everything |

- For missing scenarios, Agent-clean can use `helper_guesses.npz` directly: its states are clean lead sets, only fewer leads are allowed. Explain this in markdown.

### 4. Train the noise-aware assistant (Agent-aware)
- **Training data:** the tune half of **all 12 scenarios mixed** (clean, M1 to M3, N1/N2 at all 4 noise levels). To keep the size like EXP04, randomly keep **2 million** value rows (seed 0).
- **Value helper input:** the EXP04 state features (from the kept leads) **plus**: number of photos taken (cost so far), number of leads dropped, the detector score of each kept lead (8, NaN when not kept), and the candidate one-hot.
  Target: the **real** gain of taking the candidate lead in that scenario (the helper does not know in advance if the candidate will be noisy).
- **Keep/drop helper** (new): one row = (record, kept set S, lead l just taken). Input: state features of S, state features of S + l, the 6 quality scores of l, its detector score and its flag.
  Target: `loss(S) − loss(S + l)`. **Keep** the lead if the guessed value is above 0, else drop it.
  Explain in markdown: the simple rule only looks at the photo; this helper also looks at **what the photo did to the team's answer**.
- Same fixed helper settings as EXP04. OOF guesses on the tune half (5 groups by patient) to choose λ and ρ; final helpers on the whole tune half.
- **Held-out noise check:** train a second copy, **Agent-aware-no-em**, without any tune record that has `em` (electrode motion) noise. No OOF needed: it is only used as Agent-aware-no-em-k (exactly k photos).
- Print training times and checks: Spearman of guessed vs true gain on the test half per scenario (EXP04 clean was 0.18), and the keep/drop helper's accuracy at spotting leads that hurt (AUROC).

### 5. Choosing λ, τ and ρ: two ways
- **Clean settings (we don't know trouble is coming):** λ, τ, ρ and cut-offs chosen on the **clean** tune half (as EXP04), then used unchanged on every scenario. Report the real cost and coverage they give (the cost may drift).
- **Re-picked settings (we know the kind of trouble):** chosen again on the tune half **of that scenario** to hit the cost / coverage targets. Used for the main comparison tables.
- Same rule as EXP04: skip any point with NaN scores when picking.

### 6. Test 1: how much does trouble hurt? (robustness)
- For each scenario, test half, full coverage, macro F1 and macro AUROC: A team at 3 photos, A team with all available leads, B team (all leads, 100% coverage), C2 at cost ~3, Agent-clean at cost ~3, Agent-aware at cost ~3, Oracle-3.
- Show the **drop from clean** for each.
- **One student vs team:** the same for A at 3 photos and A with all available leads, using **seed 0 alone** (its own T and thresholds from EXP03) vs the team. Which loses more when photos break?
- Table `results/EXP05/test1_robustness.csv`. Plot `results/EXP05/robustness.png`: macro F1 at ~3 photos per scenario, one line per method.

### 7. Test 2: same number of photos (the main test)
For each scenario, re-picked settings, test half, full coverage, cost ~2, ~3, ~4:
- A team, A team + drop, C2, C2 + drop, Agent-clean, Agent-clean + drop, Agent-aware, Agent-aware-k, Oracle-k.
- **Paired bootstrap by patient** (95% interval) at cost ~3: Agent-aware − A team, Agent-aware − A team + drop, Agent-aware − C2 + drop.
- **Noisy leads used:** for noisy scenarios, the share of noisy leads that each method **took**, and the share it **kept** (used in the answer). A good assistant keeps few noisy leads.
- Also report the same table with **clean settings** (step 5), with the real cost reached.
- Tables `results/EXP05/test2_same_cost.csv`, `results/EXP05/noisy_leads_used.csv`. Plot `results/EXP05/f1_vs_cost_{scenario}.png` for N2-strong, N2-severe and N2-extreme.

### 8. Test 3: passing patients to a human
At ~90% and ~80% coverage, re-picked settings, test half, for every scenario: B team, B team + drop, C1 C-new-team, C1 + drop, Agent-aware + risk (cost ~3), Agent-aware + new confidence (cost ~3).
- Macro F1 among the answered patients.
- **Catch rate** (noisy scenarios): among patients with at least one noisy lead **kept**, the share passed to a human, vs among patients with no noisy lead kept.
- **Fairness:** per-class coverage among sick patients and the gap (highest − lowest), as EXP04 Test 3.
- Tables `results/EXP05/test3_abstain.csv`, `results/EXP05/test3_abstain_by_class.csv`.

### 9. Test 4: noise it never practiced on
Test half, only records whose noisy leads include `em`, scenarios N1/N2 at 0, -6 and -12 dB, exactly 3 photos:
A team, A team + drop, Agent-aware-k, Agent-aware-no-em-k, Oracle-3.
If Agent-aware-no-em-k is close to Agent-aware-k, the assistant learned something general about bad photos, not just "this kind of noise".
Table `results/EXP05/test4_unseen_noise.csv`.

### 10. Comparison table
One table, like EXP04 step 11, for the clean scenario, M3, N2-strong and N2-extreme: same cost (~2, ~3, ~4) and same coverage (~90%, ~80%), all methods, Oracle marked "ceiling, cheats", best non-cheating row starred. Bootstrap intervals as in step 7.
Save `results/EXP05/comparison.csv`.

### 11. Plain-English check
One markdown + code cell that prints, with numbers:
1. Which kind of trouble hurts most? Does the team lose less than one student?
2. At ~3 photos, does Agent-aware beat A team and A team + drop under noise? Is the interval above 0?
3. Does Agent-aware keep fewer noisy leads than the simple drop rule?
4. Under missing leads, is there any difference between the assistant and the checklist?
5. Does passing to a human catch patients with noisy leads? Is it still fair across diseases?
6. Does the assistant handle unseen noise (`em`)?
7. Clean settings vs re-picked: how much does the cost drift when trouble comes unannounced?

### 12. Save
`results/EXP05/run_info_part2.json` (settings, chosen values, helper times, checks) and `results/EXP05/summary.md` with the date, the sanity checks, the quality check, Tests 1 to 4, the comparison table and the answers from step 11. The last markdown cell repeats the short conclusions.

### The QUICK_TEST switch (Part 2)
- **True:** steps 0 to 3 run fully (both sanity checks). Step 4 trains the Agent-aware value helper on **10% of the rows**, `max_iter=50`, one OOF fold only, prints the time and an estimate. Then it runs A team, A team + drop and Agent-clean on **N2-strong and N2-extreme** at cost ~3 and prints macro F1. Steps 5 onward print "skipped (quick test mode)".
- **False:** everything runs.

---

## How to check the results (rough guide)
What looks normal:
- Part 1 checks pass (clean logits match, lead sets with no noisy lead match the clean file).
- Strong noise hurts more than mild. More broken leads hurt more. Missing leads hurt less than noisy ones (the model was trained with hidden leads).
- The flag rule flags few clean leads and most strong-noise leads; mild noise is caught less often.
- "+ drop" versions do better than the plain versions under strong noise.
- Oracle-k is above every other method.

Warning signs (stop and tell the user, do not fix on your own):
- Any sanity check fails (Part 1 step 3 or 7, Part 2 step 2).
- Noise makes the team **better** (a bug).
- The flag rule flags more than 5% of clean leads.
- Oracle-k is below any other method.
- Any NaN score in a table that is not a zero-coverage point.

Do not tune the helpers or change the design if the assistant does not win. A "no" is a real result for the paper.

## How to run
1. Build Part 1. Run it with `QUICK_TEST = True`. Show the user the model check, the quality check table, the example plot and the time estimate. **Wait for the user's OK.**
2. Set `QUICK_TEST = False` and run Part 1 fully (GPU):
   `jupyter nbconvert --to notebook --execute --inplace experiments/EXP05a_noise_logits.ipynb --ExecutePreprocessor.timeout=-1`
   If it stops halfway, run it again: finished scenarios are loaded, not recomputed.
3. Build Part 2. Run it with `QUICK_TEST = True`. Show the user the two sanity checks and the quick N2-strong and N2-extreme numbers. **Wait for the user's OK.**
4. Set `QUICK_TEST = False` and run Part 2 fully (CPU), same command with `EXP05b_trouble_tests.ipynb`.
5. Show the user the summary.

## Outputs
- `experiments/EXP05a_noise_logits.ipynb`, `experiments/EXP05b_trouble_tests.ipynb` (with outputs)
- `results/EXP05/noisy_logits_{N1, N2}-{mild, strong, severe, extreme}.npz` (8 files), `patterns.npz`, `quality_scores.npz`
- `results/EXP05/noise_types.png`, `noise_examples.png`, `quality_check.csv`
- `results/EXP05/test1_robustness.csv`, `robustness.png`, `test2_same_cost.csv`, `noisy_leads_used.csv`, `f1_vs_cost_*.png`,
  `test3_abstain.csv`, `test3_abstain_by_class.csv`, `test4_unseen_noise.csv`, `comparison.csv`
- `results/EXP05/run_info_part1.json`, `run_info_part2.json`, `summary_part1.md`, `summary.md`

## Done when
All outputs exist, both notebooks run from top to bottom without errors, and the summary has been shown to the user.

## Not in this experiment (future)
- Trial-and-error learning (reinforcement learning) for the assistant.
- Mixed model types in the team (ResNet, CNN, LSTM).
- Retraining the models with noisy data (here only the assistant learns about noise).
- The final check on fold 10 (once, at the very end).
