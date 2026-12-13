# EXP02: Baselines (the simple methods the agent must beat)

This is a plan for Claude Code. Build **one notebook** from scratch and run it step by step.
Stop and report to the user if any step fails.

## Goal
Use the model trained in EXP01 (**no new training**) to build three simple methods.
Later, the agent (EXP03) must beat them:

- **A. Fixed lead order.** Every patient gets the same leads in the same order. We measure the score after 1, 2, ..., 8 leads.
- **B. Abstain when unsure.** Use all 8 leads, then pass the least sure cases to a human ("abstain").
- **C. Fixed order + stop when sure.** Add leads in order A. Stop as soon as the model is sure. If it is still unsure
  after 8 leads, abstain (variant C1) or diagnose anyway (variant C2).

Before that, we check whether the model's probabilities can be trusted (**calibration**) and fix them if needed.
Methods B and C depend on these probabilities.

## Words used in this plan (explain them in the notebook too)
- **Cost**: the mean number of leads used per patient (1 to 8). Fewer leads means a lower cost.
- **Coverage**: the share of patients the method diagnoses. The rest go to a human. 100% means it never abstains.
- **Confidence of a record**: for each class, the confidence is `max(p, 1 - p)` (how sure the model is about yes or no).
  The confidence of the record is the **lowest** of its 5 class confidences. So a record is only "sure" if it is sure about every class.
- **Calibration**: when the model says 80%, is it right about 80% of the time? **ECE** (expected calibration error)
  measures the gap. Lower is better.
- **Temperature scaling**: divide the logits by one number T before the sigmoid. If T > 1 the probabilities become softer
  (less over-confident). It does not change the AUROC, only the confidence.

## Rules (must follow)
1. **Do not use the old code.** Do not import, run or copy from `src/`, `analysis/` or `cache/`. Leave them alone.
2. **Do not train the model.** Load `results/EXP01/model.pt` and only use it for predictions.
3. Write everything in one notebook: `experiments/EXP02_baselines.ipynb`.
4. **Never use fold 10.** Do not load its labels or compute any score on it.
5. **Split fold 9 into two halves by patient**: the **tune half** and the **test half**.
   Everything we *choose* (temperature, lead order, thresholds) is chosen on the tune half only.
   Every number we *report* comes from the test half. Explain in markdown why: if we choose and score on the
   same data, the result looks better than it really is.
6. Save all outputs in `results/EXP02/`. Do not change anything in `results/EXP01/`.
7. Keep the code simple and readable. A student must be able to follow it.

## How each cell must look
Same style as EXP01:
- Every code cell has a **markdown cell right above it** with a numbered title (for example `## 4. Split fold 9 in two halves`)
  and 1 to 3 plain sentences on what the cell does and why.
- The first line of each code cell is a comment with the step number and name, for example `# Step 4: split fold 9`.
- Short comments on the important lines. Explain *why*, not only *what*.
- End each cell by printing a small check (a shape, a count or a few numbers).

The notebook starts with a markdown cell giving the title, the goal, the words above, and the list of steps (the workflow).

## Workflow: the notebook sections

### 0. Setup
- Same imports as EXP01 (numpy, pandas, ast, os, json, time, itertools, torch, sklearn.metrics, matplotlib).
- Seed 0 for numpy, torch and python `random`. GPU if available (no training here, so the CPU is also fine, only slower).
- Paths: the data folder as in EXP01; inputs from `results/EXP01/`; outputs to `results/EXP02/` (create it).

### 1. Settings in one place
| Setting | Value |
|---|---|
| Leads | I, II, V1, V2, V3, V4, V5, V6 (same order as EXP01) |
| Classes | NORM, MI, STTC, CD, HYP |
| Train folds / val fold | 1 to 8 / 9 (fold 10 not used) |
| Model file | `results/EXP01/model.pt` |
| Dropout | 0.3 (only needed to build the same model) |
| Fold 9 split | 50 / 50 by `patient_id`, seed 0 |
| Calibration bins | 10 |
| Coverage levels for B | 100, 95, 90, 85, 80, 70, 60, 50 % |
| Confidence thresholds for C | 0.50 to 0.99 in steps of 0.01 |

### 2. Rebuild the data exactly like EXP01
Copy these steps from `experiments/EXP01_baseline.ipynb` **without changes** so that the numbers match:
- Step 2 (patient table, drop fold 10 first), Step 3 (5 classes, drop records with no class),
  Step 4 (train/val folds), Step 5 (load `results/EXP01/signals_100hz_8leads.npz` and check the `ecg_id` match;
  do not read the raw files again), Step 6 (age and sex, training stats only), Step 7 (normalise with training stats only).
- After this, only the validation (fold 9) data is needed. Keep the training data only as long as it is needed for the stats.
- Print the train and validation sizes (should be 17111 and 2156).

### 3. Load the EXP01 model and check it
- Copy the `ResBlock` and `ResNet1D` classes from EXP01 **without changes**, build the model, load `model.pt`, call `model.eval()`.
- Sanity check: macro AUROC on all of fold 9 with all 8 leads must be **0.9257** (allow ±0.001).
  If it is different, stop and tell the user: something in the data steps does not match EXP01.

### 4. Split fold 9 in two halves
- Take the unique `patient_id`s of fold 9, shuffle them with seed 0, and put half in the **tune half** and half in the **test half**.
  All records of one patient go to the same half.
- Check: no patient in both halves; print the size of each half (about 1078 each) and the number of each class per half.
- Save `results/EXP02/fold9_split.csv` with columns `ecg_id, patient_id, half`.

### 5. Predict every possible lead set once
- There are 2^8 − 1 = **255** non-empty lead sets. For each one, compute the model's **logits** (before the sigmoid)
  for every fold 9 record. Result: an array of shape (255, 2156, 5).
- Explain in markdown: after this, every method in this notebook (and the agent later) only needs to look up
  these numbers. It never has to run the network again. This makes everything fast and the same every time.
- Store the lead sets as a (255, 8) 0/1 array in the same order.
- Save to `results/EXP02/subset_logits.npz` with keys `logits`, `subsets`, `ecg_id`, `y`.
- Write a helper `get_logits(subset_mask)` that finds the right row.
- Check: the row for all 8 leads gives AUROC 0.9257 again. Print the time this step took.

### 6. Calibration: measure and fix
- Write `ece(probs, y, bins=10)`. Treat every (record, class) pair as one yes/no prediction and use 10 equal-width bins.
- On the **tune half**, find one temperature T that gives the lowest BCE loss. Use the logits from **all 255 lead sets together**,
  so one T works for any number of leads. A simple search over T from 0.5 to 3.0 in steps of 0.01 is enough.
- On the **test half**, print a table: ECE before and after, for all 8 leads, for 1 lead (mean over the 8 single leads),
  and for all 255 sets together. Also show the AUROC with all 8 leads (it must not change).
- Plot a reliability diagram (mean predicted probability vs. true rate per bin, before and after, all 8 leads).
  Save it as `results/EXP02/calibration.png`.
- Save T to `results/EXP02/temperature.json`. **From here on, always use the calibrated probabilities** `sigmoid(logits / T)`.

### 7. Class thresholds (to turn probabilities into yes/no)
- For each class, on the **tune half** with all 8 leads, choose the threshold (0.05 to 0.95, step 0.01) that gives the best F1.
- Use these 5 thresholds for every method below, so all methods are judged the same way.
- Print the 5 thresholds. Save them to `results/EXP02/thresholds.json`.

### 8. Scoring function used by every method
Write one function `score(probs, y, n_leads_used, kept)` that returns:
- **macro AUROC** on the kept records,
- **macro F1** on the kept records (using the thresholds from step 7),
- **exact match**: the share of kept records where all 5 yes/no answers are right,
- **cost**: the mean number of leads used (over all records),
- **coverage**: the share of records kept.
Explain each one in one line of markdown.

### 9. Baseline A: fixed lead order
- **Greedy order** (chosen on the tune half): start with no leads. At each step, add the lead that gives the highest
  macro AUROC on the tune half together with the leads already chosen. Repeat until all 8 are used. Print the order.
- Also make two simple orders for comparison: the **standard order** (I, II, V1, V2, V3, V4, V5, V6) and a
  **random order** (the mean of 10 random orders, seed 0 to 9).
- On the **test half**, score each order after 1, 2, ..., 8 leads. Coverage is always 100%.
- Table: `results/EXP02/baseline_A.csv`. Plot macro AUROC and macro F1 vs number of leads, one line per order:
  `results/EXP02/baseline_A.png`.
- Save the greedy order to `results/EXP02/greedy_order.json` (the agent and baseline C will use it).

### 10. Baseline B: abstain when unsure (all 8 leads)
- On the test half, with all 8 leads, compute each record's confidence (lowest class confidence, see the words above).
- For each coverage level (100% down to 50%), keep the most confident records and pass the rest to a human. Score the kept ones.
- To choose the cut-off fairly, pick the confidence cut-off on the **tune half** for each coverage level,
  then apply it to the test half and report the **real** coverage you get there.
- Table: `results/EXP02/baseline_B.csv`. Plot score vs coverage: `results/EXP02/baseline_B.png`.

### 11. Baseline C: fixed order + stop when sure
- For each record, add leads in the **greedy order**. After each lead, compute the record's confidence.
  If it is at least the threshold τ, **stop** and diagnose with the leads seen so far.
- If the record reaches 8 leads and is still below τ:
  - **C1**: abstain (pass to a human),
  - **C2**: diagnose anyway (coverage always 100%).
- Run this for every τ from 0.50 to 0.99 on the **test half**. Each τ gives one point: (cost, coverage, scores).
  Also show how many records stopped at each number of leads for 3 example τ values.
- Tables: `results/EXP02/baseline_C1.csv`, `results/EXP02/baseline_C2.csv`.
- Plots: `results/EXP02/baseline_C.png` with two panels: (left) macro F1 vs cost for C2, with baseline A
  (greedy) on the same axes; (right) macro F1 vs coverage for C1, with baseline B on the same axes.

### 12. Comparison table at matched points
This table is the main output: it gives the numbers the agent must beat.
On the **tune half**, choose the τ that reaches each target. Then report the **test half** numbers:
- **Same cost**: mean of about 2, 3 and 4 leads, full coverage: A (greedy, at 2/3/4 leads) vs C2.
- **Same coverage**: about 90% and 80% coverage: B vs C1 (and show the cost of C1).
Save `results/EXP02/comparison.csv` and show it.

### 13. Save the results and a summary
- Save the settings, T, thresholds and greedy order to `results/EXP02/run_info.json`.
- Write `results/EXP02/summary.md` with: the date, the calibration table, the greedy order, the comparison table from step 12,
  and 3 to 4 plain sentences on what the numbers show.
- The last markdown cell of the notebook repeats these short conclusions.

## How to check the results (rough guide)
What looks normal:
- Step 3 gives the same 0.9257 as EXP01.
- T is between about 0.8 and 2.0. After scaling, the ECE goes down (or stays about the same if the model was already good).
- The greedy order probably starts with V5 or V6 (the best single leads in EXP01). After 8 leads, every order gives the same score (about 0.926).
- Greedy beats the standard and random orders for small numbers of leads.
- B: the scores go up as coverage goes down.
- C2 reaches almost the 8-lead score with fewer than 8 leads on average.

Warning signs (stop and tell the user, do not try to fix them on your own):
- The sanity check in step 3 or 5 does not give 0.9257.
- Any patient is in both halves of fold 9.
- T is below 0.5 or above 3 (the edge of the search).
- B: the scores do **not** go up when coverage goes down (the confidence is not useful).

## How to run
1. Build the notebook with all the sections above.
2. Run it from top to bottom. There is no training, so it should take only a few minutes.
   `jupyter nbconvert --to notebook --execute --inplace experiments/EXP02_baselines.ipynb --ExecutePreprocessor.timeout=-1`
3. Show the user the summary.

## Outputs
- `experiments/EXP02_baselines.ipynb` (with outputs)
- `results/EXP02/fold9_split.csv`, `subset_logits.npz`, `temperature.json`, `thresholds.json`, `greedy_order.json`
- `results/EXP02/calibration.png`, `baseline_A.png`, `baseline_B.png`, `baseline_C.png`
- `results/EXP02/baseline_A.csv`, `baseline_B.csv`, `baseline_C1.csv`, `baseline_C2.csv`, `comparison.csv`
- `results/EXP02/run_info.json`, `results/EXP02/summary.md`

## Done when
All the outputs exist, the notebook runs from top to bottom without errors,
and the summary has been shown to the user.
