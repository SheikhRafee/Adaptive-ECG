# EXP03: Ensemble of 5 models (a team of students)

This is a plan for Claude Code. Build **one notebook** from scratch and run it step by step.
Stop and report to the user if any step fails.

## Goal
Train **4 more copies** of the EXP01 model. They have the same design and the same settings.
Only the **seed** is different (seeds 1, 2, 3, 4). The EXP01 model is seed 0, so together we
get a **team of 5 models** (an "ensemble"). Then answer three questions:

1. **Is the team better than one model?** (scores with all 8 leads and with fewer leads)
2. **Does disagreement find the hard cases?** When the 5 models disagree about a patient,
   is the team more often wrong on that patient?
3. **Can baseline C be fixed?** In EXP02, "stop when sure" did not beat the fixed order (A).
   One cause: "sure" was measured against 0.5, but the class cut-offs are 0.29 to 0.44.
   We use a new **threshold-aware confidence** and run B and C again, with one model and with the team.

We also get **error bars**: the score of one model is reported as mean ± std over 5 seeds.

## Why all 5 models are the same kind (explain this in the notebook)
- This is a **deep ensemble** (Lakshminarayanan et al., 2017): same network, different random seeds.
- The seed changes the starting weights, the order of the training batches, and which leads are hidden in each batch.
  So the models make slightly different mistakes.
- If they disagree, it is because the case is hard, not because one model is a weaker design.
  This makes disagreement a clean "how hard is this case" signal for the agent (EXP04).
- Mixing model types (ResNet, CNN, LSTM) is kept as a possible **future experiment**. Not in this notebook.

## Words used in this plan (explain them in the notebook too)
- **Seed**: the number that fixes all the random choices of a training run.
- **Ensemble / team**: the 5 models together. Here the team's answer is the **mean of the 5 models' logits**
  (logit = the raw output before the sigmoid). Then the team gets its own temperature (see step 7).
- **Disagreement** of a record: for each class, the standard deviation (std) of the 5 models' calibrated
  probabilities. The record's disagreement is the **highest** of its 5 class values. 0 means all 5 models agree.
- **Old confidence** (EXP02): per class `max(p, 1 - p)`, record = lowest over the 5 classes.
- **New threshold-aware confidence**: per class, how far p is from **that class's cut-off t**, scaled to 0..1:
  - if `p >= t`: `(p - t) / (1 - t)`
  - if `p < t`: `(t - p) / t`

  So 0 means "exactly on the cut-off" (not sure at all) and 1 means "fully sure". The record's confidence is the
  **lowest** of its 5 class values. Explain in markdown with one example: for CD (t = 0.29), p = 0.5 is a clear "yes"
  with the new confidence (0.30), but the old confidence called it "not sure at all" (0.5).
- **Cost, coverage, macro AUROC, macro F1, exact match**: same as EXP02.

## Rules (must follow)
1. **Do not use the old code.** Do not import, run or copy from `src/`, `analysis/` or `cache/`. Leave them alone.
2. **Do not retrain seed 0.** Use `results/EXP01/model.pt` as the seed 0 model.
3. Train seeds 1 to 4 with **exactly the EXP01 settings and code**. Change nothing except the seed.
   No tuning, no new model types.
4. Write everything in one notebook: `experiments/EXP03_ensemble.ipynb`.
5. **Never use fold 10.** Do not load its labels or compute any score on it.
6. Use the **same tune / test halves of fold 9** as EXP02 (`results/EXP02/fold9_split.csv`). Do not make a new split.
   Everything we *choose* (temperatures, thresholds, τ) is chosen on the tune half. Every number we *report* comes from the test half.
7. Use the EXP02 **greedy order** (`results/EXP02/greedy_order.json`) for every method, single model and team. Do not pick a new order.
   This keeps the comparison fair.
8. Save all outputs in `results/EXP03/`. Do not change anything in `results/EXP01/` or `results/EXP02/`.
9. Keep the code simple and readable. A student must be able to follow it.

## How each cell must look
Same style as EXP01 and EXP02:
- Every code cell has a **markdown cell right above it** with a numbered title (for example `## 4. Train seeds 1 to 4`)
  and 1 to 3 plain sentences on what the cell does and why.
- The first line of each code cell is a comment with the step number and name, for example `# Step 4: train seeds`.
- Short comments on the important lines. Explain *why*, not only *what*.
- End each cell by printing a small check (a shape, a count or a few numbers).

The notebook starts with a markdown cell giving the title, the goal, the "why all 5 models are the same kind" part,
the words above, and the list of steps (the workflow).

## Workflow: the notebook sections

### 0. Setup
- Same imports as EXP01 and EXP02.
- GPU is needed (training). If there is no GPU, stop and ask the user.
- Paths: data folder as in EXP01; inputs from `results/EXP01/` and `results/EXP02/`; outputs to `results/EXP03/` (create it).

### 1. Settings in one place
| Setting | Value |
|---|---|
| Leads, classes, folds | same as EXP01 (fold 10 not used) |
| Training settings | same as EXP01: 40 epochs, batch 128, lr 0.001, AdamW wd 0.01, OneCycle, dropout 0.3 |
| Seeds to train | 1, 2, 3, 4 |
| All seeds in the team | 0, 1, 2, 3, 4 (seed 0 = `results/EXP01/model.pt`) |
| Fold 9 halves | from `results/EXP02/fold9_split.csv` |
| Greedy order | from `results/EXP02/greedy_order.json` |
| Coverage levels for B | 100, 95, 90, 85, 80, 70, 60, 50 % (same as EXP02) |
| τ for the new confidence | 0.00 to 0.99 in steps of 0.01 |
| τ for the old confidence | 0.50 to 0.99 in steps of 0.01 (same as EXP02) |
| QUICK_TEST | True for the first run |

### The QUICK_TEST switch
- **`QUICK_TEST = True` (first run):** sections 0 to 3 run, then section 4 trains **seed 1 for 1 epoch only**
  (not saved) and prints the time for 1 epoch and the estimate for 4 × 40 epochs. Sections 5 to 13 skip themselves
  (print "skipped (quick test mode)").
- **`QUICK_TEST = False` (second run):** everything runs.

### 2. Rebuild the data exactly like EXP01
Copy steps 2 to 7 from `experiments/EXP01_baseline.ipynb` **without changes** (as EXP02 did):
patient table with fold 10 dropped first, 5 classes, train/val folds, load `results/EXP01/signals_100hz_8leads.npz`
(check the `ecg_id` match), age and sex, normalising with training stats only.
Print the train and validation sizes (should be 17111 and 2156).

### 3. Load the seed 0 model and check it
- Copy `ResBlock`, `ResNet1D`, `random_mask`, `hide_leads`, `make_optimizer`, `train_one_epoch`, `predict`
  and `macro_auroc` from EXP01 **without changes**.
- Load `results/EXP01/model.pt`. Sanity check: macro AUROC on fold 9 with all 8 leads must be **0.9257** (±0.001).
  If not, stop and tell the user.

### 4. Train seeds 1 to 4
For each seed in 1, 2, 3, 4:
- If `results/EXP03/model_seed{seed}.pt` already exists, **load it and skip training**. Explain in markdown:
  if the laptop stops halfway, we can rerun the notebook and it continues where it stopped.
- Otherwise: set `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)` **right before** building
  the model (as EXP01 does before step 12). Train 40 epochs with the EXP01 loop. After each epoch print the same line
  as EXP01 (loss, val AUROC all 8, val AUROC random leads) with the seed in front.
- Save `results/EXP03/model_seed{seed}.pt` and the history of that seed.
- Print the training time per seed. Expect about 19 min each, about 75 min in total.
- Explain in markdown: the GPU is not perfectly deterministic, so a rerun of the same seed can give very slightly
  different numbers. That is normal.

### 5. Score each model alone (error bars)
- For each of the 5 models on **all of fold 9** (same as EXP01 step 14): macro AUROC with all 8 leads,
  chest only, limb only, and random k leads for k = 1 to 8 (same fixed seeds as EXP01).
- Table: one row per seed, then a **mean ± std** row. Save `results/EXP03/single_models_fold9.csv`.
- Plot the training curves of all 5 seeds on one figure (seed 0 from `results/EXP01/run_info.json`):
  `results/EXP03/training_curves_all_seeds.png`.

### 6. Predict every lead set for every model
- For seeds 1 to 4, compute the logits for all **255 lead sets** on fold 9, exactly like EXP02 step 5,
  using the same `subsets` order as `results/EXP02/subset_logits.npz`.
- For seed 0, load the logits from `results/EXP02/subset_logits.npz`. Also recompute them once and check they match
  (max difference below 1e-3).
- Stack into an array of shape (5, 255, 2156, 5). Save `results/EXP03/subset_logits_all_seeds.npz`
  with keys `logits`, `subsets`, `ecg_id`, `y`, `seeds`. The agent (EXP04) will use this file.
- Load the tune / test halves from `results/EXP02/fold9_split.csv` and check the record order matches.

### 7. Calibration and class thresholds for each "system"
We compare these systems. Each one gets its own temperature and thresholds, chosen the **same way as EXP02** on the
**tune half** (T: lowest BCE over all 255 lead sets, search 0.5 to 3.0; thresholds: best F1 per class with all 8 leads):
- **Single model, seed s** (for s = 0..4). For seed 0 the result must equal EXP02 (T = 1.28; thresholds NORM 0.44, MI 0.34,
  STTC 0.38, CD 0.29, HYP 0.30). If not, stop and tell the user.
- **Team**: the mean of the 5 models' logits, then its own T and thresholds.
- Also compute calibrated probabilities `sigmoid(logits / T_s)` for each single model. These are used for **disagreement**.
- Table on the test half: T, ECE before and after (all 8 leads and all 255 sets), for each seed and the team.
  Save `results/EXP03/calibration.csv` and the values in `results/EXP03/temperatures.json` and `thresholds.json`.

### 8. Test 1: is the team better than one model?
On the **test half**, using the greedy order:
- Macro AUROC, macro F1 and exact match after 1, 2, ..., 8 leads for: the team, seed 0, and single models as
  **mean ± std over the 5 seeds**.
- Also the mean macro AUROC over **all 255 lead sets** for the team vs single models.
- Table: `results/EXP03/team_vs_single.csv`. Plot macro AUROC and macro F1 vs number of leads, with a shaded band
  for the single-model mean ± std: `results/EXP03/team_vs_single.png`.
- This is also **baseline A with the team**. Explain in markdown: if the team is better, the agent in EXP04 must beat
  the team version of A, not only the single-model A.

### 9. Test 2: does disagreement find the hard cases?
On the **test half**:
- For each record, with all 8 leads and with greedy 2, 3 and 4 leads, compute: disagreement, the team's new confidence,
  and whether the team's answer is **wrong** (any of the 5 yes/no answers wrong, using the team thresholds).
- **How well does each signal spot wrong answers?** AUROC of "wrong" vs (a) disagreement, (b) 1 − new confidence of the team,
  (c) 1 − old confidence of the team. Higher means a better warning signal. Table: `results/EXP03/signals_spot_errors.csv`.
- **Abstain curves (all 8 leads):** keep the records with the lowest disagreement (or highest confidence) at the B coverage levels.
  Cut-offs chosen on the tune half, real coverage reported on the test half (as EXP02 step 10). Compare: team + disagreement,
  team + new confidence, team + old confidence, seed 0 + old confidence (= EXP02 baseline B).
- **Does disagreement go down with more leads?** Mean disagreement after 1, 2, ..., 8 greedy leads.
- Plots: `results/EXP03/disagreement.png` with 2 panels: (left) macro F1 vs coverage for the abstain curves,
  (right) mean disagreement vs number of leads.

### 10. Test 3: baselines B and C with the new confidence
Rerun EXP02 baselines B and C (C1 abstain, C2 diagnose anyway) with the **same rules as EXP02**, only the stop signal changes.
Variants (each on the test half, τ over its own grid):
| Name | System | "Sure" signal |
|---|---|---|
| C-old-single | seed 0 | old confidence (must match EXP02 baseline C) |
| C-new-single | seed 0 | new confidence |
| C-new-team | team | new confidence of the team |
| C-dis-team | team | disagreement: stop when disagreement ≤ δ (δ grid 0.00 to 0.30, step 0.005) |

- Check: C-old-single gives the same numbers as `results/EXP02/baseline_C1.csv` and `baseline_C2.csv`. If not, stop and tell the user.
- Tables: `results/EXP03/baseline_C1_variants.csv`, `results/EXP03/baseline_C2_variants.csv`.
- Plot `results/EXP03/baseline_C_variants.png` with two panels like EXP02: (left) macro F1 vs cost for all C2 variants
  plus A (seed 0) and A (team); (right) macro F1 vs coverage for all C1 variants plus B (seed 0) and B (team, best signal from step 9).

### 11. Comparison table at matched points
Same idea as EXP02 step 12. Choose τ (or δ) on the **tune half** to reach each target, report the **test half**:
- **Same cost** (about 2, 3 and 4 leads, full coverage): A seed 0, A team, and every C2 variant.
- **Same coverage** (about 90% and 80%): B seed 0, B team (new confidence), B team (disagreement), and every C1 variant (with its cost).
Save `results/EXP03/comparison.csv` and show it. Mark the best row in each group.

### 12. Plain-English check of the three questions
One markdown + code cell that prints, with numbers:
1. Team vs one model: the gain in macro AUROC and F1 with 8 leads and with 3 leads, and whether it is larger than the
   single-model std (if not, say the gain is within noise).
2. Disagreement: its AUROC for spotting wrong answers, compared with the confidence signals.
3. Baseline C: whether any C2 variant now beats A at the same cost, and which one.

### 13. Save the results and a summary
- Save the settings, seeds, training times, temperatures, thresholds and histories to `results/EXP03/run_info.json`.
- Write `results/EXP03/summary.md` with: the date, GPU, training time per seed, the single-model table (mean ± std),
  the team vs single table at 2, 3, 4 and 8 leads, the signals table, the comparison table, and the answers from step 12.
- Say clearly in the summary **which methods are now the bar for the agent** (the best A, the best B and the best C).
- The last markdown cell of the notebook repeats these short conclusions.

## How to check the results (rough guide)
What looks normal:
- Each new seed reaches a macro AUROC with all 8 leads of about 0.91 to 0.94 on fold 9. The std over 5 seeds is small (below about 0.01).
- The team scores the same as or a little higher than the single-model mean (often +0.005 to +0.01 AUROC). The gain is usually
  larger with fewer leads.
- The team's T is close to 1 or a bit below 1 (averaging makes the team a little less over-confident).
- Disagreement is higher for wrong answers than for right ones (its AUROC for spotting errors is clearly above 0.5)
  and goes down as more leads are added.
- The new confidence works at least as well as the old one for B and C.

Warning signs (stop and tell the user, do not try to fix them on your own):
- The sanity check in step 3 does not give 0.9257, or the seed 0 checks in steps 6, 7 or 10 do not match EXP02.
- Any new seed has a macro AUROC with all 8 leads below 0.90, or the loss becomes NaN.
- The team is clearly **worse** than the single-model mean.
- Disagreement's AUROC for spotting errors is about 0.5 or lower (it carries no signal).

## How to run
1. Build the notebook with all the sections above.
2. Run it with `QUICK_TEST = True` first. Show the user the 1-epoch result and the time estimate for the 4 seeds.
3. Then set `QUICK_TEST = False` and run the whole notebook:
   `jupyter nbconvert --to notebook --execute --inplace experiments/EXP03_ensemble.ipynb --ExecutePreprocessor.timeout=-1`
   Training takes about 75 minutes. Keep the laptop plugged in and stop it from sleeping.
   If the run stops halfway, run the same command again: finished seeds are loaded, not retrained.
4. Show the user the summary.

## Outputs
- `experiments/EXP03_ensemble.ipynb` (with outputs)
- `results/EXP03/model_seed1.pt` to `model_seed4.pt`
- `results/EXP03/subset_logits_all_seeds.npz` (used by the agent in EXP04)
- `results/EXP03/single_models_fold9.csv`, `calibration.csv`, `temperatures.json`, `thresholds.json`
- `results/EXP03/team_vs_single.csv`, `signals_spot_errors.csv`, `baseline_C1_variants.csv`, `baseline_C2_variants.csv`, `comparison.csv`
- `results/EXP03/training_curves_all_seeds.png`, `team_vs_single.png`, `disagreement.png`, `baseline_C_variants.png`
- `results/EXP03/run_info.json`, `results/EXP03/summary.md`

## Done when
All the outputs exist, the notebook runs from top to bottom without errors,
and the summary has been shown to the user.
