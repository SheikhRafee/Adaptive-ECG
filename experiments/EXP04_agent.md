# EXP04: The assistant (agent) that picks leads, stops, or abstains

This is a plan for Claude Code. Build **one notebook** from scratch and run it step by step.
Stop and tell the user if any step fails.

## Goal
Build an **assistant** (the "agent") that works with the fixed team of 5 models from EXP03.
Every record starts with **one lead (V5)**, the first lead of the greedy order. After each lead the assistant picks one of three moves:
1. **Ask for one more lead.** It also chooses *which* lead.
2. **Stop and answer.**
3. **Stop and abstain.** "I can't tell. Send this one to a human."

The team of models is **never retrained**. Only the assistant learns. We then test the three promises in the paper:

1. **Lead choice:** do the leads seen so far help pick the next lead? Compare the assistant with the fixed greedy order (A team)
   using **the same number of leads**, and with a "blind" assistant that does not see what the team says.
2. **Stopping:** does the assistant stop at the right time? Where it stops, we quietly reveal one more lead.
   Then we count the mistakes that lead **fixes** and the mistakes it **causes**.
3. **Abstaining:** are the abstained records spread fairly, or do some diseases lose more answers than others?

## The story (put this in the first markdown cell, in simple words)
- The leads are **photos** of the heart taken from different angles.
- The team of 5 models is a **team of students**. The team gives one answer per disease.
- The assistant is a **helper**. It looks at what the team says so far and decides whether to ask for another photo,
  which one to ask for, or when to stop. It can also say "send this one to a human".
- The assistant learns one skill: **"If I add photo X now, how much better will the answer get?"**
  It learns this from the tune half, where we know the true answers.
- Fixed order (A) takes photos in the same order for everyone. The assistant can take a different order for each patient.

## Why no new training of the models and no GPU
`results/EXP03/subset_logits_all_seeds.npz` already holds the outputs of all 5 models for **all 255 lead sets** on fold 9.
So "revealing a lead" just means looking up another row in that table. The whole notebook runs on the **CPU**
in about 10 to 20 minutes. Do not load the signals or the models. Do not use torch.

## Words used in this plan (explain them in the notebook too)
- **State**: what the assistant knows at one moment: which leads it has, and the team's answers with those leads.
- **Team probabilities**: `sigmoid(mean of the 5 logits / T_team)` with `T_team` from `results/EXP03/temperatures.json` (1.25).
- **Team thresholds**: from `results/EXP03/thresholds.json` (team: NORM 0.46, MI 0.36, STTC 0.41, CD 0.41, HYP 0.30).
- **New confidence** and **disagreement**: exactly as in EXP03 (copy the functions). For disagreement, each seed uses its own T.
- **Loss of a record** in a state: the binary cross-entropy (BCE) of the team probabilities against the true labels,
  **summed over the 5 classes**. Lower is better. Explain it as "how wrong the team is, as one number".
- **Gain** of adding lead `l` to state `S`: `loss(S) - loss(S + l)`. Positive means the new lead helped.
- **Value helper**: a model that **guesses** the gain from the state and the candidate lead. It never sees the true labels at test time.
- **Risk helper**: a model that guesses "is the team wrong right now?" (wrong = at least one of the 5 yes/no answers is wrong).
- **λ (lambda), the stop bar**: the assistant stops when the best guessed gain is below λ. A higher λ means it stops sooner and uses fewer leads.
- **ρ (rho), the abstain bar**: after stopping, the assistant abstains if the guessed risk is above ρ.
- **Out-of-fold (OOF) guesses**: guesses for tune records made by a helper that was **not** trained on those records' patients.
  We use them to choose λ and ρ fairly. Explain it as "practice exams the assistant has not seen".
- **Cost, coverage, macro AUROC, macro F1, exact match**: same as EXP02 and EXP03.

## Rules (must follow)
1. **Do not use the old code.** Do not import, run or copy from `src/`, `analysis/` or `cache/`.
2. **Never use fold 10.** Fold 10 is not in any EXP03 file. Do not load it.
3. Use the **same tune / test halves** (`results/EXP02/fold9_split.csv`). Everything we *learn or choose* (the helpers, λ, ρ, τ)
   uses the **tune half only**. Every number we *report* comes from the **test half**.
4. Use the **team** everywhere (5 seeds, mean of logits, T and thresholds from EXP03). Do not refit T or thresholds.
5. Every method starts with **V5** (cost 1). A lead never counts twice. The most a record can use is 8 leads.
6. The helpers use **fixed settings** (below). No tuning of helper settings. If it works badly, report it. Do not try to fix it.
7. Copy `score()` from EXP03 **without changes**. It must return NaN scores when nothing is kept,
   and it skips single-label classes for AUROC (the EXP02 rule).
8. Save all outputs in `results/EXP04/`. Do not change anything in `results/EXP01/`, `EXP02/` or `EXP03/`.
9. Keep the code simple and readable. A student must be able to follow it.

## How each cell must look
Same style as EXP01 to EXP03:
- Every code cell has a **markdown cell right above it**. It gives a numbered title (for example `## 5. Train the value helper`)
  and 1 to 3 plain sentences on what the cell does and why.
- The first line of each code cell is a comment with the step number and name, for example `# Step 5: value helper`.
- Short comments on the important lines. Explain *why*, not only *what*.
- End each cell by printing a small check (a shape, a count or a few numbers).

The notebook starts with a markdown cell giving the title, the goal, the story, the words above, and the list of steps (the workflow).

## Workflow: the notebook sections

### 0. Setup
- Imports: numpy, pandas, matplotlib, json, os, time, itertools, sklearn
  (`HistGradientBoostingRegressor`, `HistGradientBoostingClassifier`, `GroupKFold`, `roc_auc_score`, `f1_score`), scipy.stats (`spearmanr`).
- Set `np.random.seed(0)`.
- Paths: inputs from `results/EXP02/` and `results/EXP03/` (read only). Output `results/EXP04/` (create it).

### 1. Settings in one place
| Setting | Value |
|---|---|
| Leads, classes | same as EXP01 (`LEADS = I, II, V1..V6`; `CLASSES = NORM, MI, STTC, CD, HYP`) |
| Start lead | V5 (first greedy lead) |
| Greedy order | from `results/EXP02/greedy_order.json` |
| Team T, thresholds | from `results/EXP03/temperatures.json`, `thresholds.json` (key "team") |
| Helper model | `HistGradientBoosting*`, `max_iter=300`, `learning_rate=0.1`, `max_leaf_nodes=31`, `random_state=0`, no early stopping |
| OOF folds | 5, `GroupKFold` by `patient_id`, tune half only |
| λ grid | `-inf` (never stop early), then 200 values evenly spaced between the 1st and 99th percentile of the best OOF guessed gain on the tune half, then `+inf` (stop at 1 lead) |
| ρ | chosen on the tune half per coverage target (like the B cut-offs) |
| Targets | same cost: 2, 3, 4 leads. Same coverage: 90%, 80% |
| τ grid (C, worry-first) | 0.00 to 0.99, step 0.01 (same as EXP03 new confidence) |
| Bootstrap | 1000 resamples **by patient** on the test half, seed 0 |
| QUICK_TEST | True for the first run |

### The QUICK_TEST switch
- **`QUICK_TEST = True` (first run):** sections 0 to 4 run fully. Section 5 trains the value helper on a **random 10% of the tune rows**,
  with `max_iter=50`, for **one** OOF fold only. It prints the time and an estimate for the full run. It then runs the assistant on the test half
  at **one** λ (the median of the grid) and prints the cost and macro F1, to check that the loop works. Sections 6 onward skip themselves
  (print "skipped (quick test mode)").
- **`QUICK_TEST = False` (second run):** everything runs.

### 2. Load the EXP03 outputs and check them
- Load `subset_logits_all_seeds.npz` (`logits` (5, 255, 2156, 5), `subsets`, `ecg_id`, `y`, `seeds`), the split file, the greedy order,
  the temperatures and the thresholds.
- Check that the `ecg_id` order matches the split file. Build `is_tune`, `is_test`, `ROW_OF` (lead set → row) as in EXP03.
- Build `P_TEAM = sigmoid(logits.mean(0) / 1.25)` with shape (255, 2156, 5), and `SEED_PROBS` (each seed with its own T) for disagreement.
- Copy from EXP03 **without changes**: `lead_mask`, `score`, `new_confidence`, `disagreement`, `abstain_curve`, `run_C` (C-new-team only).
- **Sanity check against EXP03 (`results/EXP03/comparison.csv`), test half:**
  A team F1 at 2/3/4 leads (0.7099 / 0.7268 / 0.7315), B team + new confidence at 90%/80% (0.7646 / 0.7780),
  C2 C-new-team at cost ~3 (0.7231). All must match to 1e-4. If not, stop and tell the user.

### 3. Build the state table
For **every record and every lead set** (255 sets), compute the state features:
| Feature | Size |
|---|---|
| lead mask (which leads it has) | 8 |
| number of leads | 1 |
| team probability per class | 5 |
| signed distance to each class threshold, `p - t` | 5 |
| new confidence (record) | 1 |
| disagreement (record) | 1 |
| per-class disagreement (std over seeds) | 5 |

Also compute `LOSS[set, record]` (summed BCE) and `WRONG[set, record]` (any label wrong, team thresholds).
Print the shapes and the mean loss with 1, 2, ..., 8 greedy leads (it should go down).

### 4. Build the training rows for the value helper
- One row = (record, lead set S with fewer than 8 leads, a lead `l` not in S).
  Input = state features of S + a one-hot of `l` (8). Target = `gain = LOSS[S] - LOSS[S + l]`.
- About 1016 rows per record (all (S, l) pairs), so about 1.1 million rows for the tune half. Use float32.
- Rows for the risk helper: one row = (record, lead set S). Input = state features. Target = `WRONG`.
- Print the number of rows, the share of positive gains, and the mean gain per candidate lead.

### 5. Train the helpers (value helper + risk helper)
- **OOF guesses on the tune half:** split the tune half into 5 groups by patient. For each group, train both helpers on the other 4
  and guess for this group. Store `G_TUNE[set, record, lead]` (guessed gain, NaN where the lead is already in the set)
  and `R_TUNE[set, record]` (guessed risk).
- **Final helpers:** train both on the whole tune half. Guess for the test half: `G_TEST`, `R_TEST`.
- **Check (test half):** Spearman correlation between the guessed and the true gains over all (record, S, l), and the AUROC of
  the risk helper for spotting wrong answers. Compare with EXP03 (new confidence 0.81, disagreement 0.78 with all 8 leads).
- Print the training time.

### 6. The assistants
Write **one function** `run_policy(choose, stop_rule, half, ...)` that runs a record from {V5} to the end and returns, per record,
the final lead set, the leads used, the order they were taken in, and the probabilities at the end. Use lookups only (no helper calls in the loop).

| Name | How it picks the next lead | When it stops |
|---|---|---|
| **Agent-full** | the unseen lead with the highest guessed gain (`G`) | best guessed gain < λ |
| **Agent-full-k** | same | after exactly k leads (k = 2, 3, 4). Tests the lead choice alone |
| **Agent-blind** | a value helper trained with **only** the lead mask, number of leads and candidate one-hot (no team outputs) | best guessed gain < λ |
| **Agent-no-dis** | a value helper trained **without** the disagreement features | best guessed gain < λ |
| **Worry-first** (rules, no learning) | the class with the lowest per-class new confidence; ask for the next unseen lead in **that class's own greedy order** | record new confidence ≥ τ (like C) |
| **Oracle-k** (cheats, ceiling only) | for each record, the set of k leads that includes V5 and has the lowest **true** loss | after k leads |

- **Per-class greedy orders** for Worry-first: on the tune half, starting from V5, add each time the lead that lowers that class's
  mean BCE the most (same method as the EXP02 greedy order, one class at a time). Print the 5 orders.
- Agent-blind and Agent-no-dis need their own value helpers (OOF + final, same settings). Explain in markdown why the blind helper can only learn
  **one fixed order**: it does not know anything about the patient.
- **Abstaining** (C1 style): after stopping, Agent-full abstains if the guessed risk `R` > ρ. Also show Agent-full with
  **new confidence** as the abstain signal (abstain if confidence < a cut-off chosen on the tune half), so we can see whether the risk helper adds anything.
  Worry-first abstains when it is still not sure after 8 leads (like C1).

### 7. Curves (test half)
- For Agent-full, Agent-blind, Agent-no-dis: macro F1 and macro AUROC vs cost over the λ grid (full coverage).
  Worry-first over the τ grid. Add A team (1 to 8 leads), C2 C-new-team and Oracle-k as points or lines.
  Save `results/EXP04/curves_cost.csv` and `results/EXP04/f1_vs_cost.png`.
- **Which leads does the assistant ask for?** For Agent-full at cost ~3: how often each lead is taken as the 2nd and 3rd lead, and the
  share of records whose path is **different** from the greedy order. Save `lead_choices.csv` and a bar plot `lead_choices.png`.
- **How many leads per record?** A histogram of leads used by Agent-full at cost ~3 (some records should stop at 1 or 2, others go to 6 to 8).

### 8. Test 1: lead choice (the paper's promise 1)
On the test half, same number of leads (k = 2, 3, 4), full coverage:
- A team vs Agent-full-k vs Agent-blind (at k) vs Oracle-k.
- If Agent-full-k beats A team, the leads seen so far help pick the next lead. If Agent-blind ≈ A team, the gain comes from looking at the patient,
  not from a better fixed order.
- Paired bootstrap by patient: the difference in macro F1 (Agent-full-k − A team) with a 95% interval.
- Table `results/EXP04/test1_lead_choice.csv`.

### 9. Test 2: stopping (the paper's promise 2)
For Agent-full at cost ~3 (λ chosen on the tune half, full coverage), test half:
- For records that stopped before 8 leads, reveal **one more lead** (the one the assistant would have asked for next).
  Count the label mistakes it **fixes** and the label mistakes it **causes** (5 labels per record, team thresholds).
- Do the same for: A team at 3 leads (adding the 4th greedy lead), and C2 C-new-team at cost ~3 (adding its next greedy lead).
- A good stopping rule has **few fixes** left (it did not stop too early) and a fixes/causes ratio near 1 or below.
- Split the counts by how many leads were used at the stop (1, 2, 3, ...).
- Table `results/EXP04/test2_stopping.csv`.

### 10. Test 3: abstaining by disease (the paper's promise 3)
At about 90% and 80% coverage (cut-off chosen on the tune half), test half, for: B team + new confidence (8 leads), C1 C-new-team,
Agent-full + risk (λ for cost ~3 and for cost ~4) and Agent-full + new confidence (cost ~3):
- Per class: **coverage among the records that have this disease** (the share of sick patients that still get an answer),
  and F1 among the answered records.
- Also the **gap** between the highest and lowest class coverage. A smaller gap means fairer abstaining.
- Table `results/EXP04/test3_abstain_by_class.csv`. Grouped bar plot `abstain_by_class.png`.

### 11. Comparison table at matched points
Same idea as EXP03 step 11. Choose λ, τ and ρ on the **tune half (OOF guesses)** to hit each target, then report the **test half**:
- **Same cost** (about 2, 3, 4 leads, full coverage): A team, C2 C-new-team, Worry-first, Agent-blind, Agent-no-dis, Agent-full, Agent-full-k,
  and Oracle-k (marked "ceiling, cheats", never starred).
- **Same coverage** (about 90% and 80%): B team + new confidence (cost 8), C1 C-new-team, Worry-first (C1 style),
  Agent-full + risk at cost ~3 and ~4, Agent-full + new confidence at cost ~3.
- When picking a value on the tune half, skip any point with NaN scores (as EXP03).
- Add paired bootstrap 95% intervals for: Agent-full vs A team (same cost), Agent-full vs C2 C-new-team (same cost),
  and Agent-full + risk vs B team (same coverage).
- Save `results/EXP04/comparison.csv` and show it. Star the best non-cheating row in each group.

### 12. Plain-English check
One markdown + code cell that prints, with numbers:
1. Lead choice: does Agent-full-k beat A team at 2, 3 and 4 leads? Is the bootstrap interval above 0? Does Agent-blind beat A team?
2. Stopping: how many mistakes one more lead would fix vs cause, for Agent-full vs A vs C.
3. Abstaining: the class coverage gap for Agent-full vs B vs C1.
4. The bar: does Agent-full beat A team and C-new-team at the same cost? How close does Agent-full + risk get to B team
   at the same coverage, and with how many leads (B uses 8)?
5. Do the disagreement features help? (Agent-full vs Agent-no-dis.)
6. How much room is left? (Agent-full vs Oracle-k.)

### 13. Save the results and a summary
- Save the settings, λ/τ/ρ values chosen, helper training times, the Spearman and risk-AUROC checks and the per-class greedy orders
  to `results/EXP04/run_info.json`.
- Save the guessed gains and risks (`G_TEST`, `R_TEST`, `G_TUNE`, `R_TUNE`) to `results/EXP04/helper_guesses.npz`. EXP05 (noise tests) will reuse the pipeline.
- Write `results/EXP04/summary.md` with: the date, the sanity check, the helper checks, the Test 1 to 3 tables, the comparison table and the answers from step 12.
- The last markdown cell of the notebook repeats these short conclusions.

## How to check the results (rough guide)
What looks normal:
- The sanity check in step 2 matches EXP03 exactly.
- The mean loss goes down as greedy leads are added. Most gains are small; a few are large.
- Spearman between guessed and true gains is clearly above 0 (about 0.3 or more is useful).
- The risk helper spots wrong answers about as well as or a bit better than new confidence (~0.81).
- Oracle-k is far above everything (it cheats). Agent-full is between A team and Oracle-k, or close to A team.
- Agent-blind is close to A team (both are fixed orders).
- Agent-full uses a **different number of leads per record** (not all the same).

Warning signs (stop and tell the user, do not try to fix them on your own):
- The step 2 sanity check does not match EXP03.
- Spearman between guessed and true gains is about 0 or negative (the value helper learned nothing).
- Agent-full is clearly **worse** than A team at every cost (more than 0.02 lower macro F1).
- Oracle-k is below any other method (a bug).
- Any NaN score in the comparison table that is not a zero-coverage point.

Do not tune the helpers or change the design if the assistant does not win. A "no" is a real result for the paper.

## How to run
1. Build the notebook with all the sections above.
2. Run it with `QUICK_TEST = True` first. Show the user the sanity check, the time estimate and the one-λ test run. **Wait for the user's OK.**
3. Then set `QUICK_TEST = False` and run the whole notebook:
   `jupyter nbconvert --to notebook --execute --inplace experiments/EXP04_agent.ipynb --ExecutePreprocessor.timeout=-1`
   It runs on the CPU, expected 10 to 20 minutes.
4. Show the user the summary.

## Outputs
- `experiments/EXP04_agent.ipynb` (with outputs)
- `results/EXP04/helper_guesses.npz`
- `results/EXP04/curves_cost.csv`, `lead_choices.csv`, `test1_lead_choice.csv`, `test2_stopping.csv`, `test3_abstain_by_class.csv`, `comparison.csv`
- `results/EXP04/f1_vs_cost.png`, `lead_choices.png`, `abstain_by_class.png`
- `results/EXP04/run_info.json`, `results/EXP04/summary.md`

## Done when
All the outputs exist, the notebook runs from top to bottom without errors,
and the summary has been shown to the user.

## Not in this experiment (future)
- Noisy leads and missing leads (EXP05).
- Trial-and-error learning (reinforcement learning) for the assistant.
- Mixed model types in the team (ResNet, CNN, LSTM).
