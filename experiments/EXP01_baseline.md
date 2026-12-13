# EXP01: Baseline model in one Jupyter notebook

This is a plan for Claude Code. Build **one notebook** from scratch and run it step by step.
Stop and report to the user if any step fails.

## Goal
Train a 1D ResNet once with simple default settings. Check how well it does on
fold 9 with all 8 leads and with fewer leads. This gives us a starting score.

## Rules (must follow)
1. **Do not use the old code.** Do not import, run or copy from `src/`, `analysis/`
   or `cache/ptbxl_100hz_8leads.npz`. Do not delete them either. Just leave them alone.
2. Write everything in one notebook: `experiments/EXP01_baseline.ipynb`.
3. **Never use fold 10.** It is kept for the final test at the very end of the project.
   Do not load its labels or compute any score on it.
4. One run only: seed 0. No extra seeds, no comparison models, no tuning, no ensemble.
   Those come in later experiment files.
5. Save all outputs in `results/EXP01/`.
6. Keep the code simple and readable. A student must be able to follow it.

## How each cell must look
Every code cell has a **markdown cell right above it** with:
- A numbered title, for example `## 3. Turn diagnosis codes into 5 classes`
- 1 to 3 plain sentences: what this cell does and why.

Inside each code cell:
- The first line is a comment with the step number and name, for example `# Step 3: labels`.
- Short comments on the important lines. Explain *why*, not only *what*.
- End the cell by printing a small check (a shape, a count or a few numbers), so the
  reader can see that the step worked.

The notebook starts with a markdown cell giving the title, the goal, and the list of
steps below (the workflow).

## Workflow: the notebook sections

### 0. Setup
- Imports: numpy, pandas, ast, os, time, json, wfdb, torch, sklearn.metrics.
- If `wfdb` is missing, install it (`pip install wfdb`) and tell the user.
- Set the seed to 0 for numpy, torch and python `random`.
- Choose the device: GPU if available. Print the device name.
  If there is no GPU, stop and ask the user before training.
- Define the paths:
  - Data: `ptb-xl-dataset/versions/1/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/`
  - Output: `results/EXP01/` (create it)

### 1. Settings in one place
One cell with all the settings as plain variables:
| Setting | Value |
|---|---|
| Sampling rate | 100 Hz (use the `records100` files, column `filename_lr`) |
| Leads used | I, II, V1, V2, V3, V4, V5, V6 (8 leads) |
| Classes | NORM, MI, STTC, CD, HYP |
| Train folds | 1 to 8 |
| Validation fold | 9 |
| Test fold | 10 (not used) |
| Epochs | 40 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Optimizer | AdamW, weight decay 0.01 |
| LR schedule | OneCycle |
| Dropout | 0.3 |
| Seed | 0 |
| QUICK_TEST | True for the first run (see "The QUICK_TEST switch" below) |

Explain in markdown why only 8 leads: III, aVR, aVL and aVF can be worked out from I and II,
so they add no new information.

### 2. Load the patient table and drop fold 10
- Read `ptbxl_database.csv` (index `ecg_id`) and `scp_statements.csv`.
- **Drop fold 10 right here** (`strat_fold == 10`), straight after reading the table.
  Nothing from fold 10 (labels, counts, signals) is used anywhere after this line.
  Explain in markdown: even counting test labels is a small peek at the test set, so we remove it first.
- Turn the `scp_codes` column from text into a dict with `ast.literal_eval`.
- Print the number of records left (about 19,600, folds 1 to 9) and the first few rows.

### 3. Turn diagnosis codes into 5 classes
- Keep only rows of `scp_statements.csv` where `diagnostic == 1`.
- For each record, map every code to its `diagnostic_class`. Any code counts,
  whatever its likelihood value.
- Make a 0/1 label table with 5 columns (multi-label: a record can have more than one class).
- Drop records with no class at all (about 400).
- Print how many records each class has.

### 4. Split by fold
- Use the `strat_fold` column. Folds 1 to 8 are for training, fold 9 is for validation.
- Fold 10 is already gone (step 2). Add a check that no fold 10 rows are left.
- Check that no patient (`patient_id`) is in both the train and validation sets. Print the result.
- Print the train and validation sizes (about 17,000 and 2,150).

### 5. Load the ECG signals
- Read each record with `wfdb.rdsamp(path)` using `filename_lr`. The shape is (1000, 12).
- Keep only the 8 leads, by name (check the lead names from the file, do not guess the order).
- Store the signals as float32 arrays of shape (records, 8, 1000).
- This is slow. Show a progress count. Save the arrays to `results/EXP01/signals_100hz_8leads.npz`
  and load from that file if it already exists. The file is reused on every later run,
  so loading is fast after the first time.
- `wfdb` may print a "deprecated" warning. It is harmless and can be ignored.
- Print the shapes and check that there are no NaN values.

### 6. Prepare age and sex
- Age: fill missing ages with the training mean, then scale with the training mean and std.
  Add a 0/1 column for "age was missing".
- Sex: use as it is (0/1).
- Do not use height or weight. Explain why in markdown: they are missing more often for
  some classes, so their missingness gives away the answer.
- Result: 3 numbers per record.

### 7. Normalise the signals
- Compute the mean and std **per lead using the training set only**.
- Apply them to both train and validation.
- Print the mean and std of the train set after normalising (close to 0 and 1).

### 8. Random lead hiding (masking)
- Write a function that, for each example, picks k from 1 to 8 at random and keeps
  k random leads. The others are set to zero.
- It also returns the mask (8 numbers, 1 = lead seen, 0 = hidden).
- Explain in markdown: one model must work with any set of leads, because later the
  helper will reveal leads one at a time. The mask tells the model "missing" apart from "flat".
- Show a small example: one mask and the leads it keeps.

### 9. The model: 1D ResNet
- Input: the signals with hidden leads set to zero, plus the mask as 8 extra channels
  (16 channels in total).
- Stem: Conv1d (kernel 15, stride 2) + BatchNorm + ReLU, width 64.
- Body: 6 residual blocks (two Conv1d with kernel 7 each). Widths 64, 64, 128, 128, 256, 256.
  Halve the length when the width goes up.
- Pooling: average pooling and max pooling over time, joined together.
- Head: join the pooled features with age/sex (3) and the mask (8), then
  Linear to 128, ReLU, Dropout 0.3, Linear to 5 outputs (one per class).
- Print the number of parameters and run one fake batch to check the output shape is (batch, 5).

### 10. Training and evaluation functions
- Loss: binary cross-entropy with logits (one yes/no per class).
- `train_one_epoch`: shuffle, apply random masking to each batch, update the model, return the mean loss.
- `predict(mask)`: probabilities for the validation set with a given mask (no gradients, model in eval mode).
- `macro_auroc`: the mean AUROC over the 5 classes, plus the AUROC for each class.

### The QUICK_TEST switch
`QUICK_TEST` is set in section 1. It controls how far the notebook runs:
- **`QUICK_TEST = True` (first run):** sections 0 to 11 run. Sections 12 to 16 skip themselves
  (each starts with `if QUICK_TEST:` print "skipped (quick test mode)" and does nothing else).
  So the first run stops after the 1-epoch quick test.
- **`QUICK_TEST = False` (second run):** the whole notebook runs. The quick test in section 11
  runs again as a short safety check, then sections 12 to 16 do the full 40-epoch training,
  plots, evaluation and summary.

### 11. Quick test run (1 epoch)
- Train a model for 1 epoch only. This runs in both modes.
- Check that it runs without errors and gives a validation AUROC above 0.5.
- Print the time for one epoch and the estimated time for 40 epochs. Tell the user.
- This result is not saved as a real result.

### 12. Full training (40 epochs)
- Runs only when `QUICK_TEST = False`. Make a **new** model (fresh weights, seed 0 again) and train for 40 epochs.
- After each epoch print: the loss, the validation AUROC with all 8 leads, and the validation
  AUROC with random leads (use a fixed random generator so it is the same every epoch).
- Keep a history list of these numbers.
- Save the final model to `results/EXP01/model.pt`.

### 13. Plot the training curves
- Plot the loss and the two validation AUROCs over the epochs.
- Save the plot to `results/EXP01/training_curves.png`.

### 14. Evaluate on fold 9 with different lead sets
Compute the macro AUROC and per-class AUROC for:
- All 8 leads
- Limb leads only: I + II
- Chest leads only: V1 to V6
- Each single lead alone (8 rows)
- Random k leads for k = 1 to 8 (3 repeats each, fixed seeds; report the mean and std)

Show this as one table. Save it to `results/EXP01/fold9_auroc.csv`.

### 15. Plot AUROC against the number of leads
- Plot the mean macro AUROC for random k leads (k = 1 to 8) with error bars.
- Save it to `results/EXP01/auroc_vs_leads.png`.

### 16. Save the results and a summary
- Save the settings and history to `results/EXP01/run_info.json`.
- Write `results/EXP01/summary.md` with: the date, GPU name, training time, the table from step 14,
  and 2 to 3 plain sentences on what the numbers show.
- The last markdown cell of the notebook repeats these short conclusions.

## How to check the results (rough guide)
What looks normal:
- The loss goes down over the epochs.
- AUROC with all 8 leads is about 0.90 to 0.93.
- AUROC goes up as more leads are shown.
- Chest leads usually score higher than limb leads.

Warning signs (stop and tell the user, do not try to fix them on your own):
- AUROC with all 8 leads is below 0.85.
- AUROC does not go up with more leads.
- The loss does not go down, or becomes NaN.

## How to run
1. Build the notebook with all the sections above.
2. Run it with `QUICK_TEST = True` first. Steps 0 to 11 run and steps 12 to 16 skip themselves.
   Show the user the result and the time estimate.
3. Then set `QUICK_TEST = False` in section 1 and run the whole notebook again.
   The cached signals file is reused, the quick test runs again as a safety check,
   then the full training and steps 12 to 16 run.
   You can run the whole notebook from the terminal with:
   `jupyter nbconvert --to notebook --execute --inplace experiments/EXP01_baseline.ipynb --ExecutePreprocessor.timeout=-1`
   so the outputs are saved inside the notebook.

## Outputs
- `experiments/EXP01_baseline.ipynb` (the notebook, with outputs)
- `results/EXP01/signals_100hz_8leads.npz` (cached signals)
- `results/EXP01/model.pt`
- `results/EXP01/training_curves.png`, `results/EXP01/auroc_vs_leads.png`
- `results/EXP01/fold9_auroc.csv`, `results/EXP01/run_info.json`, `results/EXP01/summary.md`

## Done when
All the outputs exist, the notebook runs from top to bottom without errors,
and the summary has been shown to the user.
