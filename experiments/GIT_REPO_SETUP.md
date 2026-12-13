# GIT_REPO_SETUP — build a clean, git-ready copy for co-authors

> **When to run this:** after all experiments are finished. Status 2026-12-13: EXP01-EXP05
> are all done (EXP05 has two notebooks, EXP05a and EXP05b), so it is ready to run now.
>
> **Who runs it:** Claude Code in the terminal, opened in the working folder:
> `E:\Education\Researches\Machine Learning Course Research Paper`

---

## 0. The idea in simple words

Our working folder is like a messy kitchen: it has the finished dishes (notebooks, plans,
explanations, results), but also big bags of raw food (the PTB-XL dataset, huge cache files,
trained model files) and old tools we no longer use (`src/`, `analysis/`, `cache/`).

Co-authors only need the **finished dishes and the recipes**. So we will:

1. Make a **new, separate folder** (the "clean copy"). We do NOT touch the working folder.
2. Copy into it: all notebooks, all plan files, all explanation files, and the small results
   (summaries, figures, small tables).
3. Leave out the big and old things, and write a `.gitignore` so they never get added by mistake.
4. Add a `README.md` (the story of the project + how to rerun it), a `requirements.txt`,
   and a `LICENSE` placeholder.
5. Check that no private information (passwords, tokens, personal folder paths) is inside.
6. Turn the clean copy into a git repository with one first commit.

**Why a copy and not the working folder itself?** The working folder has ~4 GB of data and
caches. If we made it a repo, one wrong `git add .` could try to add gigabytes, and the old
folders would confuse co-authors. A clean copy is safer and tidier. The working folder stays
exactly as it is, so nothing can break.

---

## 1. Rules for Claude Code (read first)

- **Never change, move or delete anything in the working folder.** Only read from it, and only
  write inside the new clean folder.
- Use **simple, easy English** in every file you write and every message to the user.
- At each "ASK THE USER" point below, stop and ask. Wait for the answer. Do not guess.
- Do **not** push to GitHub or any online service. Only make a local repo with one commit.
  (Pushing is the user's choice; section 9 tells them how.)
- At the end, print a short report (section 10).

---

## 2. Make the clean folder

- Working folder (source): `E:\Education\Researches\Machine Learning Course Research Paper`
- Clean folder (target), next to it: `E:\Education\Researches\adaptive-ecg-ptbxl`

ASK THE USER: "I will make the clean copy at `E:\Education\Researches\adaptive-ecg-ptbxl`.
Is this name and place OK?"

If the target folder already exists and is not empty, stop and ask what to do. Never overwrite it silently.

---

## 3. What to copy (keep the same folder structure)

Keep the same relative paths as in the working folder. The notebooks find files with paths
like `PROJECT_DIR/results/EXP01/...` and `PROJECT_DIR/ptb-xl-dataset/...`, so the structure
must stay the same or the notebooks will break.

First, **list the files** so nothing is missed. Experiments may go past EXP05 (EXP06, …),
so use patterns, not a fixed list.

### 3a. Copy these (always)

| What | Pattern | Why |
|---|---|---|
| All experiment notebooks | `experiments/EXP*.ipynb` | The code |
| All plan files | `experiments/EXP*_*.md` that are plans (e.g. `EXP01_baseline.md`, `EXP05_noise.md`) | How each experiment was planned |
| All explanation files | `experiments/EXP*_explained.md` | Simple explanations of each experiment |
| This file | `experiments/GIT_REPO_SETUP.md` | Shows how the repo was built |
| Extra guides | `docs/*.md` (now: `docs/PTB-XL_dataset_guide.md`) | Simple guide to the PTB-XL dataset |
| Dataset download helper | `PTB-XL_Download.ipynb` | Shows how to get PTB-XL |
| Result summaries | `results/EXP*/summary*.md` | Main numbers in words |
| Figures | `results/EXP*/*.png` | The plots |
| Small tables and settings | `results/EXP*/*.csv`, `results/EXP*/*.json` | Numbers and settings (e.g. temperatures, thresholds, greedy order, fold-9 split, run info) |

**Expected files today (check them all; if more exist, copy them too):**
- Notebooks (6): `EXP01_baseline.ipynb`, `EXP02_baselines.ipynb`, `EXP03_ensemble.ipynb`,
  `EXP04_agent.ipynb`, `EXP05a_noise_logits.ipynb`, `EXP05b_trouble_tests.ipynb`
- Plans (5): `EXP01_baseline.md`, `EXP02_baselines.md`, `EXP03_ensemble.md`, `EXP04_agent.md`, `EXP05_noise.md`
- Explained (5): `EXP01_explained.md` … `EXP05_explained.md`
- Docs (1): `docs/PTB-XL_dataset_guide.md`
- `results/EXP05/`: `summary.md` AND `summary_part1.md`, `run_info_part1.json` AND
  `run_info_part2.json`, all `test*.csv`, `comparison.csv`, `noisy_leads_used.csv`,
  `quality_check.csv`, and all `.png` figures. (Its `.npz` files are left out, see 3b.)

Size rule for the small files: copy a `.csv`, `.json`, `.png` or `.md` only if it is **under 5 MB**.
If any such file is bigger, do not copy it; list it and ASK THE USER.

### 3b. Do NOT copy these

| What | Why |
|---|---|
| `ptb-xl-dataset/` (the whole dataset, ~3 GB) | Public dataset; co-authors download it themselves (README explains how). Its license also asks people to get it from the official source. |
| `data/nstdb/` (noise recordings, ~6 MB) | Public (PhysioNet MIT-BIH Noise Stress Test Database). The EXP05a notebook downloads it by itself into `data/nstdb/` the first time it runs (needs internet). |
| `cache/` | Old cache, not used by any notebook. |
| `src/`, `analysis/` | Old code, replaced by the notebooks. Not used. |
| Any `__pycache__/`, `.ipynb_checkpoints/` | Python/Jupyter junk files. |
| All `*.npz` files (e.g. `results/EXP01/signals_100hz_8leads.npz` 617 MB, subset logits, the 8 EXP05 `noisy_logits_*.npz` files at 55 MB each, helper guesses, quality scores, patterns) | Too big for normal git. Every one of them can be rebuilt by rerunning the notebooks in order. |
| All `*.pt` files (trained models, ~9 MB each, 5 of them) | Binary files; git is bad at them. Can be rebuilt by rerunning EXP01 and EXP03. See section 4 for options. |
| The paper PDF (`Conf___ML_H____*.pdf`) | ASK THE USER (see 3c). |

### 3c. ASK THE USER about the paper PDF

"The draft paper PDF is in the folder. Should I put it in the repo (in a `paper/` folder),
or leave it out?" Do what they say.

---

## 4. Big files: ASK THE USER which option

Rebuilding everything from scratch needs a GPU and time (EXP01 ~19 min, EXP03 ~40 min,
EXP05 part 1 ~40 min on an RTX 3050 laptop). So co-authors may want the trained models
and logits. Explain these three options to the user in simple words and ask which one:

- **Option A — Leave them out (simplest, default).** Co-authors rerun the notebooks to rebuild
  the files. The README says this clearly.
- **Option B — Git LFS for the models only.** Git LFS ("Large File Storage") keeps big files
  outside normal git history. Put only the 5 `.pt` model files (~45 MB total) in LFS. Leave
  the `.npz` files out (they are much bigger, and GitHub's free LFS limit is about 1 GB of
  storage and 1 GB of download per month). Needs `git lfs install` on every co-author's PC.
- **Option C — Download link.** Make one zip file of the `.pt` files and the important `.npz`
  files (not the 617 MB signal cache, which is easy to rebuild). The user uploads the zip to
  Google Drive / OneDrive (or a GitHub Release) and puts the link in the README. The zip is
  made **outside** the repo folder, e.g. `E:\Education\Researches\adaptive-ecg-ptbxl_bigfiles.zip`.
  Claude Code makes the zip only; the user uploads it.

Do the option the user picks. For Option C, add a `<LINK HERE>` placeholder in the README
and tell the user to replace it after uploading.

---

## 5. Write `.gitignore`

Create `.gitignore` in the clean folder with (at least) this:

```gitignore
# --- Data (download yourself, see README) ---
ptb-xl-dataset/
data/

# --- Big generated files (rebuild by rerunning notebooks) ---
*.npz
*.pt
*.pth
*.ckpt

# --- Old, unused code and caches ---
cache/
src/
analysis/

# --- Python / Jupyter / OS junk ---
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
Thumbs.db
desktop.ini

# --- Secrets, just in case ---
.env
kaggle.json
```

If the user picked **Option B**, remove the `*.pt` line and set up LFS instead:
`git lfs install` then `git lfs track "*.pt"` (this writes `.gitattributes`; commit it too).

---

## 6. Check for private information

Search **all copied files** (notebook code AND notebook outputs, `.md`, `.json`, `.csv`) for:

1. **Personal folder paths**: `C:\Users\`, `C:/Users/`, `E:\Education`, `/home/`, `/Users/`, the
   Windows user name, OneDrive paths. Note: notebook *code* already uses relative paths
   (`PROJECT_DIR`), but printed outputs and `run_info.json` files may show full paths.
2. **Secrets**: words like `token`, `api_key`, `apikey`, `password`, `secret`, `KAGGLE_KEY`,
   `kaggle.json`, `Authorization`, long random-looking strings.
3. **Email addresses and personal names** outside the paper itself.

Then:
- If you find **secrets**: stop, show the user exactly where, and do not commit until fixed.
- If you find **full paths** in code: replace them with relative paths only if it is a simple
  change, and tell the user. In `run_info.json` or printed outputs, ASK THE USER (see 6a).
- Print a short table: file, line/cell, what was found.

### 6a. ASK THE USER about notebook outputs

Notebook outputs (printed numbers, plots) are useful for co-authors: they can read the results
without rerunning. The notebooks are small (largest ~550 KB, all six together ~2.4 MB). So **the default is to keep
outputs.** Only change outputs if the user agrees. Ask:

"The notebooks keep their outputs (numbers and plots). I found these personal paths in the
outputs: <list>. Should I (1) keep outputs as they are, (2) replace just those paths with
`<PROJECT_DIR>`, or (3) clear all outputs?"

If they pick (2): edit only the text of those outputs (the `.ipynb` file is JSON); do not rerun
the notebooks. Make sure every notebook still opens (load it with `json` / `nbformat` after editing).
Also replace the paths in `run_info*.json` files the same way.

---

## 7. Write the new files

### 7a. `README.md` (simple, easy English)

Read the paper PDF (first pages), every `experiments/EXPnn_explained.md` (section 0, the
simple story) and every `results/EXPnn/summary*.md`. Then write a README with these parts:

1. **Title and one-paragraph story.** The project: adaptive multi-label ECG classification on
   PTB-XL (5 superclasses: NORM, MI, STTC, CD, HYP). The model can predict, ask for one more
   lead, or say "not sure" (abstain). Compare to a fixed lead order and confidence-based
   abstaining, at the same cost / coverage, also when leads are missing or noisy.
   Use the simple story style from the explained files (e.g. leads = photos, model = student,
   team of models = a group of students, agent = an assistant who decides which photo to ask for next).
2. **Authors** (from the paper PDF title page; ASK THE USER if unsure).
3. **Main results so far**: a small table with the key numbers taken from the summary files
   (do not invent numbers; copy them, and say which file each comes from).
4. **Folder map**: a tree of the clean folder with one line for each item, e.g.
   ```
   experiments/      notebooks (EXPnn_*.ipynb), plans (EXPnn_*.md), simple explanations (EXPnn_explained.md)
   results/EXPnn/    summaries, figures, small tables made by each notebook
   docs/             extra guides (e.g. PTB-XL_dataset_guide.md)
   PTB-XL_Download.ipynb   helper to download the dataset
   ```
   Explain the three file types per experiment: **plan** (what we planned and why),
   **notebook** (the code), **explained** (a simple walk-through of what happened).
5. **How to get the data**:
   - For a simple guide to the dataset, link to `docs/PTB-XL_dataset_guide.md`.
   - PTB-XL v1.0.1 from PhysioNet (https://physionet.org/content/ptb-xl/1.0.1/) or with
     `PTB-XL_Download.ipynb` (Kaggle mirror, needs `kagglehub`).
   - It must end up at exactly:
     `ptb-xl-dataset/versions/1/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/`
     (with `ptbxl_database.csv`, `scp_statements.csv`, `records100/`). Only the 100 Hz
     records (`records100/`) are used; `records500/` is not needed.
   - MIT-BIH Noise Stress Test Database (NSTDB): downloaded automatically by the EXP05 notebook
     into `data/nstdb/` (needs internet the first time).
   - Cite both datasets (PTB-XL paper by Wagner et al., 2020; NSTDB by Moody et al., 1984;
     PhysioNet by Goldberger et al., 2000).
6. **How to rerun, in order**: a numbered list, one line per notebook, saying what it makes
   and what it needs, and whether it needs a GPU. Order: EXP01 → EXP02 → EXP03 → EXP04 →
   EXP05a (GPU: noisy logits; downloads NSTDB) → EXP05b (CPU: trouble tests). Note: EXP01 builds `results/EXP01/signals_100hz_8leads.npz`
   that all later notebooks load; EXP02/EXP03 build the logits files that EXP04/EXP05 use.
   Check the real order and dependencies by reading the notebooks; fix this list if it is different.
   Say the rough run times from the `run_info*.json` files.
   Also say how to run: open Jupyter in the repo folder, run each notebook top to bottom.
   If big files were shared by Option B or C, explain how to get them and which steps can then be skipped.
7. **Environment**: Python version, main packages (from `requirements.txt`), GPU used
   (RTX 3050 laptop), and a note that PyTorch with CUDA should be installed from
   https://pytorch.org (pick the right CUDA version), not only from `requirements.txt`.
8. **Fixed settings worth knowing**: seeds 0-4, fold 9 split into tune/test halves by patient,
   8 leads used, 100 Hz. Take these from the plan files, do not guess.
9. **License and citation**: point to `LICENSE`; dataset licenses (PTB-XL is CC BY 4.0;
   NSTDB is ODC-By — check on PhysioNet and quote what it says).

Keep the README friendly and short enough to read in 5 minutes. Put long details in the
existing explained files and link to them.

### 7b. `requirements.txt`

1. Collect every `import` / `from ... import` from all notebooks.
2. Keep only third-party packages (e.g. `numpy`, `pandas`, `scipy`, `scikit-learn`,
   `matplotlib`, `torch`, `wfdb`, `kagglehub`, `jupyter`). Drop standard-library ones
   (`os`, `json`, `ast`, `time`, `random`, `datetime`, `subprocess`, `sys`).
   Remember: the import name `sklearn` is the package `scikit-learn`.
3. Find the versions actually installed on this PC (`python -m pip show <name>` or
   `python -c "import x; print(x.__version__)"`) and pin them with `==`.
4. Add a comment line at the top: the Python version used, and "install PyTorch with CUDA
   from pytorch.org first".

### 7c. `LICENSE`

ASK THE USER: "Which license do you want for the code? MIT is a common simple choice.
Or should I leave a placeholder for now?"
- If they pick MIT: write the standard MIT text with the year (2026) and the authors' names.
- If placeholder: write a `LICENSE` file that says "License not chosen yet. All rights
  reserved by the authors until a license is added." and remind them later.

Note: git does not keep empty folders, and `data/` and `ptb-xl-dataset/` are ignored, so
explain these data folders in the main README only.

---

## 8. Make the git repo

In the clean folder only:

```bash
git init
git add .
git status            # look at the list before committing
```

Before committing, check:
- No file bigger than 5 MB is staged (except LFS files, if Option B).
  You can list staged files with sizes, e.g. `git ls-files -s` plus a size check, or a short Python script.
- No `.npz`, no dataset files, no `src/`, `cache/`, `analysis/`.
- All notebooks, all plan `.md`, all `*_explained.md`, and `results/EXP*/summary*.md` are staged.

Then:

```bash
git commit -m "First version: notebooks, plans, explanations and results for EXP01-EXPnn"
```

If git asks for a name/email, ASK THE USER what to use (do not invent one).

---

## 9. (For the user) How to share with co-authors

Claude Code does **not** do this part. Tell the user these steps in the report:

1. Make a new **private** repository on GitHub (no README, no .gitignore — we already have them).
2. In the clean folder:
   `git remote add origin https://github.com/<user>/<repo>.git` then `git push -u origin main`
   (or `master`, whichever `git branch` shows).
3. On GitHub: Settings → Collaborators → add the co-authors.
4. If Option C was used: upload the zip and put the link into the README, then commit and push again.

---

## 10. Final checks and report

Run these checks and show the results to the user:

1. **Counts**: number of notebooks, plan files, explained files, figures, tables copied.
   Compare with the working folder: every `EXP*.ipynb`, plan `.md` and `*_explained.md` must
   be in the clean copy. List any that are missing.
2. **Size**: total size of the clean folder (should be small, roughly a few MB to ~10 MB
   without big files).
3. **Notebooks open**: load every `.ipynb` with `nbformat.read(..., as_version=4)` and
   `nbformat.validate` — all must pass.
4. **Paths still work**: check that each notebook only uses relative paths under
   `PROJECT_DIR` (no `C:\Users\...` or `E:\...` in code).
5. **Working folder untouched**: confirm nothing in
   `E:\Education\Researches\Machine Learning Course Research Paper` was changed.
6. **Git**: show `git log --oneline` and `git status` (should be clean).

Then write a short report in simple English:
- where the clean folder is,
- what was copied and what was left out (and why),
- what the user chose at each "ASK THE USER" point,
- anything private found and what was done,
- what the user should do next (section 9).
