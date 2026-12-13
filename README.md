# Adaptive Multi-Label ECG Classification under Availability and Signal Quality Shifts

**Selective prediction and cost-aware lead acquisition on PTB-XL**

Authors: `<ADD NAMES HERE>`

## The story in one paragraph

An ECG gives several "photos" of the heart, each from a different angle. These photos are called **leads**. We use 8 of them (I, II, V1–V6).
A **student** (a neural network) reads the photos and says which of 5 heart problem groups the patient has. The 5 groups are NORM, MI, STTC, CD and HYP, and a patient can have more than one (multi-label).
A **team** of 5 students (an ensemble) votes, which gives better answers.
On top of that, a smart **assistant** (the agent) decides for each patient whether to:
- give the answer now,
- ask for one more photo (and which one), or
- say "not sure" and pass the patient to a human (abstain).

Every extra photo costs 1 unit. We compare the assistant with simple rivals at the **same cost** or the **same coverage** (the share of patients who get an answer):
- **A:** a fixed checklist of photos.
- **B:** look at all 8 photos, then pass the unsure patients to a human.
- **C:** stop as soon as the team feels sure.

We test on clean recordings, and also when some leads are **missing** or **noisy** (real noise from the MIT-BIH Noise Stress Test Database).

## Main results so far

All numbers are macro F1 on the fold-9 test half. They are copied from the summary files named in the last column.

| What | Result | Source |
|---|---|---|
| One student, all 8 leads | macro AUROC 0.926 | `results/EXP01/summary.md` |
| Best fixed lead order | V5 → V1 → II → I → V2 → V3 → V6 → V4 | `results/EXP02/summary.md` |
| Team of 5 vs one student, 3 leads | F1 0.7268 vs 0.7149 ± 0.0123 | `results/EXP03/summary.md` |
| Clean data, cost ~3: assistant vs checklist (A team) | 0.7276 vs 0.7268 (difference +0.0008 [−0.0148, +0.0159], a tie) | `results/EXP04/summary.md` |
| Clean data, 3 leads: "cheating" oracle that knows the answer | 0.8666 (shows there is room to improve) | `results/EXP04/summary.md` |
| Clean data, 80% coverage: B team (8 leads) | 0.7780, still the best way to pass patients to a human | `results/EXP04/summary.md` |
| Extreme noise (N2-extreme), cost ~3: noise-aware assistant vs A team | 0.7001 vs 0.6365 (+0.0636 [+0.0428, +0.0848]) | `results/EXP05/summary.md` |
| Same, vs checklist + simple "drop noisy lead" rule | +0.0182 [−0.0000, +0.0369] (on the edge) | `results/EXP05/summary.md` |

**In short:**
- On clean data, a good fixed order is very hard to beat.
- Adapting to each patient helps only when leads are badly broken.
- Even then, most of the gain comes from noticing and dropping bad leads.

For more, read the simple walk-throughs: [EXP01](experiments/EXP01_explained.md), [EXP02](experiments/EXP02_explained.md), [EXP03](experiments/EXP03_explained.md), [EXP04](experiments/EXP04_explained.md), [EXP05](experiments/EXP05_explained.md).

## Folder map

```
experiments/            notebooks (EXPnn_*.ipynb), plans (EXPnn_*.md), simple explanations (EXPnn_explained.md)
  GIT_REPO_SETUP.md     how this repository was built
results/EXPnn/          summaries, figures and small tables made by each notebook
docs/                   extra guides (PTB-XL_dataset_guide.md)
PTB-XL_Download.ipynb   helper to download the dataset
requirements.txt        Python packages
LICENSE                 license (not chosen yet)
```

Each experiment has three kinds of files:
- **Plan** (`EXP01_baseline.md`, …): what we planned and why.
- **Notebook** (`EXP01_baseline.ipynb`, …): the code, with its outputs saved.
- **Explained** (`EXP01_explained.md`, …): a simple walk-through of what happened.

Big files are **not** in the repo: the dataset, trained models (`*.pt`) and cached arrays (`*.npz`). Rerunning the notebooks rebuilds them.

## How to get the data

For a simple guide to the dataset, see [docs/PTB-XL_dataset_guide.md](docs/PTB-XL_dataset_guide.md).

1. **PTB-XL v1.0.1.** Download it from PhysioNet (https://physionet.org/content/ptb-xl/1.0.1/), or run `PTB-XL_Download.ipynb` (Kaggle mirror, needs `kagglehub`).
   - It must end up at exactly:
     `ptb-xl-dataset/versions/1/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/`
   - That folder must contain `ptbxl_database.csv`, `scp_statements.csv` and `records100/`.
   - Only the 100 Hz records (`records100/`) are used. `records500/` is not needed.
2. **MIT-BIH Noise Stress Test Database (NSTDB).** You don't need to do anything. `EXP05a_noise_logits.ipynb` downloads it into `data/nstdb/` the first time it runs (needs internet).

The folders `ptb-xl-dataset/` and `data/` are ignored by git.

## How to rerun, in order

Open Jupyter in the repo folder and run each notebook from top to bottom, in this order. Each one reads files that the earlier ones made.

| # | Notebook | What it makes | Needs | Device | Run time (from `run_info*.json`) |
|---|---|---|---|---|---|
| 1 | `EXP01_baseline.ipynb` | `results/EXP01/signals_100hz_8leads.npz` (signal cache, 617 MB, used by later notebooks) and the first model (seed 0) | PTB-XL | GPU | ~19 min training |
| 2 | `EXP02_baselines.ipynb` | fold-9 split, temperature, thresholds, greedy order, baselines A/B/C | EXP01 | GPU | not recorded (short, no training) |
| 3 | `EXP03_ensemble.ipynb` | 4 more models (seeds 1–4), team logits, team settings | EXP01, EXP02 | GPU | ~36 min training (about 9 min per seed) |
| 4 | `EXP04_agent.ipynb` | the assistant (agent) and its helpers, clean-data tests | EXP02, EXP03 | CPU | helpers ~5 min, total not recorded |
| 5 | `EXP05a_noise_logits.ipynb` | noisy-lead logits for 8 noise scenarios, missing-lead patterns, noise detector (downloads NSTDB) | EXP01, EXP02, EXP03 | GPU | ~40 min |
| 6 | `EXP05b_trouble_tests.ipynb` | robustness tests with missing and noisy leads | EXP02–EXP05a | CPU | ~18 min |

Times are from one laptop with an NVIDIA RTX 3050 Laptop GPU.

## Environment

- Python 3.13.
- Packages and versions are in `requirements.txt`.
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU.
- **Install PyTorch with CUDA from https://pytorch.org first** (pick the CUDA version for your PC), then run `pip install -r requirements.txt`. The `torch` line in `requirements.txt` alone may give you a CPU-only build.

## Fixed settings worth knowing

- 8 leads only (I, II, V1–V6), at 100 Hz, 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP).
- Folds 1–8 are for training. Fold 9 is split by patient into a **tune half** (1094 records) and a **test half** (1062 records).
- **Fold 10 is never loaded**. It is kept for a final test.
- Team of 5 models with seeds 0–4.
- Cost = number of leads taken (1 lead = 1 unit).

The plan files in `experiments/` give the full details.

## License and citation

- **Code:** see `LICENSE`. A license has not been chosen yet.
- **PTB-XL:** released under the Creative Commons Attribution 4.0 license (CC BY 4.0). *Please check this on the PhysioNet page.*
- **NSTDB:** released under the Open Data Commons Attribution License v1.0 (ODC-By). *Please check this on the PhysioNet page.*

If you use the data, please cite:
- Wagner, P., Strodthoff, N., Bousseljot, R.-D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data*, 7, 154.
- Moody, G. B., Muldrow, W. E., & Mark, R. G. (1984). A noise stress test for arrhythmia detectors. *Computers in Cardiology*, 11, 381–384.
- Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.
