# PTB-XL Dataset Guide

A plain-English guide to the dataset used in our paper on adaptive ECG classification.
The numbers come from our own data check (`analysis/01_explore_data_output.txt`) unless marked otherwise.

---

## 1. What is PTB-XL?

PTB-XL is a large, free, public collection of **ECG recordings** (heart signal recordings).

| Fact | Value |
|---|---|
| Recordings | 21,837 |
| Patients | 18,885 |
| Length of each recording | 10 seconds |
| Leads per recording | 12 |
| Sampling rates given | 500 Hz and 100 Hz (we use 100 Hz) |
| Where recorded | Germany (Physikalisch-Technische Bundesanstalt, PTB), collected 1989 to 1996 |
| Published | 2020, in *Scientific Data* (Wagner et al.) |
| Where to get it | PhysioNet (physionet.org) |
| License | Free to use with citation (CC BY 4.0) |

**What type of data is it?** It is a **time-series signal dataset**, not an image dataset.
Each recording is a grid of numbers. Rows are time steps and columns are leads.
Each number is a voltage in millivolts (mV).

**Is it multimodal?** Not really. The main data is the ECG signal. It also has a small table of
patient details (age, sex, height, weight) and a short doctor's report in text. A safe way to say it
in the paper: *"a large public 12-lead ECG dataset with patient metadata."*

---

## 2. Key words explained

| Word | Simple meaning |
|---|---|
| **ECG** | Electrocardiogram. A recording of the heart's electrical activity. |
| **Electrode** | A sticky pad placed on the skin. A standard ECG uses 10. |
| **Lead** | One "view" of the heart's signal, made by comparing electrodes. Like one camera angle. |
| **Sampling rate (Hz)** | How many readings per second. 100 Hz = 100 numbers per second. |
| **Time series** | Data measured over time, one value after another. |
| **Label** | The correct answer for a recording (its diagnosis). |
| **Multi-label** | One recording can have more than one correct label at the same time. |
| **Fold** | One of 10 equal parts the dataset is split into. |
| **Metadata** | Extra information about the patient or recording (age, sex, device). |
| **SCP code** | A short standard code a doctor uses for a finding, e.g. "IMI" = inferior heart attack. |

---

## 3. The 12 leads

A standard ECG has 10 electrodes: one on each arm and leg, and 6 across the chest.
The machine combines them into 12 leads.

**Limb leads (6)** look at the heart from the front (up/down and left/right):

| Lead | Looks at the heart from |
|---|---|
| I | the left side |
| II | below (often the clearest lead for rhythm) |
| III | below, on the right |
| aVR | the right shoulder (mostly a mirror image of the others) |
| aVL | the left shoulder |
| aVF | straight below (the feet) |

**Chest leads (6)** look at the heart from the side (front-to-back):

| Lead | Placed | Sees mostly |
|---|---|---|
| V1, V2 | next to the breastbone | right side of the heart and the middle wall (septum) |
| V3, V4 | over the front of the heart | front wall |
| V5, V6 | left side, under the armpit | left side wall |

### Why we use only 8 leads (I, II, V1 to V6)

Leads III, aVR, aVL and aVF are **calculated from leads I and II**. They add no new information:

- III = II − I
- aVR = −(I + II) / 2
- aVL = I − II / 2
- aVF = II − I / 2

Our data check confirmed this: these formulas match the real leads with only about 0.5% error.
If we kept them, the agent could "ask" for a lead it could already work out, which would be unfair.
The 6 chest leads each come from their own electrode, so each one is real new information.

### Why leads matter for our paper

Different problems show up best in different leads. For example, a heart attack in the front wall
shows mostly in V1 to V4, and one in the bottom wall shows in II, III and aVF.
This is the main idea behind our agent: choosing the next lead wisely should help.

---

## 4. What the files look like

| File / folder | What it holds | Did we use it? |
|---|---|---|
| `ptbxl_database.csv` | One row per recording: patient id, age, sex, height, weight, fold, diagnosis codes, file paths, noise notes | Yes: labels, folds, age, sex, file paths |
| `scp_statements.csv` | Lookup table: turns each diagnosis code into a bigger class | Yes: to build our 5 classes |
| `records100/` | The ECG signals at 100 Hz, in WFDB format | Yes: the actual signals |
| `records500/` | The same signals at 500 Hz | No |

**WFDB format:** a standard format for medical signals. Each recording has a `.dat` file (the numbers)
and a `.hea` file (a small header describing them). We read them with the `wfdb` Python library.

**Our cache:** reading 21,000+ files is slow, so EXP01 saved all signals once into
`results/EXP01/signals_100hz_8leads.npz` (a NumPy file for big arrays). Later notebooks load this file.

**Shape of the data:** all recordings together form an array of shape **(21837, 1000, 12)**:
21,837 recordings × 1,000 time points (10 s × 100 Hz) × 12 leads. We keep 8 of the 12 leads.

---

## 5. Labels (what we predict)

### How labels were made

Cardiologists (heart doctors) read each ECG and wrote a report. Each finding was turned into an
**SCP code**, and each code got a **likelihood** from 0 to 100 (how sure the doctor was).
There are 71 different codes in three groups: diagnostic, form (shape of the wave) and rhythm.
We only use the **diagnostic** ones.

### From codes to 5 superclasses

The `scp_statements.csv` file groups the diagnostic codes into **5 superclasses**.
This is the standard grouping that most PTB-XL papers use.

| Class | Full name | Simple meaning | Records | % of all |
|---|---|---|---|---|
| **NORM** | Normal ECG | The heart signal looks healthy | 9,528 | 43.6% |
| **MI** | Myocardial Infarction | Damage from a heart attack | 5,486 | 25.1% |
| **STTC** | ST/T Change | Changes in the ST/T part of the heartbeat wave, often linked to poor blood flow | 5,250 | 24.0% |
| **CD** | Conduction Disturbance | The electrical signal travels through the heart in an unusual way (e.g. a "block") | 4,907 | 22.5% |
| **HYP** | Hypertrophy | The heart muscle has become thicker than normal | 2,655 | 12.2% |

(Percentages add up to more than 100% because one recording can have several classes.)

### Multi-label: how many classes per recording

| Classes per recording | Recordings |
|---|---|
| 0 (no class) | 407 |
| 1 | 16,272 |
| 2 | 4,079 |
| 3 | 920 |
| 4 | 159 |

About 1 in 4 recordings has 2 or more classes. The most common pairs are CD+MI (1,302) and HYP+STTC (783).

**What we did:** we dropped the 407 recordings with no class, leaving **21,430**.

**Class imbalance:** NORM is almost 4 times more common than HYP. This is why we report **macro AUROC**
(the average score over the 5 classes, each class counted equally), so rare classes are not ignored.

---

## 6. Patient details (metadata)

| Field | Missing | Notes |
|---|---|---|
| Age | 0.4% | Mean 59.8, median 62, range 2 to 95 |
| Sex | 0% | 0 = male (11,379), 1 = female (10,458) |
| Height | 68.0% | Mostly missing |
| Weight | 56.8% | Mostly missing |

**Age matters:** NORM patients are younger (mean 52) than patients in the other classes (mean about 66).
So age is a useful hint for the model.

### Why we dropped height and weight (data leakage)

Whether weight is **missing** is linked to the answer: weight is filled in for 55% of NORM records
but only 28% of MI records. A model could learn "weight is missing, so probably not normal".
That is a shortcut that would not work in real life. This kind of hidden hint is called **leakage**.
So we only use **age and sex**.

---

## 7. The 10 folds (how data is split)

The creators already split the data into **10 folds** (`strat_fold` column). The split has two key properties:

1. **No patient is in two folds.** Our check found 0 patients across folds. So the model is never tested
   on a patient it has already seen.
2. **Each fold has a similar mix of classes** (this is what "stratified" means). Every fold has about
   2,180 records, about 950 NORM and about 265 HYP.

Folds 9 and 10 are special: **100% of their labels were checked by a second doctor**
(about 67% in the other folds). So they have the cleanest labels. The creators recommend:

| Folds | Our use |
|---|---|
| 1 to 8 | **Training** (17,111 records after dropping no-class ones) |
| 9 | **Validation**: tuning, picking the best epoch, calibration (2,156 records) |
| 10 | **Final test**: locked away, used only once at the very end |

**Why fold 10 stays locked:** if we look at the test set while making choices, our final score becomes
too optimistic. Keeping it untouched makes our results honest.

---

## 8. Signal quality and noise

Technicians marked recordings that have problems:

| Problem | Simple meaning | Records | % |
|---|---|---|---|
| Static noise | Steady background fuzz | 3,262 | 14.9% |
| Extra beats | Extra, out-of-rhythm heartbeats | 1,954 | 8.9% |
| Baseline drift | The whole signal slowly floats up and down (e.g. from breathing) | 1,607 | 7.4% |
| Burst noise | Short sudden spikes of noise | 613 | 2.8% |
| Pacemaker | Patient has a pacemaker | 293 | 1.3% |
| Electrode problems | A pad was loose or misplaced | 30 | 0.1% |

About **23%** of recordings have at least one noise, drift or electrode flag. This is spread fairly
evenly over classes (20% to 26%) and folds (21% to 25%), so noise is not a hidden hint about the label.

Other checks: no missing values (NaN) in the signals, only 1 recording with a flat lead,
and 25 recordings with a very large spike (over 10 mV).

**Why this matters for us:** real ECGs are often noisy. Our paper tests how the agent behaves under
noise and missing leads, so knowing the natural noise level helps us design and explain those tests.

---

## 9. Recording devices

Recordings come from several Schiller ECG machines. The most common are CS100 (6,140), CS-12 (4,048)
and AT-6 C 5.5 (3,952). Different machines may give slightly different signals. We do not use this
field as input, but it is worth mentioning as a possible source of variation.

---

## 10. Summary of our setup

| Choice | What we did | Why |
|---|---|---|
| Sampling rate | 100 Hz (1,000 points per lead) | Enough detail for these 5 classes, much faster to train |
| Leads | 8: I, II, V1 to V6 | The other 4 can be calculated from I and II |
| Labels | 5 diagnostic superclasses, multi-label | Standard PTB-XL benchmark task |
| Removed | 407 records with no class | Nothing to learn from them |
| Inputs | ECG + age + sex | Height/weight leak the label |
| Split | Folds 1–8 train, 9 validation, 10 test | Official recommended split, no patient overlap |
| Main metric | Macro AUROC | Fair to rare classes |
| EXP01 result | 0.926 macro AUROC on fold 9 (8 leads), 0.838 with 1 random lead | Shows more leads help, which motivates the agent |

---

## 11. Sentences you can adapt for the paper

> We use PTB-XL [1], a large publicly available dataset of 21,837 clinical 12-lead ECG recordings
> of 10 s length from 18,885 patients. Following the standard benchmark [2], we use the 100 Hz version
> and the five diagnostic superclasses (NORM, MI, STTC, CD, HYP) as a multi-label task, removing
> 407 records without a superclass label. Because limb leads III, aVR, aVL and aVF are linear
> combinations of leads I and II, we use eight independent leads (I, II, V1–V6). We follow the
> recommended patient-wise stratified split: folds 1–8 for training, fold 9 for validation, and the
> fully human-validated fold 10 as the held-out test set. Age and sex are used as additional inputs;
> height and weight are excluded because their missingness is correlated with the diagnosis.

---

## 12. References

1. P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, T. Schaeffter.
   "PTB-XL, a large publicly available electrocardiography dataset." *Scientific Data* 7, 154 (2020).
2. N. Strodthoff, P. Wagner, T. Schaeffter, W. Samek. "Deep Learning for ECG Analysis: Benchmarks and
   Insights from PTB-XL." *IEEE Journal of Biomedical and Health Informatics* 25(5), 1519–1528 (2021).
3. A. L. Goldberger et al. "PhysioBank, PhysioToolkit, and PhysioNet." *Circulation* 101(23), e215–e220 (2000).

Please double-check the reference details against the original papers before submitting.
