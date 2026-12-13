# Experiment 1 explained in simple words

This file explains Experiment 1 (EXP01) from start to end. It uses the real numbers from
`results/EXP01/`. You don't need to read the code to follow it.

Section 0 is a short story without technical words, for a quick first read.
Sections 1 to 9 give the full details.

---

## 0. The simple story (read this first)

### The problem
Imagine a hospital. A patient's heart test (an ECG) gives **8 "photos" of the heart**, each
taken from a different angle. These photos are called **leads**. Sometimes the doctor only has
1 or 2 photos. Taking more photos costs time.

### What we want to build: the agent
We want to build a **smart assistant** (the **agent**). It looks at the photos it has, then makes a choice:
- **"I'm sure. It's a heart attack."** (diagnose)
- **"I need one more photo, from this angle."** (ask for more)
- **"I'm not sure. Let a real doctor check."** (pass it on)

This decision-making assistant is the **agentic AI** part of the paper and its main idea.

### What Experiment 1 did: train the student
Before the assistant can make choices, something must be able to **read** the photos.
So we trained a **student** (the classifier model).
- We showed the student about **17,000 heart tests**, each with the right answer.
- Sometimes we **covered some photos**, so it also learned to guess with fewer photos.
- Then we gave it a test of about **2,000 new heart tests** it had never seen.

### How did the student do?
We grade it out of 100. Flipping a coin gets 50. A perfect student gets 100.
- With all 8 photos: **about 93 out of 100**
- With just 1 photo: **about 84 out of 100**

Expert models in published papers also get about 93. So our student is about as good
as the experts.

### Two helpful comparisons
- **Folds are like a textbook and exams.** The data is split into 10 parts (folds).
  Folds 1 to 8 are the **textbook** (the student learns from them). Fold 9 is the
  **practice exam** (we check the student while we try settings). Fold 10 is the
  **final exam**. We use it only once, at the very end. Looking at it earlier is like
  seeing the exam questions before the exam, and the score becomes fake.
- **Epochs are like reading the textbook again.** One epoch = reading the whole textbook
  once. We did 40 epochs, so the student read it 40 times. Too few, and it doesn't learn
  enough. Too many, and it starts **memorising** the textbook instead of understanding it.
  Then it does well on the textbook but badly on new patients (this is called **overfitting**).

### What comes next
The student is ready. Next, we compare simple assistants (Experiment 2), and then we build
the smart assistant that uses the student to decide: diagnose, ask for another photo, or
pass to a doctor. See section 8.

---

## 1. The big picture: what is the paper about?

An ECG (electrocardiogram) records the electrical activity of the heart. A normal ECG has
12 **leads**. Each lead is a view of the same heartbeat from a different angle.

Sometimes not all leads are available, or some are noisy. Your paper asks:
**"If a computer sees only some leads, can it decide whether to:**
1. **give a diagnosis now,**
2. **ask for one more lead, or**
3. **say 'I'm not sure' and pass the case to a doctor?"**

To build that "smart helper", we first need a **classifier**: a model that looks at the
leads it has and says how likely each heart problem is.

**EXP01 builds and tests that classifier.** It is the foundation. Everything later
(the helper, the comparisons, the noise tests) uses this model.

---

## 2. The data: PTB-XL

- **What it is:** a free public dataset of about **21,800 ECG recordings** from about
  18,900 patients. Each recording is **10 seconds** long.
- **Speed:** we use the 100 Hz version. That means 100 measurements per second, so
  **1000 numbers per lead** for 10 seconds.

### Why 8 leads, not 12?
4 of the 12 leads (III, aVR, aVL, aVF) are worked out from leads I and II with simple
maths, for example **III = II − I**. They add no new information. So we keep the
8 leads that are really measured: **I, II, V1, V2, V3, V4, V5, V6**.
- I and II are **limb leads** (electrodes on the arms and legs).
- V1 to V6 are **chest leads** (electrodes across the chest).

### The 5 classes (types of diagnosis)
| Class | Meaning | Records (folds 1 to 9) |
|---|---|---|
| NORM | Normal ECG | 8,564 |
| MI | Myocardial infarction (heart attack damage) | 4,933 |
| STTC | ST/T changes (changes in one part of the heartbeat wave) | 4,727 |
| CD | Conduction disturbance (the signal travels through the heart wrongly) | 4,409 |
| HYP | Hypertrophy (thickened heart muscle) | 2,392 |

### Multi-label
One recording can have **more than one** class at the same time, for example MI + CD.
So the model does not pick one answer. It answers **5 separate yes/no questions**:
"Is it NORM? Is it MI? Is it STTC? ..."

### Folds: how the data is split
PTB-XL comes already split into **10 folds** (groups). Each patient is in only one fold,
so the same person never appears in two groups.

| Folds | Used for | Records |
|---|---|---|
| 1 to 8 | **Training**: the model learns from these | 17,111 |
| 9 | **Validation**: we check the model on these | 2,156 |
| 10 | **Final test**: locked, not touched at all | not loaded |

**Think of it as a textbook and exams:** folds 1 to 8 are the textbook, fold 9 is the
practice exam, and fold 10 is the final exam.

**Why lock fold 10?** If we look at the test data while we build and tune things, we
start (without meaning to) choosing what works best *on that data*. Then the final score
looks better than it really is. Keeping fold 10 locked until the very end gives an
honest final score for the paper. In EXP01, fold 10 is removed in the very first data
step, before anything else.

**Why does it matter that each patient is in one fold?** If the same patient were in
both training and validation, the model could just "recognise the person" instead of
learning the disease. The notebook checks this: **0 patients** are in both sets.

---

## 3. The notebook, section by section

The notebook is `experiments/EXP01_baseline.ipynb`. Here is what each section does and why.

| # | Section | What it does | Why |
|---|---|---|---|
| 0 | Setup | Loads the libraries, fixes the random seed (0), picks the GPU | The same seed gives the same result if you run it again |
| 1 | Settings | Puts all settings in one place (8 leads, 5 classes, 40 epochs, ...) | Easy to find and change |
| 2 | Load the table + drop fold 10 | Reads the patient table (21,837 records), removes fold 10, leaving 19,634 | Keeps the final test set locked |
| 3 | Make the 5 classes | Turns the detailed diagnosis codes into the 5 classes. Drops 367 records with no class | The model needs simple yes/no targets |
| 4 | Split by fold | Folds 1 to 8 for training, fold 9 for validation. Checks that no patient is in both | Fair testing |
| 5 | Load the signals | Reads each ECG file and keeps the 8 leads. Saves them to a file so the next run is fast | Gives the raw data: 19,267 records × 8 leads × 1000 numbers |
| 6 | Age and sex | Gives the model 3 extra numbers: scaled age, "age missing" flag, sex | Age and sex help a little with diagnosis |
| 7 | Normalise | Scales each lead so it has mean 0 and spread 1, using the **training set only** | Neural networks learn better with scaled numbers. Using only training data avoids peeking at validation |
| 8 | Random lead hiding | In every training example, keeps a random number of leads (1 to 8) and hides the rest | So one model works with **any** set of leads |
| 9 | The model | Builds the 1D ResNet (about 2.25 million learnable numbers) | The "brain" that reads the ECG |
| 10 | Training/testing tools | Defines the loss, one training round, prediction and AUROC | The building blocks for steps 11 to 15 |
| 11 | Quick test (1 epoch) | Trains a short time to check everything works and to estimate the time | Catches bugs before the long run |
| 12 | Full training (40 epochs) | Trains a fresh model for 40 rounds and saves it | The real result |
| 13 | Training curves | Plots the loss and the validation score over the epochs | To see if learning went well |
| 14 | Score with different leads | Tests with all 8, limb only, chest only, each single lead, and random 1 to 8 leads | To see how much each lead helps |
| 15 | Score vs number of leads | Plots the score for 1 to 8 random leads | A picture of "more leads = better" |
| 16 | Save | Saves the settings, history and summary | So results are kept |

### Why not use height and weight?
Height and weight are missing much more often for some classes. For example, weight is
known for 55% of NORM records but only 28% of MI records. So just *"is weight missing?"*
gives the model a hint about the answer. That is a shortcut that would not work in real
life, so we leave them out.

---

## 4. How the model learns

### The model: a 1D ResNet
- **"1D":** the input is a signal over time (a line of numbers), not an image.
- **Convolution:** a small window slides along the signal and looks for shapes, like a
  sharp spike or a dip. Early layers find simple shapes. Deeper layers combine them into
  bigger patterns (for example "this wave looks like old heart attack damage").
- **"ResNet" (residual network):** each block also passes its input straight through
  (a "shortcut"). This makes deep networks much easier to train.
- **Pooling:** at the end, the model summarises the whole 10 seconds into one list of
  features (using the average and the maximum over time).
- **Head:** it adds age, sex and the lead mask, and gives **5 outputs**, one per class.
  Each output is turned into a probability between 0 and 1.

### Hiding leads (masking)
Hidden leads are set to zero. But a lead can also be truly flat (zero), so the model also
gets a **mask**: 8 numbers saying which leads are seen (1) or hidden (0). Then it can
tell "missing" apart from "flat".

Example from the notebook: mask `[0, 0, 1, 1, 1, 0, 1, 0]` keeps V1, V2, V3 and V5.

Because the hidden leads change randomly in every training example, the model learns to
work with **any** set of leads. The future helper needs exactly that.

### Epochs, batches and loss
- **Batch:** the model looks at 128 ECGs at a time, then adjusts itself a little.
- **Epoch:** one full pass over all 17,111 training ECGs, like reading the whole textbook
  once. We do **40 epochs**, so the model reads the textbook 40 times.
- **Loss:** a number that says how wrong the model is. Lower is better. We use
  **binary cross-entropy**, which scores each of the 5 yes/no answers.
  It is small when the model gives high probability to the right answers.
- **Optimizer (AdamW) and learning rate (0.001):** the rule for how big each adjustment is.
  The **OneCycle** schedule starts with small steps, goes bigger, then ends with very small
  steps to settle down.
- **Dropout (0.3):** during training, 30% of some connections are switched off at random.
  This stops the model from relying too much on any one thing.

### Overfitting (memorising)
If you train too long, the model starts to **memorise** the training ECGs instead of
learning general patterns. You can see it when:
- the training loss keeps going down, **but**
- the validation score stops improving (or gets worse).

---

## 5. How the testing works

After training, we give the model the **fold 9** ECGs, which it never trained on.
For each ECG it gives 5 probabilities. We compare them with the true labels using **AUROC**.

### What is AUROC? A simple example
Take one class, say MI. Pick **one random patient who has MI** and **one random patient
who does not**. AUROC is the chance that the model gives the MI patient a **higher** MI
probability than the other patient.

- **AUROC = 1.0:** perfect. The sick patient always gets the higher score.
- **AUROC = 0.5:** no better than flipping a coin.
- **AUROC = 0.926:** in about 93 out of 100 such pairs, the model ranks them correctly.

Example with 4 patients:
| Patient | Has MI? | Model's MI probability |
|---|---|---|
| A | yes | 0.80 |
| B | yes | 0.40 |
| C | no | 0.50 |
| D | no | 0.10 |

The pairs are (A,C) correct, (A,D) correct, (B,C) **wrong** (0.40 < 0.50) and (B,D) correct.
So 3 of 4 pairs are right: **AUROC = 0.75**.

**Macro AUROC** = the average of the 5 class AUROCs. Each class counts the same,
even the small ones like HYP.

AUROC does not need a cut-off point like "above 0.5 means yes". It only checks whether
sick patients are **ranked** above healthy ones.

---

## 6. The results

Training took **18.6 minutes** on your RTX 3050 laptop GPU.

### Main score
With all 8 leads: **macro AUROC 0.926** on fold 9.

### Score by number of leads (random leads, average of 3 repeats)
| Leads shown | Macro AUROC |
|---|---|
| 1 | 0.838 |
| 2 | 0.878 |
| 3 | 0.893 |
| 4 | 0.905 |
| 5 | 0.911 |
| 6 | 0.919 |
| 7 | 0.922 |
| 8 | 0.926 |

**What it means:** more leads always help, but each extra lead helps **less** than the one
before. Going from 1 to 2 leads gives +0.040. Going from 7 to 8 gives only +0.004.
This is good news for your paper: a smart helper can often **stop early** without losing much.

### Fixed lead groups
| Lead set | Macro AUROC |
|---|---|
| All 8 | 0.926 |
| Chest only (V1 to V6) | 0.906 |
| Limb only (I + II) | 0.883 |

### Single leads
V1 to V6 are electrodes placed across the chest, from the middle (V1, V2) to the left side
(V5, V6). V5 sits on the left side of the chest and gives the best single-lead score.
V2 sits near the middle and gives the weakest.

| Lead | AUROC | |
|---|---|---|
| V5 | 0.873 | best |
| V6 | 0.871 | |
| II | 0.846 | |
| V4 | 0.844 | |
| I | 0.829 | |
| V3 | 0.814 | |
| V1 | 0.813 | |
| V2 | 0.806 | weakest |

### By class (all 8 leads vs 1 random lead)
| Class | All 8 leads | 1 random lead |
|---|---|---|
| NORM | 0.946 | 0.885 |
| CD | 0.932 | 0.833 |
| STTC | 0.929 | 0.853 |
| MI | 0.928 | 0.819 |
| HYP | 0.893 | 0.799 |

- **NORM** is the easiest. A normal ECG looks normal in most leads.
- **HYP** is the hardest. It is also the smallest class.
- **The best lead depends on the class.** V1 alone is the weakest lead for STTC (0.757),
  but it does well for CD (0.854). V5 alone is excellent for STTC (0.913). For MI, no single
  lead is very good (all about 0.81 to 0.83). This
  supports the idea in your paper that the "best next lead" can be different for each case.

### Was the training healthy?
- **Loss:** went down from 0.526 to 0.229. Good.
- **Validation score:** went up quickly, then levelled off around **epoch 25 to 30**. The best
  was **0.928 at epoch 30**, and the final (epoch 40) was 0.926.
- **A little memorising:** the training loss kept falling after epoch 30, but the
  validation score did not improve. It did not hurt the result, but more epochs would not help.
- **No warning signs:** the score is above 0.85, it rises with more leads, and the loss
  never became NaN.

---

## 7. Is 0.926 a good score?

Yes. The well-known PTB-XL benchmark paper (Strodthoff et al., 2020) reports about
**0.93** macro AUROC for its best models on these 5 classes.

This is only a rough comparison:
- They tested on fold 10. We used fold 9.
- They used all 12 leads, and their models were not trained to handle missing leads.

So our model is in the normal range. It also has the extra skill of working with fewer leads.

---

## 8. What comes next: Experiment 2

**Status: Experiment 2 is planned but not started. None of the assistants A, B or C
below are built yet.**

### Why we need Experiment 2: "great compared to what?"
Say our smart assistant (the agent) turns out great. A reader of the paper will ask:
**"Great compared to what?"** So we need some simple, not-so-smart assistants to compete
against. If the agent beats them, the paper proves its point. These simple assistants are
called **baselines**.

### The 3 simple assistants (baselines)
| Assistant | How it works | In simple words |
|---|---|---|
| **A: fixed order** | Asks for leads in the same order every time, like a checklist (lead 1, then 2, then 3, ...) | Never thinks about which lead would help most for *this* patient |
| **B: sees everything, passes hard cases** | Always looks at all 8 leads. If it is unsure, it passes the patient to a doctor | Uses the most data, but always pays the full cost |
| **C: checklist, but stops when sure** | Follows the fixed order, but stops early once it is confident. If still unsure after 8 leads, it passes to a doctor | **The toughest rival** |

Our smart assistant must beat all three. It must be at least as accurate while using fewer
leads, or more accurate at the same cost. C is the hardest to beat.

### First check: is the student honest about how sure it is? (calibration)
AUROC (section 5) only checks whether the student **ranks** sick patients above healthy ones.
It does not check whether its probabilities can be trusted.

All of these assistants rely on the student saying things like "I'm 90% sure". But some
students are **overconfident**: they say "90% sure" but are right only 70% of the time.
So first we check this. The check is called **calibration**.

If the student is overconfident, we apply a simple fix called **temperature scaling**.
It makes the student **more humble**: it gently pulls its probabilities away from 0% and 100%,
so "90% sure" really means right about 90% of the time. It does not change the ranking,
so the AUROC stays the same.

Experiment 1 did not track the validation loss, so we can't see calibration yet.
Experiment 2 will measure it.

### One fairness rule: split the practice exam in half
We split fold 9 into **two halves**. We **tune** the assistants on half 1 (for example, choose
the temperature and the "how sure is sure enough" thresholds), then **grade** them on half 2.
This is like not grading a student on the same questions they practised with. Fold 10 stays
locked.

### What Experiment 2 does NOT do
- **It trains nothing new.** It reuses the student (the model) from Experiment 1.
- **No ensemble yet.** An ensemble means training several students and letting them vote,
  which usually gives better and more honest answers. It is planned as a **later experiment**.

### The overall plan
| Step | What | Status |
|---|---|---|
| 1 | Train the base model (the student) | **Done (EXP01)** |
| 2 | Calibration check + simple assistants A, B, C | Next |
| 3 | Build the smart assistant (the agent) | Later |
| 4 | Main tests: agent vs A, B, C | Later |
| 5 | Noise tests (noisy or missing leads) | Later |
| 6 | Write the paper | Later |
| 7 | Final check on fold 10 (once) | At the very end |

---

## 9. Glossary

| Word | Simple meaning |
|---|---|
| ECG | A recording of the heart's electrical activity |
| Lead | One view of the heart's signal, from one angle |
| Limb leads / chest leads | Leads from electrodes on the arms and legs / across the chest |
| Hz (hertz) | Measurements per second. 100 Hz = 100 per second |
| Class / superclass | A type of diagnosis (NORM, MI, STTC, CD, HYP) |
| Multi-label | One record can have several classes at once |
| Fold | One of the 10 groups the data is split into |
| Training set | The data the model learns from (folds 1 to 8) |
| Validation set | The data we use to check the model while building it (fold 9) |
| Test set | Data locked until the very end for the final honest score (fold 10) |
| Data leakage | When information from the test data sneaks into training and makes scores look too good |
| Normalising | Scaling numbers to a standard range (mean 0, spread 1) |
| Mask / masking | Marking which leads are seen (1) or hidden (0) |
| Neural network | A model made of many layers of simple maths that learns from examples |
| Convolution | A small sliding window that looks for shapes in the signal |
| ResNet | A neural network with shortcuts that make deep networks easier to train |
| Parameter | One number the model learns. Our model has about 2.25 million |
| Batch | A small group of examples processed together (128 here) |
| Epoch | One full pass over all the training data |
| Loss | A number that says how wrong the model is. Lower is better |
| Binary cross-entropy | The loss used for yes/no questions |
| Learning rate | How big each learning step is |
| Optimizer (AdamW) | The method that updates the model after each batch |
| Dropout | Randomly switching off some connections during training to avoid memorising |
| Overfitting | When the model memorises the training data and stops getting better on new data |
| Seed | A starting number for randomness, so a run can be repeated exactly |
| Probability | A number from 0 to 1 that says how likely something is |
| AUROC | How well the model ranks sick patients above healthy ones (0.5 = coin flip, 1.0 = perfect) |
| Macro AUROC | The average AUROC over the 5 classes |
| Calibration | Whether the probabilities can be trusted ("80% sure" is right 80% of the time) |
| Temperature scaling | A simple fix that makes the probabilities more trustworthy |
| Benchmark | A known result from other researchers to compare against |
| Agent (agentic AI) | A system that makes its own decisions step by step: here, diagnose, ask for another lead, or pass to a doctor |
| Baseline | A simple method to compare our method against |
| Abstain / pass to a doctor | The model chooses not to answer because it is unsure |
| Ensemble | Several models trained separately that vote on the answer |
