# Experiment 2 explained in simple words

This file explains Experiment 2 (EXP02) from start to end. It uses the real numbers from
`results/EXP02/`. You don't need to read the code to follow it.

Section 0 is a short story without technical words, for a quick first read.
Sections 1 to 11 give the full details. Section 12 is a glossary of all the new words.

---

## 0. The simple story (read this first)

### Where we were
In Experiment 1 we trained a **student** (the classifier model). It reads the heart "photos"
(the **leads**) and says how likely each heart problem is. It scored about **93 out of 100**
with all 8 photos.

### What Experiment 2 did: build the rivals
Our final goal is a **smart assistant** (the **agent**) that decides, for each patient:
diagnose now, ask for one more photo, or pass the patient to a doctor.

If our smart assistant turns out great, a reader will ask: **"Great compared to what?"**
So in Experiment 2 we built **three simple assistants** to compete against. They are called
**baselines**. All three use the same student from Experiment 1. **Nothing new was trained.**

| Assistant | How it works, in simple words |
|---|---|
| **A: checklist** | Always asks for the photos in the same order, for every patient |
| **B: sees everything, passes hard cases** | Always looks at all 8 photos. If unsure, passes the patient to a doctor |
| **C: checklist, but stops when sure** | Follows the checklist order, but stops early once it feels sure |

### Before that: is the student honest about how sure it is?
Assistants B and C trust the student when it says "I'm 90% sure". So we first checked whether
"90% sure" really means "right 90% of the time". The student was **a little overconfident**.
We applied a small fix that makes it **more humble**, and after that its confidence was much more honest.

### What we found
1. **The best checklist order is V5, V1, II, I, V2, V3, V6, V4.** With only the first
   **4 photos** of this order, the student is **almost as good as with all 8**.
2. **Assistant B works.** If it passes the 20% hardest patients to a doctor, it gets more
   patients fully right on the rest (from 61% to 69%).
3. **Surprise: assistant C did not beat assistant A.** "Stop when you feel sure" was **not**
   better than a good fixed checklist with the same number of photos.

### Why the surprise is useful
It tells us that **a simple "stop when sure" rule is not smart enough**. To beat the checklist,
the agent needs to be smarter: choose **which** photo to ask for, for **each patient**, and use
better signals of doubt. One such signal can come from an **ensemble**: several students that
vote, where disagreement means "this patient is hard". That is planned next.

### The fairness rule we used
We split the practice exam (fold 9) into **two halves**. We made all our choices on half 1, and
we **graded** on half 2. This is like not grading a student on the same questions they practised
with. The final exam (fold 10) is still locked.

---

## 1. Why do we need Experiment 2?

The paper claims: **"an agent that picks leads one at a time, and can pass hard cases to a
doctor, is better than simple methods."** To prove a claim like this, we need:

1. **Simple methods to compare against** (baselines A, B and C).
2. **A fair way to compare**: at the **same cost** (the same number of leads used) or at the
   **same coverage** (the same share of patients answered). Otherwise a method could look good
   just because it uses more leads, or because it skips more patients.
3. **Trustworthy probabilities**, because B and C (and later the agent) decide based on how
   sure the model is.

EXP02 gives all three. Its most important output is the **comparison table** (section 10):
these are **the numbers the agent must beat**.

---

## 2. New words used in this experiment (short version)

The glossary in section 12 has all of them. These five are needed to read everything else:

- **Cost**: the average number of leads used per patient (1 to 8). Fewer leads = lower cost.
  In a real hospital, each extra lead takes time and effort.
- **Coverage**: the share of patients the method gives an answer for. The rest are passed to a
  doctor. 100% coverage = it never passes anyone on.
- **Abstain**: when the method says "I'm not sure" and passes the patient to a doctor.
- **Confidence of a record**: how sure the model is about one patient. Section 6 explains how we computed it.
- **Baseline**: a simple method that we compare our own method against.

---

## 3. The notebook, section by section

The notebook is `experiments/EXP02_baselines.ipynb`. It ran without errors.

| # | Section | What it does | Why |
|---|---|---|---|
| 0 | Setup | Loads the libraries, fixes the seed (0), picks the GPU | The same seed gives the same result if you run it again |
| 1 | Settings | All settings in one place (leads, classes, coverage levels, τ values) | Easy to find and change |
| 2a–2f | Rebuild the data | Repeats the EXP01 data steps **without changes**: drop fold 10, 5 classes, folds, load the saved signals, age/sex, normalise | The model only works correctly if the data is prepared exactly the same way |
| 3 | Load the model + sanity check | Loads `results/EXP01/model.pt` and checks that the score is still 0.9257 | Proves nothing broke between EXP01 and EXP02 |
| 4 | Split fold 9 in two halves | Tune half (1094 records) and test half (1062 records), by patient | Choose on one half, grade on the other (fairness) |
| 5 | Predict all 255 lead sets | Runs the model once for every possible group of leads and saves the outputs | Every method (and the agent later) can look up answers instantly |
| 6 | Calibration | Measures how honest the probabilities are, and fixes them with T = 1.28 | B, C and the agent rely on the probabilities |
| 7 | Class thresholds | Picks the yes/no cut-off for each class | Needed to turn probabilities into diagnoses |
| 8 | Scoring function | One function that gives AUROC, F1, exact match, cost and coverage | Every method is graded the same way |
| 9 | Baseline A | Fixed lead order (greedy, standard and random) | Rival 1 |
| 10 | Baseline B | All 8 leads, abstain on the least sure patients | Rival 2 |
| 11 | Baseline C | Greedy order, stop when sure (C1 abstains at the end, C2 does not) | Rival 3 |
| 12 | Comparison table | Compares the methods at the same cost and the same coverage | The numbers the agent must beat |
| 13 | Save | Saves settings, results and the summary | So results are kept |

The sections below explain each part in more detail.

---

## 4. Getting ready (notebook sections 2 to 5)

### 4.1 Rebuild the data exactly like EXP01
The model learned from data that was prepared in a certain way, for example scaled with the
training mean and std. If we prepare the data even a little differently, the model sees
"strange" numbers and gives worse answers. So these steps were **copied without changes**:

- 21,837 records in the file → 19,634 after removing fold 10 → 19,267 after dropping records with no class.
- Train 17,111 (folds 1–8) and validation 2,156 (fold 9). **0 patients** in both.
- The signals were loaded from the file EXP01 saved (`signals_100hz_8leads.npz`), so there was no slow re-reading.
- The training data was used **only** to compute the scaling numbers (mean and std). It was not used to train anything.

### 4.2 Sanity check
A **sanity check** is a quick test that tells you if something is badly wrong.
With all 8 leads on all of fold 9, the model gave **0.9257**, exactly the same as EXP01.
So the data and the model were loaded correctly.

### 4.3 Split fold 9 into two halves (by patient)
**Why:** in EXP02 we have to **choose** several things: the temperature, the thresholds, the lead
order and the "how sure is sure enough" level. If we choose them using some data and then also
**grade** on that same data, the result looks better than it really is. The choices fit that
data "by luck". This is a mild form of **data leakage**.

**How:** we shuffled the fold 9 **patients** (seed 0) and split them in half.
All records of one patient go to the same half, so no patient is in both (checked: **0**).

| Half | Records | NORM | MI | STTC | CD | HYP | Used for |
|---|---|---|---|---|---|---|---|
| Tune half | 1094 | 482 | 279 | 285 | 257 | 135 | **Choosing** settings |
| Test half | 1062 | 475 | 265 | 249 | 240 | 136 | **Grading** (all reported numbers) |

The two halves have similar class counts, so they are a fair match.

**Note:** with all 8 leads, the test half scores **0.9298** (slightly higher than all of fold 9,
0.9257). This is normal: a smaller group of patients can be a little easier or harder by chance.
All the EXP02 numbers below come from the test half, so they compare fairly with each other.

### 4.4 Predict every possible lead set once
With 8 leads, there are **2⁸ − 1 = 255** different non-empty groups of leads.
(Each lead is either in or out: 2 × 2 × ... × 2 = 256 groups, minus the empty one.)

We ran the model once for each of the 255 groups on all 2,156 fold 9 records and saved the
outputs. This took **116 seconds**. The file is `results/EXP02/subset_logits.npz`
(shape 255 × 2156 × 5).

**Why:** every method keeps asking "what does the model say if it sees leads X, Y and Z?".
Now the answer is just a **look-up** in a table, which is fast, and it gives exactly the same
answer every time. The agent in a later experiment can use the same file.

**What is a logit?** The model's raw score for a class, **before** it is turned into a
probability. A function called the **sigmoid** turns any logit into a probability between 0 and 1:
a logit of 0 → 0.5, a large positive logit → close to 1, a large negative logit → close to 0.
We saved logits (not probabilities) because the calibration fix in section 5 works on logits.

---

## 5. Calibration: can we trust the probabilities? (notebook section 6)

### What is calibration?
AUROC (from EXP01) only checks the **ranking**: are sick patients scored higher than healthy ones?
It does **not** check whether the probabilities themselves are honest.

A model is **well calibrated** if, out of all the times it says "80% sure", it is right about
80% of the time. An **overconfident** model says "80%" but is right only, say, 65% of the time.

**Why it matters here:** assistants B and C (and later the agent) make decisions like
"I'm sure enough, stop now". If the probabilities are too confident, they stop too early.

### How we measured it: ECE
**ECE (expected calibration error)** measures the gap between "how sure the model says it is"
and "how often it is really right".

How it works, simply:
1. Take all predictions. Here each (patient, class) pair is one yes/no prediction.
2. Put them into **10 bins** (groups) by the predicted probability: 0–0.1, 0.1–0.2, ..., 0.9–1.0.
3. In each bin, compare the **average predicted probability** with the **real share of "yes"**.
   Example: in the 0.8–0.9 bin the model says 85% on average, but only 74% are really "yes".
   The gap is 0.11.
4. ECE is the average gap over the bins (big bins count more).

**ECE = 0** is perfect. Lower is better.

### How we fixed it: temperature scaling
We divide every logit by one number **T** (the "temperature") before the sigmoid.
- **T > 1** makes the probabilities **softer** (pulled toward 0.5): the model becomes more humble.
- **T < 1** makes them sharper (more confident).
- Dividing by the same number keeps the **order** of the patients, so **AUROC does not change**.

We tried every T from 0.50 to 3.00 (in steps of 0.01) on the **tune half** and kept the one with
the lowest loss. We used all 255 lead groups together, so **one T works for any number of leads**.

### Result: T = 1.28
T > 1 means the model **was a little overconfident**. This fits what we saw in EXP01: the
training loss kept falling after the validation score stopped improving, so the model had
started to memorise a bit and became too sure of itself.

| Lead groups (test half) | ECE before | ECE after |
|---|---|---|
| All 8 leads | 0.0359 | **0.0143** |
| 1 lead (average of the 8 single leads) | 0.0236 | 0.0286 |
| All 255 lead groups | 0.0321 | **0.0113** |

- With all 8 leads, and overall, the error went down by more than half.
- With only 1 lead, it got slightly worse. With 1 lead, the model was already a bit less sure of itself,
  so softening it more pushed it slightly too far. One single T is a compromise. The overall result is clearly better.
- AUROC with all 8 leads: 0.9298 before and 0.9298 after. It did not change, as expected.

**The picture** (`calibration.png`, the **reliability diagram**): the dashed line is "perfect".
Before the fix, the points for high probabilities (0.7–0.9) were **below** the line, which means
the model said "very likely" more often than it was right. After the fix, the points are closer to the line.

**From here on, every method uses the calibrated probabilities.**

---

## 6. Turning probabilities into answers (notebook sections 7 and 8)

### 6.1 Class thresholds
To give a diagnosis we need a yes/no answer for each class: "MI: yes" or "MI: no".
A **threshold** is the cut-off: if the probability is above it, the answer is "yes".

0.5 is not always the best cut-off. For rare classes like HYP, the model rarely goes above 0.5,
so it would miss many sick patients. So for each class we picked the threshold with the best
**F1** (see 6.2) on the **tune half**, with all 8 leads:

| Class | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| Threshold | 0.44 | 0.34 | 0.38 | 0.29 | 0.30 |

All methods use these same 5 thresholds, so they are judged the same way.

### 6.2 How every method is graded
| Score | Meaning |
|---|---|
| **Macro AUROC** | How well the probabilities **rank** sick above healthy (from EXP01), averaged over the 5 classes |
| **Macro F1** | How good the **yes/no answers** are, averaged over the 5 classes (explained below) |
| **Exact match** | The share of patients where **all 5** yes/no answers are right. Very strict |
| **Cost** | The average number of leads used |
| **Coverage** | The share of patients answered (not passed to a doctor) |

AUROC, F1 and exact match are computed **only on the patients that were answered**.

**What is F1? An example.** Say 10 patients really have MI, and the model says "MI: yes" for 8 patients.
6 of those 8 are right.
- **Precision** = of the "yes" answers, how many are right = 6 / 8 = 0.75
- **Recall** = of the sick patients, how many we found = 6 / 10 = 0.60
- **F1** = a balance of the two = 2 × 0.75 × 0.60 / (0.75 + 0.60) = **0.67**

F1 is high only when the model both finds the sick patients **and** does not raise false alarms.
**Macro F1** is the average F1 over the 5 classes, so each class counts the same.

With all 8 leads on the test half: **macro AUROC 0.930, macro F1 0.743, exact match 0.606**.

### 6.3 Confidence of a patient (used by B and C)
For each class, the model's confidence is **max(p, 1 − p)**: how sure it is about "yes" **or** "no".
- p = 0.95 → confidence 0.95 (sure it's yes)
- p = 0.05 → confidence 0.95 (sure it's no)
- p = 0.50 → confidence 0.50 (no idea)

The patient's confidence is the **lowest** of its 5 class confidences. So a patient counts as "sure"
only if the model is sure about **every** class.

**A weakness we found later:** this measure uses 0.5 as the "no idea" point, but our yes/no
thresholds are 0.29 to 0.44. So for a class with threshold 0.30, a probability of 0.30 is exactly
on the decision line, but this measure calls it "70% sure". This is part of why C did poorly
(section 9). A better measure would look at the distance from each class's **own** threshold.

---

## 7. Baseline A: fixed lead order (notebook section 9)

### How it works
Every patient gets leads in the **same order**. We grade after 1, 2, ..., 8 leads.
We tried three orders:
- **Greedy order** (chosen on the tune half). Start with no leads. At each step, try adding each
  remaining lead and keep the one that gives the **highest AUROC**. Repeat.
  **"Greedy"** means it always takes the best choice *right now*, without planning ahead.
- **Standard order**: I, II, V1, V2, V3, V4, V5, V6 (the usual order on an ECG printout).
- **Random order**: the average of 10 random orders.

### The greedy order
| Step | Lead added | Tune-half AUROC |
|---|---|---|
| 1 | **V5** | 0.871 |
| 2 | **V1** | 0.900 |
| 3 | **II** | 0.912 |
| 4 | **I** | 0.919 |
| 5 | V2 | 0.923 |
| 6 | V3 | 0.923 |
| 7 | V6 | 0.923 |
| 8 | V4 | 0.921 |

**Why this order makes sense:**
- **V5** was the best single lead in EXP01, so it comes first.
- **V1** comes second, even though V6 was the second-best single lead. V6 sits right next to V5
  on the chest, so it shows almost the same thing. V1 sits on the **other side** of the chest
  and adds **new** information. The greedy method picks the lead that adds the most **new** information.
- After 4 leads, the score hardly moves. The last leads even lower it a tiny bit (0.923 → 0.921),
  which is just random noise.

### Results (test half, macro AUROC)
| Leads | Greedy | Standard | Random |
|---|---|---|---|
| 1 | **0.874** | 0.828 | 0.836 |
| 2 | **0.899** | 0.885 | 0.882 |
| 3 | **0.919** | 0.904 | 0.895 |
| 4 | **0.926** | 0.909 | 0.910 |
| 5 | **0.929** | 0.911 | 0.915 |
| 6 | **0.929** | 0.922 | 0.919 |
| 7 | **0.930** | 0.929 | 0.926 |
| 8 | 0.930 | 0.930 | 0.930 |

- The greedy order wins at every step until 8 leads, where all orders are the same (they all use all 8 leads).
- **With 4 greedy leads (V5, V1, II, I), the score is 0.926, almost equal to all 8 (0.930).**
  So half the leads give almost the full result.
- This makes A a **strong** rival. The agent will have to beat this greedy order, not a weak random one.

---

## 8. Baseline B: abstain when unsure (notebook section 10)

### How it works
Every patient gets **all 8 leads** (cost = 8). Then we sort the patients by confidence and pass
the **least sure** ones to a doctor.

To be fair, the confidence **cut-off** for each coverage level was chosen on the **tune half**.
For example, "the cut-off that keeps 90% of the tune half" was 0.537. We then applied it to the test
half and reported the **real** coverage there (91.5%, close to 90%).

### Results (test half)
| Target coverage | Real coverage | Macro AUROC | Macro F1 | Exact match |
|---|---|---|---|---|
| 100% | 100% | 0.930 | 0.743 | 0.606 |
| 95% | 95.9% | 0.932 | 0.746 | 0.620 |
| 90% | 91.5% | 0.933 | 0.746 | 0.640 |
| 85% | 87.4% | 0.934 | 0.747 | 0.664 |
| 80% | 82.8% | 0.934 | 0.746 | 0.687 |
| 70% | 71.0% | 0.939 | 0.750 | 0.744 |
| 60% | 59.9% | 0.936 | 0.746 | 0.802 |
| 50% | 50.9% | 0.936 | 0.761 | 0.839 |

**What it means:**
- **Exact match rises strongly**: from 61% of patients fully right to 84% when we answer only the
  most confident half. So the confidence **does** point to the easy patients. The plan's warning check
  (scores must go up when coverage goes down) passed.
- **AUROC and F1 rise only a little.** Removing unsure patients mostly removes "borderline" cases.
  These affect "all 5 answers right" a lot, but the ranking (AUROC) and the per-class balance (F1) much less.
- B's weakness: it **always pays the full cost of 8 leads**.

---

## 9. Baseline C: fixed order + stop when sure (notebook section 11)

### How it works
For each patient, add leads in the **greedy order** (V5, V1, II, ...). After each lead, check the
patient's confidence. If it is at least **τ** (the Greek letter "tau", our "sure enough" level),
**stop** and diagnose with the leads seen so far.

If the patient reaches all 8 leads and is still not sure enough:
- **C1**: abstain (pass to a doctor), so the coverage can be below 100%.
- **C2**: diagnose anyway, so the coverage is always 100%.

We tried every τ from 0.50 to 0.99. A **low τ** means "easily satisfied": it stops early, with low cost.
A **high τ** means "very demanding": it uses more leads.

### How many leads did patients use? (test half, 1062 patients)
| τ | stopped at 1 lead | 2 | 3 | 4 | 5 | 6 | 7 | reached 8 |
|---|---|---|---|---|---|---|---|---|
| 0.80 | 280 | 122 | 93 | 65 | 46 | 17 | 19 | 420 |
| 0.90 | 113 | 99 | 58 | 44 | 49 | 17 | 15 | 667 |
| 0.95 | 29 | 56 | 35 | 44 | 30 | 19 | 12 | 837 |

Many patients stop early, but many others never become "sure" even with all 8 leads.

### Results: C2 vs A (same cost, 100% coverage)
The left side of `baseline_C.png` shows macro F1 against cost for both methods:
- **Up to about 5 leads, A (fixed greedy order) is better than C2.** For example, at about 3 leads:
  A has F1 **0.726**, C2 has **0.711**.
- C2 is only slightly better at high cost (about 5.5 to 7 leads), where very little is saved anyway.
- C2 is better at **exact match** (for example 0.599 vs 0.580 at 3 leads). Stopping when sure about
  **all** classes helps "all 5 right", but not the per-class F1.

### Results: C1 vs B (same coverage)
The right side of `baseline_C.png` shows macro F1 against coverage:
- C1 is **much cheaper**: at 90% coverage it uses **2.6 leads** instead of 8.
- But its F1 is lower: **0.705 vs 0.746** for B.
- At very low coverage (below about 40%), C1's F1 **collapses** (down to 0.2). With a very
  demanding τ, the only patients it answers are the very clear ones, which are mostly healthy (NORM).
  Almost no patients with rare classes like HYP are left, so the F1 for those classes drops to zero,
  and the macro average falls with it. This part of the curve is not useful in practice.

### Why did C not beat A?
1. **The confidence measure is flawed** (section 6.3): it can feel "sure" right next to a decision line.
2. **Sure is not the same as right.** With only 1 lead, the model is sometimes confidently wrong.
   C stops for these patients and never sees the lead that would correct the mistake.
3. **C only decides *when* to stop, not *which* lead to ask for.** Every patient still gets the
   same order. The agent will be able to pick a **different next lead for each patient**.

---

## 10. The comparison table: the numbers the agent must beat (notebook section 12)

To compare fairly, we matched the methods at the **same cost** or the **same coverage**. The τ for
each target was chosen on the **tune half**; all numbers below are from the **test half**.

### Same cost (100% coverage)
| Target | Method | Cost | Macro AUROC | Macro F1 | Exact match |
|---|---|---|---|---|---|
| about 2 leads | **A greedy** | 2.00 | **0.899** | **0.692** | 0.518 |
| | C2 (τ 0.61) | 1.98 | 0.891 | 0.689 | **0.560** |
| about 3 leads | **A greedy** | 3.00 | **0.919** | **0.726** | 0.580 |
| | C2 (τ 0.68) | 2.98 | 0.904 | 0.711 | **0.599** |
| about 4 leads | **A greedy** | 4.00 | **0.926** | **0.727** | 0.591 |
| | C2 (τ 0.75) | 3.88 | 0.911 | 0.721 | **0.611** |

### Same coverage
| Target | Method | Cost | Coverage | Macro AUROC | Macro F1 | Exact match |
|---|---|---|---|---|---|---|
| about 90% | **B** | 8.00 | 91.5% | **0.933** | **0.746** | **0.640** |
| | C1 (τ 0.65) | **2.56** | 90.1% | 0.901 | 0.705 | 0.623 |
| about 80% | **B** | 8.00 | 82.8% | **0.934** | **0.746** | 0.687 |
| | C1 (τ 0.71) | **3.36** | 80.0% | 0.907 | 0.716 | **0.704** |

### What the agent has to do to "win"
- **At the same cost:** beat **A** (for example AUROC above **0.919** and F1 above **0.726** with about 3 leads).
- **At the same coverage:** come close to **B**'s quality (F1 about **0.746**) while using **far fewer leads than 8**.
- **The ideal result:** fewer leads than B, better scores than A and C, and passing to a doctor only the patients that are really hard.

---

## 11. Summary and what comes next

### Checks (all passed)
- The sanity check gave the same score as EXP01 (0.9257).
- No patient is in both halves of fold 9.
- T = 1.28 is inside the search range (0.5 to 3).
- B's scores go up when coverage goes down.
- Fold 10 was never used.

### The main lessons
1. **The model was a little overconfident.** Temperature scaling (T = 1.28) fixed most of it.
2. **Not all leads are needed.** With a good order, **4 leads ≈ 8 leads**.
3. **A good fixed order (A) is a strong rival.** The agent must beat it, not a random order.
4. **"Stop when sure" (C) was not enough.** The model's own confidence is not a strong enough
   signal on its own, and the confidence measure needs fixing (it should use each class's threshold).
5. **This supports the paper's idea.** A smarter agent is needed: one that picks **which** lead for
   **each** patient and uses **better signals of doubt**.

### What comes next (proposed, to be planned in a new thread)
**Experiment 3: the ensemble.**
- Train **4 more students** with the same settings but different seeds (1 to 4). Seed 0 is the
  EXP01 model. On the RTX 3050 this takes about 19 minutes each, so about 75 minutes in total.
- **Why:** when 5 students **disagree** about a patient, that patient is probably hard. This
  **disagreement** is a new signal of doubt that the agent can use to decide "ask for another lead"
  or "pass to a doctor". The ensemble's average answer is also usually a bit better than a single student's.
- We also get **error bars** (mean ± std over 5 seeds), which make the paper's results more trustworthy.
- Baseline C would be rerun with the **fixed confidence measure** (using each class's threshold),
  and with the ensemble, so the comparison stays fair.

The agent itself would then move to Experiment 4.

### The overall plan
| Step | What | Status |
|---|---|---|
| 1 | Train the base model (the student) | **Done (EXP01)** |
| 2 | Calibration + simple assistants A, B, C | **Done (EXP02)** |
| 3 | Ensemble of 5 students (disagreement signal) | Next (proposed) |
| 4 | Build the smart assistant (the agent) | Later |
| 5 | Main tests: agent vs A, B, C | Later |
| 6 | Noise tests (noisy or missing leads) | Later |
| 7 | Write the paper | Later |
| 8 | Final check on fold 10 (once) | At the very end |

### Files made by EXP02 (in `results/EXP02/`)
| File | What it holds |
|---|---|
| `fold9_split.csv` | Which fold 9 record is in the tune half and which is in the test half |
| `subset_logits.npz` | The model's outputs for all 255 lead groups (reusable later) |
| `temperature.json` | T = 1.28 |
| `thresholds.json` | The 5 class thresholds |
| `greedy_order.json` | V5, V1, II, I, V2, V3, V6, V4 |
| `calibration.png` | Reliability diagram, before and after the fix |
| `baseline_A.csv` / `.png` | Fixed-order results |
| `baseline_B.csv` / `.png` | Abstain results |
| `baseline_C1.csv`, `baseline_C2.csv`, `baseline_C.png` | Stop-when-sure results |
| `comparison.csv` | The matched comparison table (section 10) |
| `run_info.json`, `summary.md` | Settings and a short summary |

---

## 12. Glossary

New words from this experiment. For the EXP01 words (lead, fold, AUROC, epoch, ...) see `EXP01_explained.md`.

| Word | Simple meaning |
|---|---|
| Baseline | A simple method that we compare our method against |
| Agent | The smart assistant we will build: diagnose, ask for another lead, or pass to a doctor |
| Abstain | The method says "I'm not sure" and passes the patient to a doctor |
| Cost | The average number of leads used per patient |
| Coverage | The share of patients the method answers (not passed to a doctor) |
| Tune half / test half | The two halves of fold 9: one for choosing settings, one for grading |
| Data leakage | When information from the grading data sneaks into our choices and makes scores look too good |
| Sanity check | A quick test to make sure nothing is badly wrong |
| Lead set / lead group / subset | A particular group of leads, for example {V5, V1, II} |
| Logit | The model's raw score before it is turned into a probability |
| Sigmoid | The function that turns a logit into a probability between 0 and 1 |
| Calibration | Whether the probabilities are honest ("80% sure" is right about 80% of the time) |
| Overconfident | The model says it is more sure than it really is |
| ECE (expected calibration error) | The average gap between the predicted probability and the real rate. Lower is better |
| Bin | A group of predictions with similar probabilities (for example 0.8 to 0.9) |
| Reliability diagram | A plot of predicted probability vs real rate. Perfect = on the diagonal line |
| Temperature scaling / T | Dividing logits by T. T > 1 makes the model more humble. It does not change AUROC |
| Threshold (cut-off) | The probability above which the answer is "yes" |
| Precision | Of the "yes" answers, the share that are right |
| Recall | Of the truly sick patients, the share the model found |
| F1 | A balance of precision and recall (high only if both are high) |
| Macro F1 | The average F1 over the 5 classes |
| Exact match | The share of patients where all 5 yes/no answers are right |
| Confidence (of a class) | max(p, 1 − p): how sure the model is about yes or no |
| Confidence (of a patient) | The lowest confidence over its 5 classes |
| Greedy | Always taking the best choice right now, without planning ahead |
| Fixed order | The same lead order for every patient |
| τ (tau) | The "sure enough" level in baseline C. Higher τ = more demanding = more leads |
| Matched comparison | Comparing methods at the same cost or the same coverage, so the comparison is fair |
| Ensemble | Several models trained separately that vote on the answer |
| Disagreement | How much the models in an ensemble differ. High disagreement = probably a hard patient |
| Seed | A starting number for randomness. Different seeds give slightly different models |
| Error bars (mean ± std) | How much a result changes between runs. Shows how reliable it is |
