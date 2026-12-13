# Experiment 4 explained in simple words

This file explains Experiment 4 (EXP04) from start to end. It uses the real numbers from
`results/EXP04/`. You don't need to read the code to follow it.

Section 0 is a short story without technical words, for a quick first read.
Sections 1 to 10 give the full details. Section 11 is a glossary of the new words.

---

## 0. The simple story (read this first)

### Where we were
- **Experiment 1:** we trained one **student** (the model). It looks at the heart "photos" (the **leads**).
- **Experiment 2:** we built three simple rival **assistants**: A (a fixed checklist of photos), B (look at all 8 photos,
  then pass unsure patients to a human) and C (stop as soon as you feel sure).
- **Experiment 3:** we made a **team of 5 students**. The team is better than one student, and all the rivals got stronger.

### What Experiment 4 did: build the smart assistant
Every patient starts with **one photo (V5)**. After each photo, the smart assistant (the **agent**) looks at what the
team says and chooses: **ask for another photo** (and *which* one), **give the answer**, or **pass the patient to a human**.

The assistant learned one skill on the tune half: **"If I add photo X now, how much better will the answer get?"**
Then we tested it on the test half, against A, B and C.

We also built three helpers for comparison:
- a **blind assistant** that knows which photos it has, but not what the team said,
- a **worry-first assistant** that uses simple rules, with no learning,
- a **cheat assistant** that already knows the right answer. It shows the best score anyone could get.

### What we found
1. **Picking photos:** the smart assistant did **not** pick better photos than the fixed checklist.
   With exactly 3 photos it scored 71.4, and the checklist scored 72.7. The blind assistant ended up **copying the checklist**.
   So the checklist order from Experiment 2 is already very good.
2. **Stopping:** the assistant uses a **different number of photos for each patient** (some stop at 1, some go up to 7).
   At the same average number of photos it scores the **same** as A and C (72.8 vs 72.7 at 3 photos). The differences
   are too small to count.
3. **Passing patients to a human:** B (all 8 photos) is still the best (77.8 at 80% answered).
   The assistant's best try gets **74.1 with only 3 photos**. When it used its own "is the team wrong?" helper,
   it was **less fair**: it passed many more heart-wall (HYP) patients to humans.
4. **The cheat assistant scores 86.7 with 3 photos.** So the right photos for each patient *do* exist.
   Our assistant just can't guess them well enough. Its guesses match the truth only weakly (0.18 out of 1).

### Why this matters
This is a **"no" result**, and that is fine for the paper. It is honest and it teaches us something:
- On clean recordings, a good fixed order is very hard to beat. Choosing photos for each patient adds nothing.
- The weak part is the **guess**. The patient's first photos don't tell the assistant enough about which next photo will help.
- The big gap to the cheat assistant shows there is still a lot of room to improve.
- In Experiment 5 some photos will be **noisy or missing**. A fixed checklist cannot react to that, but the assistant can.
  That is where the assistant has its best chance to win.

---

## 1. Why do we need Experiment 4?

This experiment is the heart of the paper. The paper promises three tests:

1. **Lead choice:** do the leads seen so far help pick the **next** lead? (Compared with a fixed order, **same number of leads**.)
2. **Stopping:** does the stopping rule stop at the right time? (At the stop, reveal one more lead and count the mistakes it fixes and causes.)
3. **Abstaining:** are the patients passed to a human spread fairly over the 5 diseases?

Experiments 1 to 3 built the student, the team and the rivals. Experiment 4 builds the agent and runs all three tests.

---

## 2. How the assistant works

### No new training of the students
Experiment 3 saved the team's answers for **all 255 groups of leads**. So "show one more photo" just means
"look up another row in that table". The team is **never retrained**. Everything ran on the **CPU** in about 10 minutes.

### What the assistant sees (the "state")
At each moment it knows:
- which leads it already has (8 yes/no values) and how many,
- the team's probability for each of the 5 diseases,
- how far each probability is from that disease's yes/no cut-off,
- the team's confidence (the new measure from EXP03),
- how much the 5 students disagree (overall and per disease).

That is 26 numbers in total.

### The value helper: "how much will this photo help?"
- We measure **how wrong the team is** with one number per patient: the **loss** (BCE summed over the 5 diseases). Lower is better.
- The **gain** of a photo = loss before − loss after. Positive means the photo helped.
- On the tune half we made about **1.1 million examples**: every patient × every group of leads × every photo not yet seen.
- A **gradient boosting** model (many small decision trees added together) learned to guess the gain from the state.
  It used fixed settings, with no tuning.

### The risk helper: "is the team wrong right now?"
A second gradient boosting model guesses whether at least one of the 5 yes/no answers is wrong. It is used to decide whether to pass a patient to a human.

### The rules of the assistant
1. Start with V5.
2. Guess the gain of every photo not yet seen. Take the photo with the biggest guess.
3. **Stop** when even the biggest guess is below a bar called **λ (lambda)**. A higher λ means it stops sooner.
4. After stopping, **pass the patient to a human** if the guessed risk is above a bar called **ρ (rho)**.

### Choosing λ and ρ fairly
If the helper guesses for patients it was trained on, the guesses look too good. So on the tune half we used
**out-of-fold** guesses: we split the tune patients into 5 groups, and each group's guesses come from a helper trained on the other 4.
These are like **practice exams the assistant has not seen**. λ and ρ were chosen on these practice guesses.
All the scores below come from the **test half**.

---

## 3. The notebook, section by section

The notebook is `experiments/EXP04_agent.ipynb`. It ran without errors. The quick test came first, then the full run.

| # | Section | What it does | Why |
|---|---|---|---|
| 0–1 | Setup and settings | Libraries and all settings in one place. No GPU | Same style as before |
| 2 | Load EXP03 + sanity check | Rebuilds A, B and C from the saved team answers | Proves nothing broke |
| 3 | State table | The 26 numbers for every patient and every lead group | What the assistant sees |
| 4 | Training rows | 1.1 million (state, next photo, gain) examples | What the helper learns from |
| 5 | Helpers | Value and risk helpers: practice guesses + final helpers | The assistant's "brain" |
| 6 | The assistants | Agent-full, Agent-full-k, Agent-blind, Agent-no-dis, Worry-first, Oracle-k | All the versions we compare |
| 7 | Curves | Score vs number of photos, which photos it picks | The big picture |
| 8 | Test 1 | Lead choice at exactly 2, 3, 4 photos | Promise 1 |
| 9 | Test 2 | One more photo at the stop | Promise 2 |
| 10 | Test 3 | Passing to a human, disease by disease | Promise 3 |
| 11 | Comparison | Everyone at the same cost or the same coverage, with bootstrap intervals | The final table |
| 12–13 | Answers and save | Plain answers, summary file | So the results are kept |

---

## 4. Checks before the real tests

### Sanity check (section 2)
Rebuilt from the saved EXP03 outputs, the rivals gave **exactly** the EXP03 numbers (difference 0):
A team 0.7099 / 0.7268 / 0.7315 at 2 / 3 / 4 leads, B team 0.7646 / 0.7780 at 90% / 80%, C2 C-new-team 0.7231 at ~3 leads.

### More photos make the team less wrong, up to a point
Mean loss on the test half after 1 to 8 greedy leads: **1.71, 1.55, 1.40, 1.36, 1.34, 1.34, 1.33, 1.34**.
Most of the gain comes from the first 3 to 4 leads. After about 5 leads, extra leads add almost nothing.

### How good are the helpers? (test half)
| Check | Result | Meaning |
|---|---|---|
| Value helper: guessed gain vs true gain (Spearman) | **0.18** | Above 0, so it learned *something*, but weak. The plan said about 0.3 or more is useful |
| Risk helper: spotting wrong answers, all 8 leads (AUROC) | 0.795 | About the same as the team's confidence (0.808) |
| Risk helper over all lead groups | 0.809 | |
| Disagreement (from EXP03) | 0.778 | |

**What this means:** the risk helper did not learn anything new beyond the team's own confidence.
The value helper is the weak part. This explains most of the results below.

### Each disease's best photo order (for Worry-first)
| Disease | Order (after V5) |
|---|---|
| NORM (normal) | II, I, V1, V6, V3, V2, V4 |
| MI (heart attack) | V2, II, I, V1, V3, V4, V6 |
| STTC (ST/T changes) | I, II, V1, V6, V3, V2, V4 |
| CD (conduction problem) | V1, II, V2, V6, I, V3, V4 |
| HYP (thick heart wall) | V1, I, V3, II, V4, V6, V2 |

Different diseases do like different photos. For example, MI wants V2 early and STTC wants I early.

---

## 5. Test 1: does the assistant pick better photos? (notebook section 8)

Here every method takes **exactly** k photos, so only the **choice** of photos differs. Test half, all patients answered, macro F1:

| Photos | A team (checklist) | Agent-full-k | Agent-blind-k | Oracle-k (cheats) | Agent − A [95% interval] |
|---|---|---|---|---|---|
| 2 | **0.710** | 0.703 | 0.710 | 0.825 | −0.007 [−0.023, +0.009] |
| 3 | **0.727** | 0.714 | 0.727 | 0.867 | −0.013 [−0.028, −0.000] |
| 4 | **0.732** | 0.723 | 0.732 | 0.874 | −0.008 [−0.023, +0.006] |

**What this means:**
- The smart assistant's photo choices are **a little worse** than the checklist. At 3 photos the interval is just below 0,
  so there it is really (a little) worse.
- The **blind assistant gives exactly the checklist numbers.** Without patient information, the best it can learn is
  one fixed order, and that order turned out to be the same as the EXP02 greedy order. This is a nice check that the greedy order is good.
- **Which photos did it pick?** As the 2nd photo: II for 59% of patients, V1 for 31%, I for 5% (the checklist always takes V1).
  So it really did choose different photos for different patients. It just did not choose *better* ones.
- **Answer to promise 1: no.** On clean recordings, the leads seen so far did not help pick a better next lead.

---

## 6. Smart stopping: same score, different photos per patient (notebook sections 7 and 11)

Now the assistant may stop early for easy patients and take more photos for hard ones. We match the **average** number of photos.
Test half, all patients answered, macro F1:

| About | A team | C2 C-new-team | Worry-first | Agent-blind | Agent-no-dis | **Agent-full** | Oracle-k (cheats) |
|---|---|---|---|---|---|---|---|
| 2 photos | 0.710 | 0.705 | 0.703 | 0.710 | 0.712 | **0.712** (2.07 photos) | 0.825 |
| 3 photos | 0.727 | 0.723 | 0.720 | 0.727 | **0.731** | 0.728 (2.97) | 0.867 |
| 4 photos | 0.732 | 0.735 | 0.731 | 0.732 | **0.737** | 0.735 (3.90) | 0.874 |

Bootstrap 95% intervals for Agent-full − A team: +0.002 [−0.016, +0.018], +0.001 [−0.015, +0.016], +0.003 [−0.012, +0.018].
Against C2: +0.007, +0.005, 0.000, and all the intervals include 0.

**What this means:**
- Agent-full, Agent-no-dis and C2 are all **tied** with the checklist. The small differences are noise.
- Stopping early is what helps the assistant. Picking photos (section 5) made it slightly worse. With smart stopping it
  wins that loss back and ends up level.
- In AUROC the checklist is a little better at about 3 to 5 photos (see `f1_vs_cost.png`, right panel).
- **Disagreement did not help:** without it (Agent-no-dis), the scores are the same or slightly better.
- The cheat line in `f1_vs_cost.png` goes **down** after 4 photos. Some patients are diagnosed *better* with fewer photos,
  because an extra photo can confuse the team.

---

## 7. Test 2: does it stop at the right time? (notebook section 9)

At the moment each method stops, we quietly show **one more photo**. Then we count the yes/no mistakes it **fixes**
and the mistakes it **causes** (5 answers per patient). Test half, about 3 photos on average:

| Method | Patients | Fixes | Causes | Net (fixes − causes) |
|---|---|---|---|---|
| Agent-full (2.97 photos) | 1061 | 95 | 64 | **+31** |
| A team (3 photos) | 1062 | 97 | 77 | +20 |
| C2 C-new-team (2.88 photos) | 913 | 62 | 40 | +22 |

(C2 has fewer patients because 149 patients already used all 8 photos and so had no "one more".)

**What this means:**
- For every method, one more photo fixes a few more mistakes than it causes. So all of them stop **a little too early** on some patients.
  But that is the price of using about 3 photos and not 4.
- The assistant leaves slightly **more** fixable mistakes (+31) than A (+20) and C (+22). So its stopping rule is **not better**.
- These counts are small (31 net mistakes over about 5,300 answers), so the differences are small.
- **Answer to promise 2: no clear gain.** The stopping rule works, but it is not better than "stop when sure" (C).

---

## 8. Test 3: passing patients to a human (notebook sections 10 and 11)

### Scores at the same coverage (test half, macro F1)
| Method | Photos | ~90% answered | ~80% answered |
|---|---|---|---|
| **B team + new confidence** | 8 | **0.765** | **0.778** |
| C1 C-new-team | 2.6 / 3.3 | 0.714 | 0.724 |
| Worry-first (C1 style) | 2.6 / 3.2 | 0.710 | 0.728 |
| Agent-full + risk helper | 2.97 | 0.725 | 0.721 |
| Agent-full + risk helper | 3.90 | 0.732 | 0.735 |
| Agent-full + new confidence | 2.97 | 0.717 | **0.741** |

Agent-full + risk vs B: −0.040 [−0.064, −0.018] at 90%, −0.058 [−0.087, −0.030] at 80% (3 photos). All the intervals are below 0.

**What this means:**
- **B is still clearly the best** at the same coverage, but it uses **8 photos**. The assistant uses about 3.
- The assistant + new confidence gets **0.741 with 3 photos** at 80%. That is better than C1 (0.724) and is about
  95% of B's score with less than half the photos.

### Is it fair to each disease?
For each disease: the share of **sick patients** who still get an answer. The **gap** is the highest share minus the lowest. Smaller is fairer.

| ~80% answered | NORM | MI | STTC | CD | HYP | Gap |
|---|---|---|---|---|---|---|
| B team + new confidence | 0.93 | 0.76 | 0.74 | 0.74 | 0.74 | **0.20** |
| C1 C-new-team | 0.94 | 0.72 | 0.64 | 0.72 | 0.63 | 0.31 |
| Agent-full + risk helper (3 photos) | 0.93 | 0.71 | 0.66 | 0.70 | **0.57** | 0.36 |
| Agent-full + new confidence (3 photos) | 0.92 | 0.73 | 0.72 | 0.75 | 0.68 | 0.24 |

(At ~90% answered the gaps are B 0.12, C1 0.18, Agent + risk 0.21, Agent + new confidence 0.13.)

**What this means:**
- Every method answers **healthy (NORM)** patients most often and passes **sick** patients to humans more. That is natural,
  because sick patients are harder.
- The **risk helper is the least fair**. At 80% it answers only 57% of HYP (thick heart wall) patients.
- The assistant with the **team's confidence** is much fairer, almost as fair as B.
- **Answer to promise 3:** yes, abstaining does pile up in some diseases (HYP and STTC most), and the choice of signal matters a lot.
  The team's confidence is the better choice.

---

## 9. Why didn't the assistant win?

1. **The fixed order is already very good.** The greedy order was built on the same tune half, and the blind assistant found the same order again.
2. **The guess is weak (0.18).** From the first photos and the team's answers, it is hard to predict which next photo will help *this* patient.
   The cheat assistant shows the right photos exist (0.867 vs 0.727 at 3 photos), but the clues are not in the 26 numbers.
3. **The assistant learned the wrong goal, a little.** It learned to lower the loss (a smooth number), but we score it with F1
   (yes/no answers with cut-offs). A photo can lower the loss without changing any yes/no answer.
4. **Clean data favours a fixed order.** All 8 photos are always available and clean, so there is no reason to change the order.
   With noisy or missing photos (EXP05), a fixed checklist can't adapt, but the assistant can.

We followed the plan's rule: **we did not tune the assistant after seeing the results**. A "no" is a real result.

---

## 10. Summary and what comes next

### Checks (all passed)
- The rivals rebuilt from the saved outputs gave exactly the EXP03 numbers.
- The value helper learned something (Spearman 0.18 > 0). It is weak, but it is not broken.
- The cheat assistant is above every other method, as it must be.
- The assistant uses a different number of photos for different patients.
- No NaN scores in the comparison table. Fold 10 was never used. `results/EXP01/` to `EXP03/` were not changed.

### The main lessons
1. **Lead choice (promise 1): no gain.** On clean recordings, choosing photos per patient is not better than the greedy order.
2. **Stopping (promise 2): a tie.** Smart stopping matches A and C at the same average cost, but it is not better.
3. **Abstaining (promise 3): it depends on the signal.** The team's confidence is fair and works well. The learned risk helper is not fair to HYP.
4. **B is still the best** for quality, but the assistant gets about 95% of B's score with less than half the photos.
5. **There is a lot of room left** (the cheat assistant scores about 0.14 higher). The weak part is guessing which photo helps.

### What comes next (to be decided with you)
- **Experiment 5: noisy and missing photos.** This is the test the paper's title promises. Some leads are made noisy or removed.
  The fixed checklist keeps asking for a bad photo, while the assistant can skip it. This is the assistant's best chance to win.
  The saved helper guesses (`helper_guesses.npz`) and the pipeline can be reused.
- Possible later ideas, only if there is time:
  - teach the assistant the yes/no goal (mistakes fixed), not the smooth loss,
  - give it clues about signal quality,
  - trial-and-error learning (reinforcement learning),
  - a team of different model types.

### The overall plan
| Step | What | Status |
|---|---|---|
| 1 | Train the base model (the student) | **Done (EXP01)** |
| 2 | Calibration + simple assistants A, B, C | **Done (EXP02)** |
| 3 | Team of 5 students + fixed "sure" | **Done (EXP03)** |
| 4 | Build the smart assistant (the agent) + the 3 tests | **Done (EXP04)** |
| 5 | Noise tests (noisy or missing leads) | Next |
| 6 | Write the paper | Later |
| 7 | Final check on fold 10 (once) | At the very end |
| (extra) | Trial-and-error assistant (RL), team of different model types | Only if there is time |

### Files made by EXP04 (in `results/EXP04/`)
| File | What it holds |
|---|---|
| `helper_guesses.npz` | The value and risk helpers' guesses (tune and test). Reused in EXP05 |
| `curves_cost.csv`, `f1_vs_cost.png` | Score vs number of photos for every method |
| `lead_choices.csv`, `lead_choices.png` | Which photos the assistant picked 2nd and 3rd |
| `test1_lead_choice.csv` | Test 1 |
| `test2_stopping.csv` | Test 2 |
| `test3_abstain_by_class.csv`, `abstain_by_class.png` | Test 3 |
| `comparison.csv` | The final comparison table |
| `run_info.json`, `summary.md` | Settings, chosen λ / τ / ρ, checks and a short summary |

---

## 11. Glossary

New words from this experiment. For older words see `EXP01_explained.md` to `EXP03_explained.md`.

| Word | Simple meaning |
|---|---|
| Agent / smart assistant | The helper that decides: ask for a photo (which one), answer, or pass to a human |
| State | What the assistant knows at one moment: which photos it has and what the team says |
| Loss (BCE) | One number for "how wrong the team is" on a patient. Lower is better |
| Gain | How much the loss drops when one more photo is added |
| Value helper | The model that guesses the gain of each photo not yet seen |
| Risk helper | The model that guesses "is the team wrong right now?" |
| Gradient boosting | Many small decision trees added together. Each one fixes the mistakes of the ones before |
| λ (lambda) | The stop bar. Stop when the best guessed gain is below it |
| ρ (rho) | The pass-to-a-human bar. Pass when the guessed risk is above it |
| Out-of-fold (practice) guesses | Guesses made by a helper that never saw those patients. Used to choose λ and ρ fairly |
| Agent-full / Agent-full-k | The assistant with all 26 clues. "-k" = forced to take exactly k photos |
| Agent-blind | The assistant that only knows which photos it has. It can only learn a fixed order |
| Agent-no-dis | The assistant without the disagreement clues |
| Worry-first | A rule assistant: find the disease the team is least sure about and take that disease's best next photo |
| Oracle / cheat assistant | It knows the true answer. It shows the best possible score, and it is not a real method |
| Spearman correlation | How well two lists agree in their order, from −1 to 1. 0 means no link |
| Paired bootstrap interval | Redo the test 1000 times on random re-draws of the same patients. If the 95% interval includes 0, the difference may be luck |
| Coverage gap | The best-served disease's coverage minus the worst-served one's. Smaller is fairer |
