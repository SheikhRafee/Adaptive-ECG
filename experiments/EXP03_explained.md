# Experiment 3 explained in simple words

This file explains Experiment 3 (EXP03) from start to end. It uses the real numbers from
`results/EXP03/`. You don't need to read the code to follow it.

Section 0 is a short story without technical words, for a quick first read.
Sections 1 to 10 give the full details. Section 11 is a glossary of the new words.

---

## 0. The simple story (read this first)

### Where we were
- **Experiment 1:** we trained one **student** (the model). It looks at the heart "photos" (the **leads**)
  and scored about **93 out of 100** with all 8 photos.
- **Experiment 2:** we built three simple **rival assistants** (A, B, C) that our smart assistant
  (the **agent**) must beat. The surprise was that "stop when you feel sure" (C) did **not** beat a
  simple fixed checklist (A). One reason was that the way we measured "sure" was flawed.

### What Experiment 3 did: build a team of students
We trained **4 more students**. They use the same book, the same teacher and the same amount of study.
The only difference is **luck** (the **seed**): each one starts from different random weights and
studies the pages in a different order. With the student from Experiment 1, that makes a
**team of 5 students**. The team's answer is the average of the 5 answers.

We asked three questions:
1. **Is the team better than one student?**
2. **When the students disagree, is the patient really hard?** (This could help the agent.)
3. **If we fix the way we measure "sure", does assistant C get better?**

### What we found
1. **All 5 students are almost equally good** (92.4 to 92.6 out of 100). So the Experiment 1 result was not luck.
2. **The team is better than one student**: 93.3 vs 92.9 with 8 photos, and 90.5 vs 90.1 with 2 photos.
   The gain is small, but it is real (bigger than the differences between students).
3. **Disagreement does point to hard patients**, but the team's own "how sure am I" is a slightly
   better warning sign (81 vs 78 out of 100).
4. **A surprise:** the students disagree **more** when they see **more** photos, not less.
5. **With the fixed "sure" and the team, assistant C now beats the checklist at about 4 photos.**
   At 2 and 3 photos the checklist is still a bit better. So "stop when sure" is now close, but it is not a clear winner.
6. **The best "pass hard cases to a doctor" assistant is now B with the team.** When it answers 80% of patients,
   its F1 goes up from 74.6 to 77.8.

### Why this matters
The rivals got **stronger**, which is good for the paper: when our agent wins, it wins against strong rivals.
From now on, every method uses the **team**, and the agent (Experiment 4) must beat the team versions of A, B and C.

---

## 1. Why do we need Experiment 3?

EXP02 left us with two problems:

1. **Only one weak "doubt" signal.** B and C relied only on the model's own confidence. C did not beat A.
   The agent needs good signals to decide "diagnose now", "ask for another lead" or "pass to a doctor".
2. **No error bars.** We had trained only one model (seed 0). A reviewer could ask: "Was 0.926 just a lucky run?"

An **ensemble** (a team of models) helps with both:
- It gives a second signal of doubt: **disagreement** between the models.
- It gives **error bars**: we can report the single-model score as mean ± std over 5 seeds.
- A team is usually a little more accurate than one model.

We also fixed the **confidence measure** from EXP02 (section 6), because a flawed measure would make
B and C look worse than they really are. That would not be fair to the rivals.

---

## 2. Why all 5 models are the same kind

All 5 models are the **same 1D ResNet** with the **same EXP01 settings**. Only the seed changes.
This is called a **deep ensemble** (Lakshminarayanan et al., 2017).

The seed changes three random things:
- the **starting weights** (where the student starts),
- the **order** of the training batches (the order of the pages),
- **which leads are hidden** in each training batch.

**Why not mix different model types (ResNet, CNN, LSTM)?**
- If the models disagree, we want the reason to be "this patient is hard", **not** "one model is a weaker design".
- The comparison with EXP01 and EXP02 stays fair: same model, so any gain comes from the team.
- It is a standard, well-known method, so it is easy to defend in the paper.
- Mixing model types is kept as a **possible future experiment**, if there is time.

---

## 3. The notebook, section by section

The notebook is `experiments/EXP03_ensemble.ipynb`. It ran without errors (after one small bug fix, section 9).

| # | Section | What it does | Why |
|---|---|---|---|
| 0–1 | Setup and settings | Libraries, GPU, all settings in one place | Same as before |
| 2 | Rebuild the data | EXP01 data steps copied **without changes** (17,111 train / 2,156 validation, no fold 10) | The models need the data prepared exactly the same way |
| 3 | Seed 0 check | Loads the EXP01 model and checks the score is still **0.9257** | Proves nothing broke |
| 4 | Train seeds 1–4 | 40 epochs each with the EXP01 code. About **9 min each**, 36 min in total | The 4 new students |
| 5 | Each model alone | Scores every model on fold 9 and gives mean ± std | Error bars |
| 6 | All 255 lead sets × 5 models | Saves every model's outputs for every lead group | The agent can reuse them |
| 7 | Calibration and thresholds | Each model and the team gets its own T and yes/no cut-offs (tune half) | Fair and honest probabilities |
| 8 | Test 1: team vs one model | Scores after 1 to 8 leads in the greedy order | Is the team better? |
| 9 | Test 2: disagreement | Does disagreement spot wrong answers? | A new signal for the agent? |
| 10 | Test 3: B and C again | B and C with the new confidence, with one model and with the team | Fix C |
| 11 | Comparison table | All methods at the same cost or the same coverage | The new bar for the agent |
| 12–13 | Answers and save | Plain answers to the 3 questions, summary file | So results are kept |

**Why training took 9 minutes and not 19:** the training code is the same as EXP01. The most likely reason
is the laptop itself. A laptop GPU runs faster when it is plugged in and has fewer other programs open.
This changes only the speed, not the results.

---

## 4. Test 0: are the 5 students equally good? (notebook section 5)

Macro AUROC on all of fold 9 (out of 1):

| Seed | All 8 leads | Chest only | Limb only (I+II) | 1 random lead | 4 random leads |
|---|---|---|---|---|---|
| 0 (EXP01) | 0.9257 | 0.9062 | 0.8826 | 0.8379 | 0.9054 |
| 1 | 0.9264 | 0.9075 | 0.8849 | 0.8410 | 0.9063 |
| 2 | 0.9245 | 0.9063 | 0.8817 | 0.8374 | 0.9050 |
| 3 | 0.9263 | 0.9085 | 0.8883 | 0.8396 | 0.9079 |
| 4 | 0.9254 | 0.9064 | 0.8840 | 0.8390 | 0.9058 |
| **mean ± std** | **0.9256 ± 0.0007** | 0.9070 ± 0.0009 | 0.8843 ± 0.0023 | 0.8390 ± 0.0013 | 0.9061 ± 0.0010 |

**What this means:** the spread (**std**) is tiny: 0.0007 means the scores differ by less than 0.1 out of 100.
So our training is **stable**, and the EXP01 result was not luck. In the paper we can now write
"0.926 ± 0.001" for the single model.

---

## 5. Test 1: is the team better than one student? (notebook sections 7 and 8)

### How the team answers
Each model gives a **logit** (raw score) per class. The team's logit is the **average of the 5 logits**.
Then, like every model, the team gets its own **temperature** and its own **yes/no cut-offs**, chosen on the tune half.

### Calibration
| System | T | ECE with all 8 leads, after the fix |
|---|---|---|
| seed 0 | 1.28 | 0.014 |
| seeds 1–4 | 1.27 to 1.31 | 0.014 to 0.018 |
| team | 1.25 | 0.017 |

All models are a little overconfident in the same way (T about 1.3), and the temperature fixes it.
The plan guessed the team's T would be about 1. It is 1.25 because we averaged **logits**. Averaging
**probabilities** makes a team more humble, but averaging logits does not. This is not a problem: the temperature
fixes it the same way.

### Results (test half, greedy order V5, V1, II, I, ...)
| Leads | Team AUROC | One model AUROC (mean ± std) | Team F1 | One model F1 (mean ± std) |
|---|---|---|---|---|
| 2 | **0.905** | 0.901 ± 0.002 | **0.710** | 0.688 ± 0.015 |
| 3 | **0.924** | 0.920 ± 0.001 | **0.727** | 0.715 ± 0.012 |
| 4 | **0.929** | 0.925 ± 0.001 | **0.732** | 0.720 ± 0.006 |
| 8 | **0.933** | 0.929 ± 0.001 | **0.754** | 0.739 ± 0.006 |

Averaged over **all 255 lead groups**: team 0.909 vs one model 0.904 ± 0.001.

**What this means:**
- The team wins **at every number of leads**.
- For AUROC the gain (about +0.004) is **4 times the std**, so it is real and not noise.
- For F1 the gain is about +0.01 to +0.02. At 8 leads it is bigger than the std. At 3 leads it is about the
  same size as the std, so there we can only say "a little better".
- **Why is the F1 std so large?** Each model picks its own yes/no cut-offs, and these change a lot between
  seeds (for example, the CD cut-off goes from 0.29 to 0.54). Small changes in the cut-offs move F1 more than
  AUROC. AUROC doesn't use cut-offs.

---

## 6. The new "sure" measure (threshold-aware confidence)

### The old measure and its flaw
In EXP02, "how sure" for one class was `max(p, 1 − p)`. It measured the distance from **0.5**.
But our yes/no cut-offs are **not 0.5**. For CD the cut-off is 0.29.

**Example:** p(CD) = 0.50.
- Old measure: 0.50, which means "not sure at all".
- In reality, 0.50 is well above the CD cut-off of 0.29, so it is a fairly clear "yes".

### The new measure
For each class we measure how far p is from **that class's own cut-off t**, scaled to go from 0 to 1:
- if p is above t: `(p − t) / (1 − t)`
- if p is below t: `(t − p) / t`

So 0 means "right on the cut-off" (not sure at all), and 1 means "fully sure".
With the example above (t = 0.29, p = 0.50), the new measure is (0.50 − 0.29) / 0.71 = **0.30**: fairly sure it is "yes".

As before, a patient's confidence is the **lowest** of its 5 class values. A patient is only "sure"
if the model is sure about every class.

---

## 7. Test 2: does disagreement find the hard patients? (notebook section 9)

### What disagreement is
For each class, we take the 5 models' probabilities and compute their **std** (how spread out they are).
A patient's disagreement is the **highest** of its 5 class values. 0 means all 5 students give the same answer.

### Does it spot wrong answers?
We check how well each signal separates "team got this patient wrong" from "team got it right".
We use AUROC: 0.5 = useless (a coin flip), 1.0 = perfect.

| Leads | Share wrong | Disagreement | New confidence (team) | Old confidence (team) |
|---|---|---|---|---|
| all 8 | 38% | 0.778 | 0.808 | 0.815 |
| greedy 2 | 45% | 0.771 | 0.797 | 0.808 |
| greedy 3 | 41% | 0.786 | 0.819 | 0.833 |
| greedy 4 | 40% | 0.782 | 0.823 | 0.823 |

("Wrong" means at least one of the 5 yes/no answers is wrong, which is why the share is high.)

**What this means:**
- Disagreement **works** (about 0.78, far above 0.5).
- But the team's **own confidence works a bit better** (about 0.81).
- For spotting errors, the new and old confidence are about equally good. The new one helps in a different way:
  it makes C choose better **when to stop** (section 8).

### Surprise: disagreement goes UP with more leads
| Leads (greedy order) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Mean disagreement | 0.058 | 0.064 | 0.067 | 0.069 | 0.069 | 0.068 | 0.068 | 0.068 |

We expected it to go **down** ("more information, more agreement"). It goes **up** until about 4 leads and then stays flat.

**Our explanation:** with only 1 lead, all 5 students are careful and give similar "middle" answers.
With more leads, each one becomes bolder, and bold answers can differ more. So disagreement mostly measures
**"the students learned slightly different things"**. It does not measure "information is missing".
This is worth one or two sentences in the paper. It also tells us that disagreement is **not** a good
"ask for another lead" signal on its own, so the agent should use it **together with** confidence.

---

## 8. Test 3: assistants B and C again (notebook sections 10 and 11)

We ran C four ways. The rules are the same as EXP02 (greedy order, stop when sure). Only the "sure" signal changes:

| Name | Students | "Sure" signal |
|---|---|---|
| C-old-single | seed 0 | old confidence (exactly EXP02; the numbers matched ✓) |
| C-new-single | seed 0 | new confidence |
| C-new-team | team | new confidence |
| C-dis-team | team | low disagreement |

### Same cost (all patients answered): macro F1
| About | A one model | **A team** | C-old-single | C-new-single | **C-new-team** | C-dis-team |
|---|---|---|---|---|---|---|
| 2 leads | 0.692 | **0.710** | 0.689 | 0.700 | 0.705 | 0.690 |
| 3 leads | 0.726 | **0.727** | 0.712 | 0.712 | 0.723 | 0.713 |
| 4 leads | 0.727 | 0.732 | 0.721 | 0.725 | **0.735** | 0.722 |

**What this means:**
- The new confidence helps (C-new-single beats C-old-single), and the team helps even more (C-new-team).
- **C-new-team beats the best A at about 4 leads** (0.735 vs 0.732), for the first time. At 2 and 3 leads,
  A team is still slightly better. The differences are small (less than 1 point).
- Disagreement as a stop signal (C-dis-team) is the weakest C. This matches section 7.
- C also gets more patients **fully right** (exact match): at about 4 leads C-new-team gets 0.621 vs A team 0.599.

### Same coverage (some patients passed to a doctor): macro F1
| About | B one model, old | **B team, new confidence** | B team, disagreement | C1-new-team (cost) |
|---|---|---|---|---|
| 90% | 0.746 | **0.765** | 0.761 | 0.714 (2.6 leads) |
| 80% | 0.746 | **0.778** | 0.768 | 0.724 (3.3 leads) |

**What this means:** B with the team and the new confidence is the best "pass hard cases" method.
It is about 2 to 3 points better than EXP02's B. But it always uses **8 leads**. C1 uses only about 3 leads,
but it is about 5 points worse.

---

## 9. The small bug we fixed

The first full run stopped at section 10. One setting of C-dis-team (δ = 0, "stop only if all 5 models agree
exactly") never stops, so in C1 **no patient** was answered. The scoring function then tried to compute F1 on zero
patients and crashed.

**Fix:** if no patient is answered, the scores are "no value" (NaN), and cost and coverage are still reported.
When picking settings for the comparison table, NaN points are skipped. We kept EXP02's way of computing AUROC on
very small groups, so EXP02 and EXP03 numbers stay directly comparable (the check that C-old-single matches EXP02 still passed).
The trained models were not touched. Only the analysis was run again.

---

## 10. Summary and what comes next

### Checks (all passed)
- Seed 0 gave 0.9257 again, and its outputs, T and cut-offs matched EXP02 exactly.
- All new seeds scored above 0.90 (0.9245 to 0.9264).
- The team is not worse than single models. It is better.
- Disagreement spots errors (0.78, well above 0.5).
- C-old-single and B seed 0 gave exactly the EXP02 numbers.
- Fold 10 was never used. `results/EXP01/` and `results/EXP02/` were not changed.

### The main lessons
1. **Training is stable:** one model scores 0.926 ± 0.001. We can report error bars now.
2. **The team is better than one model** at every number of leads. All later methods should use the team.
3. **The fixed "sure" measure works:** with it, and with the team, C catches up with A and beats it at about 4 leads.
4. **Disagreement is a useful but weaker signal** than the team's own confidence, and it does **not**
   go down with more leads. The agent can use it as an **extra** input, not as the main one.
5. **The rivals are now stronger.** This makes a future win by the agent more convincing.

### The new bar for the agent (EXP04)
| Rival | Best version | Its score (macro F1) |
|---|---|---|
| A: fixed checklist | **A team** | 0.710 / 0.727 / 0.732 at 2 / 3 / 4 leads |
| B: all 8 leads, pass hard cases | **B team + new confidence** | 0.765 at 90%, 0.778 at 80% coverage |
| C2: stop when sure | **C-new-team** | 0.705 / 0.723 / 0.735 at about 2 / 3 / 4 leads |
| C1: stop when sure, else pass | **C-new-team** | 0.714 at 90%, 0.724 at 80% coverage |

To "win", the agent must beat A team and C-new-team **at the same number of leads**, and come close to
B team's quality **with far fewer than 8 leads**.

### What comes next (to be planned in a new thread)
**Experiment 4: the smart assistant (the agent).** It sees some leads and, for **each patient**, chooses:
diagnose now, ask for **a specific** next lead (not a fixed order), or pass to a doctor.
It can use the team's answers for all 255 lead groups (`subset_logits_all_seeds.npz`), so it does not need to run
the network again. It can use as inputs: the team's probabilities, the new confidence, the disagreement, and which leads it has already seen.

### The overall plan
| Step | What | Status |
|---|---|---|
| 1 | Train the base model (the student) | **Done (EXP01)** |
| 2 | Calibration + simple assistants A, B, C | **Done (EXP02)** |
| 3 | Team of 5 students + fixed "sure" | **Done (EXP03)** |
| 4 | Build the smart assistant (the agent) | Next |
| 5 | Main tests: agent vs A, B, C | Later |
| 6 | Noise tests (noisy or missing leads) | Later |
| 7 | Write the paper | Later |
| 8 | Final check on fold 10 (once) | At the very end |
| (extra) | Team of different model types (ResNet, CNN, LSTM) | Only if there is time |

### Files made by EXP03 (in `results/EXP03/`)
| File | What it holds |
|---|---|
| `model_seed1.pt` … `model_seed4.pt`, `history_seed*.json` | The 4 new models and their training history |
| `single_models_fold9.csv` | Each model's scores, and mean ± std |
| `training_curves_all_seeds.png` | Training curves of all 5 models |
| `subset_logits_all_seeds.npz` | All 5 models' outputs for all 255 lead groups (for the agent) |
| `calibration.csv`, `temperatures.json`, `thresholds.json` | T and cut-offs for each model and the team |
| `team_vs_single.csv` / `.png` | Test 1 |
| `signals_spot_errors.csv`, `disagreement.png` | Test 2 |
| `baseline_C1_variants.csv`, `baseline_C2_variants.csv`, `baseline_C_variants.png` | Test 3 |
| `comparison.csv` | The new comparison table (the bar for the agent) |
| `run_info.json`, `summary.md` | Settings and a short summary |

---

## 11. Glossary

New words from this experiment. For older words see `EXP01_explained.md` and `EXP02_explained.md`.

| Word | Simple meaning |
|---|---|
| Ensemble / team | Several models whose answers are averaged |
| Deep ensemble | An ensemble of the same network trained with different seeds |
| Seed | The number that fixes all random choices in training. A different seed gives a slightly different model |
| Mean ± std (error bars) | The average result over the seeds, and how much it varies between them |
| Within noise | A difference smaller than the normal variation between seeds, so we can't call it a real gain |
| Disagreement | How spread out the 5 models' probabilities are (std). High = the students don't agree |
| Old confidence | max(p, 1 − p): distance from 0.5 |
| New (threshold-aware) confidence | Distance from the class's own cut-off, scaled from 0 (on the cut-off) to 1 (fully sure) |
| δ (delta) | In C-dis-team: "stop when disagreement is at most δ" |
| NaN | "Not a number", meaning no value (for example, a score on zero patients) |
| Averaging logits vs probabilities | Two ways to combine a team. Averaging logits keeps the team about as bold as one model |
| A team / B team / C-new-team | The rivals rebuilt with the team's answers (and, for B and C, the new confidence) |
