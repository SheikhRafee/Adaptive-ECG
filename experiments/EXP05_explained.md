# Experiment 5 explained in simple words

This file explains Experiment 5 (EXP05) from start to end. It uses the real numbers from
`results/EXP05/`. You don't need to read the code to follow it.

Section 0 is a short story without technical words, for a quick first read.
Sections 1 to 11 give the full details. Section 12 is a glossary of the new words.
All scores are **macro F1 out of 100** on the **test half**, unless the text says otherwise.

---

## 0. The simple story (read this first)

### Where we were
- **Experiment 1:** one **student** (the model) learned to read heart **photos** (the **leads**).
- **Experiment 2:** simple rival **assistants**: A (a fixed checklist of photos), B (look at all 8 photos, then pass
  unsure patients to a human) and C (stop as soon as you feel sure).
- **Experiment 3:** a **team of 5 students**. Better than one student.
- **Experiment 4:** a smart assistant (the **agent**) that picks photos for each patient. On clean photos it only **tied** the checklist.

### What Experiment 5 did: break some photos on purpose
In real hospitals, photos are not always perfect. We tested two kinds of trouble:
- **Missing photo:** a wire fell off. Everyone sees this before starting, so nobody asks for that photo.
- **Noisy (blurry) photo:** the wire moved, the muscles shook, or the line drifted. You only see it **after** you take the photo,
  so it still costs one photo. We used **real** hospital noise recordings (the NSTDB database), at 4 strengths from light to extreme.

We also gave everyone a **blurry-photo check** (a small noise detector). Every method could use it to throw away a bad photo.
And we built a **noise-aware assistant** that practised on broken photos.

### What we found
1. **Light and strong noise don't matter.** The team just ignores it. A noisy photo still **helps** more than no photo.
   Everyone scores about the same as on clean photos (about 72 to 73).
2. **Extreme noise matters a lot.** With 2 extremely noisy photos, the checklist falls from **72.7 to 63.6**.
   The noise-aware assistant gets **70.0**, and the EXP04 assistant + the blurry-photo check gets **70.7**, the best.
   This is the first time an assistant beats the checklist by a clear, real margin (**+6.4**).
3. **But most of that win comes from one simple trick: throw away the bad photo.** The checklist + the blurry-photo check already gets **68.2**.
   The assistant beats that by only +1.8, which is right on the edge of luck.
4. **Missing photos:** with 3 photos missing, the EXP04 assistant does a little better than the checklist (71.2 vs 69.4).
5. **New kinds of noise:** when the noise-aware assistant never practised on one kind of noise (electrode movement), it lost most of its advantage.
6. **Passing to a human:** B (all photos + the blurry-photo check) is still the best when 80% of patients get an answer (73.8 at extreme noise).
   The assistant gets 71.3 with only 3 photos.
7. **The team is tougher than one student.** When photos break, the team loses less (2.3 points on average vs 3.1).

### Why this matters
This is the test the paper's title promises. The honest answer: **adapting to each patient helps only when photos are badly broken.**
And most of the help comes from **noticing and throwing away bad photos**, and from **stopping at the right time**, not from a clever photo order.

---

## 1. Why do we need Experiment 5?

The paper promises tests "under missing leads and noise". In EXP04 the assistant tied the checklist on clean photos.
A fixed checklist can't react to trouble: it asks for the same photos every time, even broken ones. The assistant can react.
So this was the assistant's best chance to win.

We asked four questions:
1. **How much does each kind of trouble hurt** each method (and one student vs the team)?
2. With the **same number of photos**, does the assistant beat the checklist **and** a simple "throw away the noisy photo" rule?
3. When we pass patients to a human, do we **catch the broken recordings**? Is it still **fair** to all 5 diseases?
4. Can the noise-aware assistant handle a **kind of noise it never saw** in practice?

---

## 2. How we broke the photos

### Two notebooks
- **Part 1 (GPU), `EXP05a_noise_logits.ipynb`:** adds the noise and asks the 5 students about every possible group of photos.
- **Part 2 (CPU), `EXP05b_trouble_tests.ipynb`:** only looks up those saved answers and runs all the assistants. No neural network runs here,
  so the GPU is not needed. The helpers are decision trees (scikit-learn), which run on the CPU.

### The 12 scenarios
| # | Name | What is broken |
|---|---|---|
| 0 | clean | nothing (the EXP04 reference) |
| 1 to 3 | M1, M2, M3 | 1, 2 or 3 random photos missing |
| 4, 6 | N1-mild, N2-mild | 1 or 2 random photos noisy, SNR 6 dB (noise 4× weaker than the heart signal) |
| 5, 7 | N1-strong, N2-strong | SNR 0 dB (noise as strong as the signal) |
| 8, 10 | N1-severe, N2-severe | SNR -6 dB (noise 4× stronger) |
| 9, 11 | N1-extreme, N2-extreme | SNR -12 dB (noise 16× stronger) |

- Any photo could be broken, **V5 included** (V5 is the first photo everyone takes). If V5 is missing, everyone starts with the next photo on the checklist.
- Each noisy photo got one of 3 real noise types: **bw** (baseline wander, the line drifts), **ma** (muscle shaking), **em** (electrode motion, jumps).
- **Practice noise vs exam noise:** each noise recording was cut in two by time. The tune half got noise from the first part,
  the test half from the second part. So no method ever saw the exam noise in practice.
- **Missing photos are free; noisy photos cost 1.** You can see a loose wire before you start, but you only see noise after you take the photo.

### A change during the experiment: stronger noise
We first planned only mild (6 dB) and strong (0 dB) noise. After Part 1 we found that **0 dB noise did not hurt**:
with 3 photos the checklist scored 72.3 (clean 72.7). And throwing the noisy photo away made it **worse** (69.6).
So there was nothing to win. We added -6 dB and -12 dB, which other ECG noise papers also use. The milder levels stayed in, because
"the team shrugs off this noise" is also a real result.

---

## 3. The blurry-photo check (noise detector)

### Version 1 failed
The first check used 3 simple numbers per photo (slow power, fast power, size). It caught only **13%** of strong-noise photos,
and for electrode motion only 4%, the same as its false alarms on clean photos. Clean PTB-XL photos already vary a lot in these numbers.
With a check that weak, the "+ drop" rivals would have been useless, and the assistant would have won unfairly. So we fixed it before Part 2.

### Version 2: 6 numbers and a small detector
Each photo gets 6 numbers. The new ones are: "do the heart beats repeat nicely?", "is the signal spiky like a real ECG?" and "how much slow drift is there?".
A small **logistic regression** (a simple weighted sum) learned from **practice noise on the tune half only** to say "noisy or not".
Its bar was set so that only **3% of clean photos** get flagged.

Share of photos flagged (test half):
| Noise | 6 dB | 0 dB | -6 dB | -12 dB |
|---|---|---|---|---|
| baseline wander | 4% | 17% | 76% | 100% |
| muscle | 7% | 48% | 96% | 100% |
| electrode motion | 5% | 10% | 56% | 86% |
| **all** | 6% | 25% | 77% | 95% |

Clean photos flagged: 3.1%. Detector AUROC (clean vs noisy): 0.92 overall, 0.99 at -12 dB.

**What this means:** the check catches almost all heavy noise and little light noise. That is fine, because light noise doesn't hurt the team (section 5).
Electrode motion is the hardest to spot, because it looks a bit like real heart beats.

A second detector was trained **without** electrode motion, for the unseen-noise test (section 9).

---

## 4. The methods we compared

| Name | What it does | Uses the blurry-photo check? |
|---|---|---|
| A team | fixed checklist (V5, V1, II, I, V2, V3, V6, V4), skips missing photos | no |
| A team + drop | same, but throws away flagged photos (they still cost 1) | yes |
| B team (+ drop) | all available photos, passes unsure patients to a human | no (yes) |
| C (+ drop) | checklist, stops when sure | no (yes) |
| Agent-clean | the EXP04 assistant, unchanged (never saw noise) | no |
| Agent-clean + drop | the EXP04 assistant + the blurry-photo check | yes |
| **Agent-aware** | new assistant trained on broken photos; sees the detector score; a learned **keep/drop helper** decides if a photo stays | yes, learned |
| Oracle-k | cheats: knows the best k photos for each patient | ceiling only |

Two safety rules for everyone: the team is never left with zero photos, and a thrown-away photo can't be asked for again.

**Two ways to set the stop bars:**
- **Re-picked:** chosen again on the tune half of each scenario ("we know what kind of trouble is coming"). Used for the main tables.
- **Clean settings:** chosen on clean photos and used unchanged ("trouble comes by surprise"). See section 10.

---

## 5. Checks before the real tests (all passed)

- **Part 1:** all 5 students gave exactly the saved EXP03 answers on clean photos (difference 0). Team AUROC 93.3.
- **Part 1:** groups of photos with no noisy photo gave exactly the clean answers (difference 0). So the noise went only where it should.
- **Part 1:** the patterns of the first 7 scenarios did not change when the stronger levels were added.
- **Part 2:** A, B and C on clean photos gave exactly the EXP04 numbers (difference 0).
- **Part 2:** EXP04 saved the helpers' guesses, not the helpers. We rebuilt them with the same data and settings, and the guesses matched exactly (Spearman 1.000).
  The rebuilt assistant scored 72.76, the same as EXP04.
- Fold 10 was never used. The students were never retrained.

**How good are the new helpers?** The value helper's guesses match the true gain only weakly: Spearman 0.14 on clean photos, up to 0.23 at extreme noise
(EXP04 was 0.18). The **keep/drop helper** was no better than the detector alone at spotting photos that hurt (AUROC 0.63 vs 0.64 at N2-extreme, about 0.5 at light noise).

---

## 6. Test 1: how much does trouble hurt? (robustness)

Checklist (A team) with 3 photos and with all available photos:

| Scenario | 3 photos | All photos | Drop from clean (3 photos) |
|---|---|---|---|
| clean | 72.7 | 75.4 | 0 |
| M1 / M2 / M3 | 72.2 / 70.6 / 69.4 | 74.6 / 74.0 / 72.5 | 0.5 / 2.1 / 3.3 |
| N2-mild | 72.6 | 75.1 | 0.1 |
| N2-strong | 72.3 | 75.2 | 0.4 |
| N2-severe | 68.7 | 71.5 | 4.0 |
| N2-extreme | **63.6** | **63.8** | **9.0** |

**What this means:**
- Light and strong noise barely hurt. The students were trained with random photos hidden, so they are used to imperfect input.
- Extreme noise hurts a lot. With 2 extreme-noise photos, **taking all 8 photos is no better than taking 3** (63.8 vs 63.6),
  because more photos means a bigger chance of taking the broken ones.
- Missing photos hurt less than extreme noise. A missing photo is "honest": the team knows it is gone. A noisy photo **lies**.

### One student vs the team
Average drop over the 11 trouble scenarios: with 3 photos, the **team loses 2.3 points, one student loses 3.1**.
With all photos they lose about the same (2.7 vs 2.5). At N2-extreme with 3 photos: team 63.6, one student 62.5.
So the team is a bit tougher, mostly when it has few photos.

---

## 7. Test 2: the same number of photos (the main test)

About 3 photos, all patients answered, re-picked settings:

| Scenario | A team | A + drop | C + drop | Agent-clean | Agent-clean + drop | Agent-aware | Oracle-3 |
|---|---|---|---|---|---|---|---|
| clean | 72.7 | 72.3 | 71.8 | **72.7** | 72.6 | 72.1 | 90.4 |
| M3 (3 missing) | 69.4 | 69.4 | 69.8 | **71.2** | 70.8 | 70.5 | 83.0 |
| N2-strong (0 dB) | 72.3 | 71.3 | 70.4 | **72.8** | 72.6 | 72.0 | 91.1 |
| N2-extreme (-12 dB) | 63.6 | 68.2 | 69.4 | 65.2 | **70.7** | 70.0 | 91.0 |

(The Oracle here may pick any 3 photos, V5 not required, so it is higher than in EXP04.)

**Is it real or luck?** Paired bootstrap, 95% interval, Agent-aware minus the rival, about 3 photos:
| Scenario | vs A team | vs A + drop | vs C + drop |
|---|---|---|---|
| clean | −0.6 [−2.3, +1.1] | −0.3 [−2.0, +1.5] | +0.3 [−1.6, +2.2] |
| M3 | +1.1 [−0.5, +2.7] | +1.0 [−0.5, +2.6] | +0.7 [−1.0, +2.2] |
| N2-strong | −0.3 [−1.9, +1.3] | +0.7 [−0.9, +2.6] | +1.6 [−0.2, +3.4] |
| N2-extreme | **+6.4 [+4.3, +8.5]** | +1.8 [−0.0, +3.7] | +0.6 [−1.1, +2.5] |

**What this means:**
- On clean, missing and mildly noisy photos, **everyone is tied**. No difference is bigger than luck.
- At extreme noise, the assistant **clearly beats the plain checklist** (+6.4, the interval is far above 0).
- But against the checklist **with the blurry-photo check**, the win is only +1.8, right at the edge of luck. And against "stop when sure + drop" it is a tie.
- The best method at extreme noise is the **EXP04 assistant + the simple blurry-photo check** (70.7). The new learned keep/drop helper did not add anything.

### Which noisy photos did each method keep? (about 3 photos)
| Scenario | A team | A + drop | Agent-aware |
|---|---|---|---|
| N2-strong | 37% | 29% | 30% |
| N2-extreme | 37% | **2%** | 9% |

The simple drop rule throws away more extreme-noise photos than the assistant does. At extreme noise, throwing away is almost always right.

### Picking photos is still not the strength
When the noise-aware assistant must take **exactly** 3 photos (Agent-aware-k), it scores lower than the checklist on clean photos (70.7 vs 72.7)
and at N2-extreme (67.8 vs A + drop 68.2). So again, the gain comes from **stopping at the right time and dropping bad photos**, not from the photo order.
This matches EXP04.

---

## 8. Test 3: passing patients to a human

About 80% of patients answered:

| Scenario | B team (8) | B + drop (8) | C1 + drop | Agent-aware + risk | Agent-aware + team confidence |
|---|---|---|---|---|---|
| clean | **77.8** | 76.8 | 71.9 | 70.2 | 72.8 |
| N2-strong | **76.3** | 75.3 | 70.6 | 70.5 | 72.4 |
| N2-extreme | 67.6 | **73.8** | 70.7 | 68.8 | 71.3 |

**What this means:**
- **B is still the best**, but it uses 8 photos. At extreme noise, B **needs** the blurry-photo check: without it B falls to 67.6.
- The assistant with the **team's confidence** is the best low-cost option (71.3 with about 3 photos). The learned risk helper is worse again, as in EXP04.

### Does passing to a human catch the broken recordings?
At extreme noise and 80% coverage, the assistant + risk passes **45%** of patients who still have a noisy photo to a human,
and only **17%** of the other patients. So yes: patients with bad photos are much more likely to be passed on. That is what we want.

### Fairness to the 5 diseases
The gap between the best-served and worst-served disease (smaller is fairer), at about 80%:
| Scenario | B team | B + drop | Agent-aware + team confidence | Agent-aware + risk |
|---|---|---|---|---|
| N2-strong | 0.27 | 0.24 | 0.29 | 0.29 |
| N2-extreme | 0.12 | 0.24 | 0.27 | 0.30 |

All the 3-photo methods are less fair than B. As in EXP04, the learned risk helper is the least fair.

---

## 9. Test 4: noise it never practised on

We trained a second noise-aware assistant **without any electrode-motion (em) noise**, and tested both on patients whose noisy photos had em noise.
Exactly 3 photos:

| Scenario | A team | A + drop (detector without em) | Agent-aware (saw em) | Agent-aware-no-em |
|---|---|---|---|---|
| N2-strong | **72.5** | 71.3 | 69.7 | 71.1 |
| N2-severe | 66.8 | 65.8 | 67.3 | **68.5** |
| N1-extreme | 62.8 | 67.5 | **69.9** | 65.8 |
| N2-extreme | 60.3 | 63.9 | **66.3** | 63.2 |

**What this means:** at extreme noise, the assistant that never saw em noise loses most of its edge (63.2 vs 66.3), and it is no better than the simple
drop rule (63.9). The assistant learned "these kinds of noise look bad", not a general idea of a bad photo. This is an honest weak spot.

---

## 10. Surprise trouble: settings from clean photos

If we keep the stop bars from clean photos (trouble comes by surprise), the assistants **change how many photos they take** on their own:
| Scenario | Agent-aware | Agent-clean | C |
|---|---|---|---|
| clean | 2.9 | 3.0 | 2.9 |
| M3 | 2.6 | 2.6 | 2.4 |
| N2-strong | 3.3 | 3.1 | 3.0 |
| N2-extreme | 3.6 | 3.5 | 3.4 |

With noisy photos they feel less sure, so they ask for more photos. With missing photos there is less to take, so they take fewer.
This is sensible behaviour: the methods that stop when sure react to trouble automatically, while the checklist always takes 3.

---

## 11. Summary and what comes next

### Checks (all passed)
- Students and A, B, C matched the earlier experiments exactly. The rebuilt EXP04 assistant matched exactly.
- The noise went only where it should. Practice and exam noise came from different parts of the recordings.
- The blurry-photo check flags 3% of clean photos. Oracle is above every method. Fold 10 was never used.

### The main lessons
1. **The team shrugs off light and strong noise.** A noisy photo still helps. This is a nice robustness result for the paper.
2. **Extreme noise is where adapting pays off.** The assistant beats the fixed checklist by +6.4 points (a real difference).
3. **The simplest fix does most of the work.** "Throw away a photo that looks broken" gets most of that gain. The best method was the
   EXP04 assistant + this simple check (70.7). The learned keep/drop helper added nothing.
4. **Photo order is still not the strength.** Fixed-count picking stays below the checklist. The gains come from stopping and dropping.
5. **Unseen noise is a weak spot.** The noise-aware assistant does not carry its edge over to a noise type it never practised on.
6. **B (all 8 photos + check + pass to a human) is still the best quality.** The assistant gets about 97% of it with 3 photos at extreme noise.
7. **The team is tougher than one student** when it has few photos.

### A sentence for the paper
"Adapting per patient helps only when leads are badly corrupted; most of the gain comes from discarding corrupted leads and stopping adaptively,
not from choosing a patient-specific lead order."

### The overall plan
| Step | What | Status |
|---|---|---|
| 1 | Train the base model (the student) | **Done (EXP01)** |
| 2 | Calibration + simple assistants A, B, C | **Done (EXP02)** |
| 3 | Team of 5 students + fixed "sure" | **Done (EXP03)** |
| 4 | The smart assistant + the 3 tests | **Done (EXP04)** |
| 5 | Missing and noisy photos | **Done (EXP05)** |
| 6 | Write the paper | Next |
| 7 | Final check on fold 10 (once) | At the very end |
| (extra) | Trial-and-error assistant (RL), team of different model types | Only if there is time |

### Files made by EXP05 (in `results/EXP05/`)
| File | What it holds |
|---|---|
| `noisy_logits_*.npz` (8 files) | The team's answers for every photo group in each noisy scenario |
| `patterns.npz` | Which photos are broken for each patient in each scenario |
| `quality_scores.npz`, `quality_check.csv` | The blurry-photo scores, the detector, and how well it catches noise |
| `noise_types.png`, `noise_examples.png` | Pictures of the real noise and of a clean vs noisy photo |
| `test1_robustness.csv`, `robustness.png` | Test 1 |
| `test2_same_cost.csv`, `noisy_leads_used.csv`, `f1_vs_cost_*.png` | Test 2 |
| `test3_abstain.csv`, `test3_abstain_by_class.csv` | Test 3 |
| `test4_unseen_noise.csv` | Test 4 |
| `comparison.csv` | The final table with bootstrap intervals |
| `run_info_part1.json`, `run_info_part2.json`, `summary_part1.md`, `summary.md` | Settings, checks and summaries |

---

## 12. Glossary

New words from this experiment. For older words see `EXP01_explained.md` to `EXP04_explained.md`.

| Word | Simple meaning |
|---|---|
| Scenario | One kind of trouble, applied to every patient with a fixed random seed |
| Missing lead | A photo that can't be taken (wire off). Known before starting, costs nothing |
| Noisy lead | A photo spoiled by noise. Only known after taking it, so it costs 1 |
| SNR (dB) | Signal-to-noise ratio: heart signal strength vs noise strength. 0 dB = equal, -12 dB = noise 16× stronger |
| NSTDB | MIT-BIH Noise Stress Test Database: real ECG noise recordings (bw, ma, em) |
| bw / ma / em | Baseline wander (drift) / muscle artifact (shaking) / electrode motion (jumps) |
| Practice vs exam noise | Different parts of the noise recordings for the tune half and the test half |
| Quality scores | 6 numbers per photo that grow when it looks noisy |
| Noise detector | A small logistic regression that turns the 6 numbers into one "noisy?" score |
| Flag / drop | A photo whose detector score is above the bar is flagged and thrown away (it still costs 1) |
| Keep/drop helper | The noise-aware assistant's learned version of the drop rule |
| Agent-clean | The EXP04 assistant, unchanged |
| Agent-aware | The new assistant that practised on broken photos |
| Re-picked vs clean settings | Stop bars chosen again for each kind of trouble vs kept from clean photos |
| Catch rate | How often patients with a noisy photo are passed to a human |
| Robustness | How little a method's score drops when photos break |
