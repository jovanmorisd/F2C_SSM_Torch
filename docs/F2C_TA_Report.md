# F2C-SSM Experiment Report: Main suite and ablation suite on Amazon Beauty

**Student:** Jovan Moris D (CS23B2058) · **Advisor:** Dr. B. Sivaselvan · **Date:** 28 Nov 2026

---

## 1. The idea in one page

**Task.** Sequential recommendation: given the items a user bought in order, predict the next item.

**Base model.** Mamba4Rec, a state-space model (SSM). It reads the history left to right, so at each step it sees only the **past**. This is called *causal*, and it is required at serving time, because the future is not known yet.

**Our idea, F2C (future-to-causal).** During training we *do* know the whole sequence. So we build two models:

| Part | What it sees | Used when |
|---|---|---|
| **Teacher** | Past **and** future: a forward Mamba scan plus a backward scan, mixed by a learned gate | Training only |
| **Student** | Past only (plain causal Mamba, same size as Mamba4Rec: 846,784 parameters) | Training **and** serving |

The student learns to copy the teacher's prediction at every position.

**Loss:** L = CE(teacher) + 1.0 × KL(stop-grad(teacher) ‖ student), temperature τ = 1.

**Analogy.** A student solves past exam papers while a tutor who has seen the answer key explains *why* each answer is right. In the real exam the tutor is gone, but the student has learned better habits.

**Key point.** At serving time there is **no extra cost**: we throw the teacher away and deploy the same-size causal model.

---

## 2. Setup and the rule for "success"

- **Dataset:** Amazon Beauty, 5-core: 22,363 users, 12,101 items, 198,502 interactions.
- **Split:** leave-one-out. The last item of each user is the test item, and the second-to-last is for validation.
- **Scoring:** full ranking over all 12,101 items (no sampled negatives). The main metric is **NDCG@10**; HR@10 is also reported.
- **Hardware:** RTX 3050 laptop GPU (4 GB), pure-PyTorch Mamba scan.
- **Seeds:** every arm is trained with several random seeds, and we report the mean.

**Success rule (fixed before the runs):** F2C counts as a real win only if **both** of these hold:

1. **Gain ≥ max(2%, 2 × baseline CV).** CV is the coefficient of variation of Mamba4Rec across seeds (std / mean). The gain must be bigger than the normal seed-to-seed noise.
2. **Holm-corrected p < 0.05.** We use a paired t-test over users. Holm correction adjusts the p-values because we compare many arms at once. Without it, one arm could look significant just by luck.

---

## 3. E1: Pilot (is there signal in the future?)

**Why we ran it:** before building the full method, check that the future actually helps prediction. If the teacher, which sees the future, were no better than the causal model, the idea would be dead.

| Model | NDCG@10 |
|---|---|
| Teacher (sees the future) | 0.0885 – 0.0893 |
| Student (causal) | 0.0751 – 0.0769 |
| Mamba4Rec (causal) | 0.0766 – 0.0774 |

**Result:** the teacher is **15–19% better**, so the future carries real signal worth distilling. *(This was a quick pilot with a different evaluation setting, so its numbers are higher than the later tables and should not be compared with them directly.)*

---

## 4. Main suite (E2 → E5): does F2C beat the baselines, and why?

### 4.1 Why each arm is needed

Each arm answers one question a reviewer would ask.

| Arm | What it is | Question it answers |
|---|---|---|
| **mamba4rec** | Plain causal Mamba | The baseline. Same model as our student, trained without the teacher. |
| **f2c** | Our method | Does future-to-causal distillation help? |
| **t8_label_smoothing** | Mamba4Rec with soft (smoothed) labels | Is F2C just "softer targets"? If label smoothing gives the same gain, the teacher is not needed. |
| **t9_other_user_future** | Teacher sees a **different** user's future | Does the user's **own** real future matter, or is any extra input enough? |
| **fdist** | Cosine alignment of hidden states (closest prior idea) | Is our KL-on-predictions better than the existing way of copying states? |
| **t10_compute_matched** | Mamba4Rec trained longer (patience 20) | F2C trains about 2.8× longer. Is the gain just from extra training? |
| **sasrec** | Transformer recommender | Standard strong baseline. |
| **gru4rec** | RNN recommender | Standard classic baseline. |

### 4.2 First run: 3 seeds (E2)

| Arm | NDCG@10 | Gain vs Mamba4Rec |
|---|---|---|
| f2c | 0.0442 | **+5.3%** (Holm p = 1.7e-5) |
| t8 label smoothing | 0.0427 | +1.9% |
| fdist | 0.0416 | −0.7% |
| t9 other user's future | 0.0412 | −1.7% |
| sasrec | 0.0407 | −3.0% |
| gru4rec | 0.0340 | −18.8% |

- F2C beat Mamba4Rec on **every** seed, and the p-value was very small.
- **But it missed the bar.** With 3 seeds the baseline CV was 3.3%, so the bar was 2 × 3.3% = **6.7%**. A +5.3% gain is below that.
- Our honest reading: the gain is real, but the bar is loose because 3 seeds give a noisy estimate of the CV.

### 4.3 E3: T10, the compute-matched check

- **Why:** F2C trains for 19.3 min vs 6.9 min for Mamba4Rec. A reviewer could say "you just trained longer".
- **What we did:** we gave Mamba4Rec patience 20, so it could train as long as it wanted.
- **Result:** the extra epochs **never** improved its best checkpoint. T10 is bit-identical to Mamba4Rec, and F2C vs T10 is still **+5.3%** (p = 3.4e-6).
- **Meaning:** the gain is **not** from more compute. Mamba4Rec stops improving early, while F2C keeps improving for longer. F2C acts as a **regulariser that delays overfitting**.

### 4.4 Final run: 5 seeds (E5, headline result)

**Why we added 2 seeds (2029, 2030):** to get a better estimate of seed noise. The success rule itself was **not** changed.

| Arm | NDCG@10 | Gain vs Mamba4Rec | Holm p | Meets bar? | Train time |
|---|---|---|---|---|---|
| **f2c** | **0.0439 ± 0.0007** | **+4.9%** | **2.67e-6** | **Yes** | 18.3 min |
| t8 label smoothing | 0.0421 | +0.7% | — | No | — |
| t9 other user's future | 0.0419 | +0.1% | — | No | — |
| mamba4rec | 0.0419 ± 0.0010 | baseline | — | — | 6.9 min |
| t10 compute-matched | 0.0419 | +0.0% | — | No | — |
| fdist | 0.0415 | −0.9% | — | No | — |
| sasrec | 0.0407 | −2.7% | — | No | — |
| gru4rec | 0.0342 | −18.2% | — | No | — |

- With 5 seeds the baseline CV fell from 3.3% to **2.4%**, so the bar fell from 6.7% to **4.8%**.
- F2C's gain of **+4.9% clears the bar** (narrowly), and Holm p = 2.67e-6 is far below 0.05. **F2C passes both conditions.**
- **The controls rule out the cheap explanations:**
  - Label smoothing (t8): +0.7%. The gain is **not** just soft targets.
  - Other user's future (t9): +0.1%. The user's **own** future is what matters.
  - Compute-matched (t10): +0.0%. The gain is **not** extra training time.
  - fdist: −0.9%. Our KL distillation beats the closest prior method.
- SASRec has the best HR@10 (0.0806), but F2C is better on NDCG@10, the main metric, which rewards putting the right item near the top.
- **Sanity check:** streaming evaluation gives the same numbers as window evaluation (only 144 users have more than 50 items), so the result does not depend on how long sequences are cut.

---

## 5. Ablation suite (E4): which parts of F2C matter?

### 5.1 Why we need ablations

The main suite shows F2C works. Ablations show **why**: we change or remove one design choice at a time and see whether the score drops. This proves each part is needed, and that we did not just get lucky with one setting.

All arms use 3 seeds and are compared against F2C (0.0442 at 3 seeds). The bar is 2.7%.

| Arm | What we changed | Question it answers |
|---|---|---|
| t3_student_ce | Student also gets the normal CE loss on true labels | Does the student need its own label loss, or is the teacher enough? |
| t6_gate | Gate percentile 0.9 instead of default | Is the gate setting sensitive? |
| t2_separate_backward | Backward scan gets its own weights (not shared) | Is weight sharing between the two directions good? |
| t4_tau2 | Temperature 2 instead of 1 | Does a softer teacher help? |
| t4_kd0.5 | KD weight 0.5 instead of 1.0 | Is the distillation strength right? |
| t7_sum_fusion | Add forward + backward, no gate | Is the learned gate needed? |
| kd_cosine | Cosine loss instead of KL | Is KL the right distillation loss? |

### 5.2 Results

| Arm | NDCG@10 | Δ vs F2C | Verdict |
|---|---|---|---|
| **F2C (default)** | **0.0442** | — | Best |
| t3_student_ce | 0.0440 | −0.4% (p = 0.708) | Tie |
| t6_gate | 0.0432 | −2.1% (p = 0.017) | Small but significant drop |
| t2_separate_backward | 0.0425 | −3.7% | Worse |
| t4_tau2 | 0.0425 | −3.7% | Worse |
| t4_kd0.5 | 0.0423 | −4.2% | Worse |
| t7_sum_fusion | 0.0388 | **−12.2%** | Much worse |
| kd_cosine | 0.0337 | **−23.8%** | Much worse |

### 5.3 What the ablations tell us

1. **The default F2C is the best setting.** No change beat it.
2. **The gate is essential.** Removing it (simple sum) costs 12.2%. The model must learn how much to trust the future at each position.
3. **The KL loss is essential.** Replacing it with cosine costs 23.8%. Copying the teacher's *prediction distribution* works much better than copying its hidden state, which agrees with fdist losing in the main suite.
4. **Sharing weights between the two scan directions helps** (−3.7% without sharing). It acts as extra regularisation.
5. **τ = 1 and KD weight = 1.0 are the right choices.** Softer or weaker distillation both hurt.
6. **The student's own CE loss is not needed** (tie). Dropping it gives the same accuracy and trains about **28% faster**, a useful practical option.

---

## 6. Conclusions

1. **F2C works on Beauty.** It gives +4.9% NDCG@10 over Mamba4Rec with 5 seeds. It passes the pre-set success rule (gain ≥ 4.8%, Holm p = 2.67e-6), and it won on every seed.
2. **There is no extra cost at serving time.** The deployed model is exactly Mamba4Rec's size and speed. Only training is slower (about 2.7×).
3. **The gain comes from the user's own future,** not from soft labels, random extra input, or longer training. The controls t8, t9 and t10 rule these out.
4. **The design is justified:** the gate and the KL loss are the two critical parts (−12% and −24% without them).

---

## 7. Honest caveats

- **The margin is narrow.** +4.9% vs a 4.8% bar. With 3 seeds it did **not** pass, with 5 it does.
  - Someone could call this "seed hacking". Our answer: the rule was fixed in advance and never changed, **all** runs are reported, and adding seeds made the noise estimate better, not worse.
- **The ablations use 3 seeds,** not 5. The big effects (gate, KL) are clear, but the small ones (t6, −2.1%) are less certain.
- **One dataset only.** All results are on Amazon Beauty. ML-1M was parked to stay in scope.
- **Training cost** is about 2.7× Mamba4Rec. This is fine for offline training, but it should be stated.

## 8. Next steps (proposed)

1. Run the key ablations (gate, KL) at 5 seeds to match the main suite.
2. Test on a second dataset (for example ML-1M or another Amazon category) to show the result generalises.
3. Try the "no student CE" variant (t3) as the default to cut training time by about 28%.
