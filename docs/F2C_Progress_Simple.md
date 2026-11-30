# F2C-SSM: What We Did and What Comes Next (Simple Version)

Jovan Moris D (CS23B2058), IIITDM Kancheepuram. Advisor: Dr. B. Sivaselvan. Status as of 9 Nov 2026.

## 1. The idea in one page

A **sequential recommender** looks at the items a user bought, in order, and guesses the next item.

Our base model is **Mamba4Rec**. It reads the history from left to right, one item at a time. This is called *causal*: it can only see the past.

**F2C (Future-to-Causal)** adds a teacher during training:

- The **teacher** reads the history both ways: left to right *and* right to left. So at each position it also sees what the user did *later*.
- The **student** is the normal left-to-right Mamba model.
- During training, the student tries to copy the teacher's guesses (this is called *distillation*).
- After training we **throw the teacher away**. Only the student is used to make recommendations.

**Simple analogy:** a student studies with a teacher who has already seen the answer key. In the exam, the student sits alone. The hope is that the student learned better habits from the teacher.

**Why this is good:** the final model has exactly the same size (846,784 parameters) and the same speed as Mamba4Rec. All the extra cost is only during training.

**Loss we train with:**

- Teacher learns the real next item (normal cross-entropy loss).
- Student learns to match the teacher (KL loss, weight 1.0, temperature 1).

## 2. Data and how we score

| Item | Value |
|---|---|
| Dataset | Amazon **Beauty** (5-core) |
| Users / Items / Interactions | 22,363 / 12,101 / 198,502 |
| Split | Last item = test, second-last = validation, rest = training |
| Ranking | Rank the true item against **all** 12,101 items (no sampling) |
| Main score | **NDCG@10** (higher is better; rewards putting the true item near the top 10) |
| Also reported | HR@10 (was the true item in the top 10 at all?) |
| Seeds | Every model trained 3 times (seeds 2026, 2027, 2028) and averaged |
| Hardware | Laptop RTX 3050 (4 GB) |

**When do we call it a win?** Two things must both be true:

1. Gain over Mamba4Rec is at least **6.7%**. (This is 2 times the normal run-to-run noise of the baseline, which is 3.3%.)
2. The statistical test says it is real: **Holm p < 0.05**.

## 3. Step 0: The pilot check (E1)

Before building everything, we checked one question: *does the teacher (who sees the future) actually score better?* If not, it has nothing useful to teach.

| Model | NDCG@10 (validation probe) |
|---|---|
| Teacher (sees future) | 0.0885 to 0.0893 |
| Student | 0.0751 to 0.0769 |
| Mamba4Rec | 0.0766 to 0.0774 |

**Meaning:** the teacher is 15 to 19% better. So the teacher really knows something extra. Green light to continue.

## 4. Main suite (E2): what we ran and why

We trained 8 models, each with 3 seeds. Each one answers one question.

| Model | Why we ran it |
|---|---|
| **mamba4rec** | The baseline. Everything is compared to this. |
| **f2c** | Our method. |
| sasrec | A well-known Transformer recommender, for reference. |
| gru4rec | An older RNN recommender, for reference. |
| fdist | A different "future" trick from other papers. Does F2C beat it? |
| t8_label_smoothing | Is F2C just a fancy label smoothing? (Softer targets, no teacher.) |
| t9_other_user_future | Teacher sees a **random other user's** future. If this also helps, the gain is fake. |
| t10_compute_matched | Mamba4Rec trained longer (patience 20), to match F2C's training time. Is F2C only winning because it trains longer? |

## 5. Main results

| Model | NDCG@10 | Change vs Mamba4Rec | Holm p | Real? |
|---|---|---|---|---|
| **f2c** | **0.0442** | **+5.3%** | 0.00002 | Yes |
| t8_label_smoothing | 0.0427 | +1.9% | 0.076 | No |
| mamba4rec (baseline) | 0.0419 | 0 | - | - |
| t10_compute_matched | 0.0419 | 0.0% | 1.0 | No |
| fdist | 0.0416 | -0.7% | 0.65 | No |
| t9_other_user_future | 0.0412 | -1.7% | 0.28 | No |
| sasrec | 0.0407 | -3.0% | 0.085 | No |
| gru4rec | 0.0340 | -18.8% | ~0 | Yes (worse) |

**What each line tells us, in plain words:**

- **F2C works.** It beats Mamba4Rec on all 3 seeds, and the test says the gain is real.
- **But +5.3% is below our 6.7% bar.** So it is a solid, honest gain, not yet a big one.
- **T9 fails** (another user's future does not help). So F2C helps because of the user's *own* real future, not by accident.
- **T8 gives only +1.9%.** So F2C is more than label smoothing.
- **FDist does nothing.** F2C beats the existing "future" method.
- **T10 gives 0%.** Training Mamba4Rec longer does not help (see next section).
- **Training cost:** F2C trains about 2.8 times slower (19.3 min vs 6.9 min). **Serving cost is the same.**
- **Streaming vs window evaluation:** no difference, because only 144 users have more than 50 items.

## 6. Why T10 matters (E3)

Someone could say: "F2C trains longer, so of course it wins." T10 tests this.

- We let Mamba4Rec train with patience 20 instead of 10.
- It ran 39, 43 and 47 epochs, but **the best checkpoint stayed exactly the same**.
- After its best point, validation score only goes down (the model starts to memorise, i.e. overfit).
- Direct test F2C vs T10: F2C still +5.3%, p = 0.0000034.

**Meaning:** more training time does not help the baseline. The gain comes from the teacher.

## 7. What is "Holm"? (two lines)

We tested 7 models against the baseline. With many tests, one may look "significant" by luck.
Holm fixes this: sort the p-values, multiply the smallest by 7, the next by 6, and so on. This keeps the total chance of a false alarm at 5%.

## 8. What comes next

### 8.1 Ablation suite (waiting for your go)

The main suite asked *"does F2C win?"*. The ablation suite asks *"which part of F2C matters?"*. We change one thing at a time and see if the score goes up or down.

| Arm | What we change | Question it answers |
|---|---|---|
| t2_separate_backward | Backward scan gets its own weights | Is sharing weights between the two directions better? |
| t3_student_ce | Student also learns the true next item directly | Does the student need its own label loss? |
| t4_tau2 | Temperature 2 instead of 1 | Do softer teacher guesses teach better? |
| t4_kd0.5 | Distillation weight 0.5 instead of 1.0 | How strongly should the student copy the teacher? |
| t6_gate | Gate setting 0.9 | Does the gate setting matter? |
| t7_sum_fusion | Simply add the two directions instead of a gate | Is the gate needed at all? |
| kd_cosine | Cosine similarity loss instead of KL | Is KL the right way to copy? |

- Each arm: 3 seeds. About **6 to 7 hours** in total on the laptop.
- Before running, we copy the existing F2C runs into the ablations folder so F2C is not trained again.
- **Expected outcome:** we find which settings help. If one beats the current F2C, it may push the gain past the 6.7% bar.
- **This will only start when you say so.**

### 8.2 Optional later

- **2 more seeds** (5 in total) to make the numbers more stable.
- **G1 check:** confirm our Mamba code gives the same results as the official mamba-ssm kernels.
- **ML-1M dataset** (longer sequences, where seeing the future may help more). Parked for now.

### 8.3 Known weak points (to be honest in the report)

- Only one dataset so far, and its sequences are short.
- The teacher overfits a bit (teacher training loss 4.4 vs student 5.7).
- G1 check not done yet.

## 9. Glossary

| Word | Simple meaning |
|---|---|
| Causal | Sees only the past, never the future. |
| Bidirectional | Reads the history in both directions. |
| Distillation (KD) | A small/limited model learns by copying a stronger model's answers. |
| KL loss | A number that says how different two sets of guesses are. |
| Temperature | Makes guesses softer (spread out) or sharper. |
| Seed | A random starting number. Different seeds = different training runs. |
| NDCG@10 | Score for how high the true item appears in the top 10. |
| HR@10 | Was the true item in the top 10? Yes or no, averaged. |
| p-value | Chance the gain is just luck. Small (< 0.05) = likely real. |
| Ablation | Remove or change one part to see how much it matters. |
| Overfitting | The model memorises the training data and gets worse on new data. |
