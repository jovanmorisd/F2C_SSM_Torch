# F2C-SSM Experiment Results Log

**Jovan Moris D (CS23B2058), IIITDM Kancheepuram · Advisor: Dr. B. Sivaselvan**

This is a running log. Add new experiments at the end as new numbered sections (newest last) and update the summary table at the top. Every number here comes from files in `runs/`; the source folder is given for each experiment so it can be re-checked.

---

## Summary of all experiments so far

| # | Date | Dataset | What | Main result | Status |
|---|---|---|---|---|---|
| E1 | 2026-11-07 | Beauty | Gate G2 pilot: teacher vs student on held-out users | Teacher beats student by 15–19% NDCG@10, so the future carries usable signal | Passed (1 seed, provisional) |
| E2 | 2026-11-08 | Beauty | Main suite: 7 arms × 3 seeds, streaming evaluation | F2C +5.3% NDCG@10 over Mamba4Rec (Holm p = 1.7e-5), below the 6.7% bar | Done |
| E3 | 2026-11-09 | Beauty | T10 compute-matched baseline (Mamba4Rec, patience 20) | Identical to Mamba4Rec (extra epochs never helped); F2C still +5.3% over it (p = 3.4e-6) | Done |
| E4 | 2026-11-10 | Beauty | Ablation suite: 7 single-change arms × 3 seeds vs F2C | No change beats the default F2C; gate fusion and KL loss matter most (sum fusion −12%, cosine KD −24%) | Done |
| E5 | 2026-11-10 | Beauty | Main suite re-run with 5 seeds (added 2029, 2030) | F2C +4.9% over Mamba4Rec (Holm p = 2.7e-6); bar fell to 4.8%, so F2C now meets it (narrowly) | Done |
| E6 | — | ML-1M | Main suite | — | Parked |

---

## Common setup (applies to all experiments unless stated)

| Item | Value |
|---|---|
| Code | `F2C-SSM/` (66 unit tests pass, incl. 26 leakage tests) |
| Hardware | Laptop RTX 3050, 4 GB; PyTorch 2.14.1+cu132; pure-PyTorch Mamba scan (no `mamba-ssm` kernels on Windows) |
| Data | Amazon Beauty 5-core: 22,363 users, 12,101 items, 198,502 interactions (matches published numbers) |
| Split | Leave-one-out: last item = test, second-last = validation, rest = training |
| Training | All-position next-item training, max_len 50, batch 256, Adam lr 0.001, no weight decay, up to 300 epochs, early stopping on validation NDCG@10 with patience 10 |
| Model | d_model 64, 1 Mamba layer, d_state 32, d_conv 4, expand 2, dropout 0.2 |
| F2C defaults | Shared backward weights, gate fusion, teacher CE weight 1.0, KD weight 1.0, temperature 1.0, student CE off, KL distillation |
| Evaluation | Full ranking over all items (no sampling), HR / NDCG / MRR @ 5, 10, 20; test score uses the best-validation checkpoint |
| Statistics | Per-user NDCG@10 averaged over seeds; paired t-test over users vs the baseline; Holm correction across arms |
| Success criterion (set in the plan before running) | NDCG@10 gain ≥ max(2%, 2 × baseline seed-to-seed CV) **and** Holm p < 0.05 |

Parameter counts: Mamba4Rec, T8 and FDist have 846,784. F2C and T9 have 855,104 during training; the extra 8,320 are the fusion gate and the NoFuture vector, which only the teacher uses. **The deployed F2C student is exactly Mamba4Rec-sized.** SASRec has 877,824 and GRU4Rec 857,280.

---

## E1. Gate G2 pilot (2026-11-07)

**Question.** Does the bidirectional teacher actually predict better than the causal student? If it doesn't, there is nothing to distil.

**Setup.** Beauty, F2C, 1 seed, 30 epochs. 2,000 users are held out of training entirely, and every position of their sequences is scored (`data.probe_users=2000`).

**Result (probe NDCG@10 over the last epochs).**

| Model | Probe NDCG@10 |
|---|---|
| F2C teacher (past + future) | 0.0885–0.0893 |
| F2C student (past only) | 0.0751–0.0769 |
| Mamba4Rec (separate run) | 0.0766–0.0774 |

**Reading.** The teacher is 15–19% better than the student on unseen users, so the future carries signal the student lacks. Gate G2 passes (provisionally: 1 seed). One warning sign: teacher train CE is 4.4 against the student's 5.7, so the teacher may be overfitting.

---

## E2. Beauty main suite (2026-11-08)

**Command.**

```bash
python scripts/run_experiments.py --dataset beauty --suite main --stream
python scripts/analyze.py --dataset beauty --suite main
```

**Source.** `runs/beauty/main/` (per-run `results.json`, `test_ranks.npy`, `stream_results.json`; the summary is in `summary.md` / `summary.json`).

**Arms.**

| Arm | What it is | Why it is here |
|---|---|---|
| `mamba4rec` | Causal Mamba, plain CE | Baseline |
| `f2c` | F2C-SSM, default settings | Our method |
| `t8_label_smoothing` | Mamba4Rec + label smoothing 0.1 | Control: is F2C just "soft targets"? |
| `t9_other_user_future` | F2C, but the teacher reads *another user's* future | Control: does the *real* future matter, or only the extra regularisation? |
| `fdist` | Mamba4Rec + cosine alignment to future states (FDistRec-style) | Closest prior idea |
| `sasrec` | Transformer baseline | Standard comparison |
| `gru4rec` | RNN baseline | Standard comparison |

### E2.1 Test results (mean ± sd over seeds 2026, 2027, 2028; 22,363 test users)

| Arm | HR@10 | NDCG@10 | MRR@10 | NDCG@20 | Gain vs baseline | p (Holm) | Meets criterion |
|---|---|---|---|---|---|---|---|
| **f2c** | 0.0712 ± 0.0015 | **0.0442 ± 0.0006** | 0.0359 ± 0.0003 | 0.0500 ± 0.0005 | **+5.3%** | **1.69e-05** | no |
| t8_label_smoothing | 0.0688 ± 0.0017 | 0.0427 ± 0.0008 | 0.0347 ± 0.0006 | 0.0487 ± 0.0011 | +1.9% | 0.0605 | no |
| mamba4rec (baseline) | 0.0680 ± 0.0018 | 0.0419 ± 0.0014 | 0.0340 ± 0.0013 | 0.0481 ± 0.0017 | — | — | — |
| fdist | 0.0675 ± 0.0011 | 0.0416 ± 0.0006 | 0.0338 ± 0.0006 | 0.0480 ± 0.0013 | −0.7% | 0.325 | no |
| t9_other_user_future | 0.0669 ± 0.0007 | 0.0412 ± 0.0003 | 0.0334 ± 0.0003 | 0.0475 ± 0.0002 | −1.7% | 0.188 | no |
| sasrec | **0.0806 ± 0.0017** | 0.0407 ± 0.0008 | 0.0284 ± 0.0006 | 0.0489 ± 0.0008 | −3.0% | 0.0637 | no |
| gru4rec | 0.0600 ± 0.0017 | 0.0340 ± 0.0008 | 0.0262 ± 0.0006 | 0.0408 ± 0.0014 | −18.8% | 2.16e-25 | no |

The success threshold came out at **6.7%**: baseline CV is 3.3%, so 2 × CV = 6.7%, which is larger than 2%.

### E2.2 Per-seed numbers (validation NDCG@10 / test NDCG@10, best epoch)

| Arm | Seed 2026 | Seed 2027 | Seed 2028 |
|---|---|---|---|
| mamba4rec | 0.0552 / 0.0435, ep 19 | 0.0531 / 0.0411, ep 23 | 0.0540 / 0.0412, ep 27 |
| f2c | 0.0562 / 0.0440, ep 40 | 0.0546 / 0.0436, ep 46 | 0.0563 / 0.0448, ep 31 |
| t8_label_smoothing | 0.0562 / 0.0436, ep 19 | 0.0545 / 0.0420, ep 28 | 0.0550 / 0.0424, ep 29 |
| t9_other_user_future | 0.0545 / 0.0411, ep 24 | 0.0528 / 0.0416, ep 35 | 0.0540 / 0.0410, ep 18 |
| fdist | 0.0549 / 0.0423, ep 19 | 0.0537 / 0.0410, ep 29 | 0.0537 / 0.0416, ep 24 |
| sasrec | 0.0507 / 0.0402, ep 11 | 0.0507 / 0.0416, ep 20 | 0.0501 / 0.0402, ep 25 |
| gru4rec | 0.0473 / 0.0344, ep 40 | 0.0484 / 0.0331, ep 44 | 0.0471 / 0.0346, ep 31 |

F2C beats Mamba4Rec on **every seed**, on both validation and test.

### E2.3 Training cost (mean per run, laptop GPU)

| Arm | Best epoch | Train minutes |
|---|---|---|
| mamba4rec | 23 | 6.9 |
| f2c | 39 | 19.3 |
| t8_label_smoothing | 25 | 6.9 |
| t9_other_user_future | 26 | 13.6 |
| fdist | 24 | 7.0 |
| sasrec | 19 | 1.5 |
| gru4rec | 38 | 1.8 |

F2C costs about 2× per epoch (it runs a second, backward scan) and needs more epochs, so about 2.8× the training time in total. Serving cost is unchanged, because only the student is deployed.

### E2.4 Streaming vs window evaluation

| Arm | Window NDCG@10 (last 50 items) | Stream NDCG@10 (full history, one step at a time) | Change |
|---|---|---|---|
| mamba4rec | 0.0419 | 0.0419 | +0.0% |
| f2c | 0.0442 | 0.0441 | −0.0% |
| t9_other_user_future | 0.0412 | 0.0412 | +0.0% |
| t8_label_smoothing | 0.0427 | 0.0427 | +0.0% |
| fdist | 0.0416 | 0.0416 | +0.0% |

Only 144 of 22,363 Beauty users have more than 50 items, so the full history barely differs from the window. Streaming was not run for SASRec and GRU4Rec, which have no `step()` method.

### E2.5 Interpretation

1. **F2C helps, and the gain is reliable.** The gain is +5.3% NDCG@10, p = 1.7e-5 after Holm correction, and consistent across all three seeds and on validation too. F2C also has the smallest seed spread of the Mamba arms (sd 0.0006 vs 0.0014).
2. **The real future is what helps.** The T9 teacher reads another user's future, and it does slightly *worse* than the baseline (−1.7%). So the gain is not generic regularisation from having a second head.
3. **It is more than soft labels.** T8 label smoothing gets +1.9% (not significant). F2C gets almost three times that.
4. **The FDistRec-style alignment does nothing here** (−0.7%, n.s.). Distilling *scores* from a teacher that has seen the future works better than aligning hidden states to future states.
5. **Against the plan's criterion, the result is a "no".** 5.3% < 6.7%. The bar is high because Mamba4Rec's own seed-to-seed variance is high (CV 3.3%). Report this honestly: significant, but below the pre-registered bar. More seeds would tighten the CV estimate.
6. **SASRec** has the best HR@10 (0.0806) but a lower NDCG@10 and MRR. It gets the true item into the top 10 more often, but ranks it lower within the top 10.
7. **GRU4Rec** is far behind (−18.8%), as expected.

### E2.6 Open caveats

- ~~**Compute-matched control (T10) is missing.**~~ Resolved in E3: longer training does not help Mamba4Rec.
- **One dataset only, short sequences.** Beauty is small and short. ML-1M (long sequences) is needed both for generality and for a meaningful streaming test.
- **Absolute numbers vs papers (Gate G1) not yet checked.** The pure-PyTorch scan has not been compared against the `mamba-ssm` kernels.
- **Teacher overfitting** (from E1) is not investigated yet. The T4 ablations (KD weight, temperature) and T6 (gate) may help.

---

## E3. T10 compute-matched baseline (2026-11-09)

**Question.** F2C trains for more epochs than Mamba4Rec (best epoch 39 vs 23). Does Mamba4Rec close the gap if it is simply allowed to train longer?

**Command.**

```bash
python scripts/run_experiments.py --dataset beauty --suite main   # only the new arm t10_compute_matched ran; the rest were skipped as finished
python scripts/analyze.py --dataset beauty --suite main
```

**Arm.** `t10_compute_matched` = Mamba4Rec with `train.patience=20` (early stopping waits 20 epochs instead of 10). Same seeds 2026, 2027, 2028.

**Source.** `runs/beauty/main/t10_compute_matched/seed*/`

### E3.1 Per-seed numbers

| Seed | Epochs run (T10 / Mamba4Rec) | Best epoch | Best valid NDCG@10 | Best valid NDCG@10 *after* the best epoch | Test NDCG@10 | Train min |
|---|---|---|---|---|---|---|
| 2026 | 39 / 29 | 19 | 0.0552 | 0.0549 | 0.0435 | 7.6 |
| 2027 | 43 / 33 | 23 | 0.0531 | 0.0528 | 0.0411 | 8.4 |
| 2028 | 47 / 37 | 27 | 0.0540 | 0.0536 | 0.0412 | 9.4 |

On every seed, the 20 extra epochs never beat the epoch Mamba4Rec had already stopped at. So T10 keeps the **same best checkpoint**, and its test ranks are **bit-for-bit identical** to Mamba4Rec's (training is seeded and deterministic). Validation NDCG@10 goes down after the best epoch (e.g. 0.0552 → 0.0533 on seed 2026), which means it is overfitting.

### E3.2 Test results (from `summary.md`, now with 7 arms in the Holm family)

| Arm | NDCG@10 | Gain vs Mamba4Rec | p (Holm, 7 arms) | Best epoch | Train min |
|---|---|---|---|---|---|
| f2c | 0.0442 ± 0.0006 | +5.3% | 2.03e-05 | 39 | 19.3 |
| mamba4rec | 0.0419 ± 0.0014 | — | — | 23 | 6.9 |
| t10_compute_matched | 0.0419 ± 0.0014 | +0.0% | 1 | 23 | 8.5 |

**Direct paired test, F2C vs T10** (22,363 users, single test): 0.04415 vs 0.04193, **+5.3%, p = 3.4e-6**.

With T10 added there are 7 comparisons, so the Holm p-values in E2.1 shift slightly. The 7-arm values are: f2c 2.03e-05, t8 0.0756, fdist 0.65, t9 0.282, sasrec 0.0849, gru4rec 2.52e-25. No conclusion changes. `summary.md` / `summary.json` now hold the 7-arm values.

### E3.3 Interpretation

1. **Longer training does not explain F2C's gain.** Mamba4Rec given 20 more epochs ends up exactly where it was. Its validation score peaks early and then falls.
2. **F2C is not "Mamba4Rec trained longer".** F2C keeps improving until epoch 31–46 while Mamba4Rec peaks at 19–27, which fits the idea that distillation acts as a regulariser: it delays overfitting instead of just using more compute.
3. **Cost.** T10 cost about 1.6 extra minutes per run for nothing. F2C's extra training cost (about 2.8×) buys a real +5.3%.

### E3.4 Open caveats

- T10 matches **epochs**, not exact FLOPs. F2C does about 2× the work per epoch (the backward scan). Matching FLOPs would mean even more Mamba4Rec epochs, but since validation only falls after the best epoch, that would not help either.
- In `analyze.py`, the "Meets" column is meaningless for T10: it is a control, not a method. The F2C-vs-T10 test above was run separately; `analyze.py` only compares arms against the baseline.

---

## E4. Beauty ablation suite (2026-11-10)

**Question.** Which parts of F2C matter? Each arm changes one setting of the default F2C (shared backward weights, no student CE, τ = 1, KD weight 1.0, gate percentile default, gate fusion, KL loss).

**Command.**

    python scripts/run_experiments.py --dataset beauty --suite ablations
    python scripts/analyze.py --dataset beauty --suite ablations

The `f2c` runs were copied from `runs/beauty/main/f2c/` (identical config and seeds), so only the 7 new arms were trained: 21 runs, all finished without errors.

**Source.** `runs/beauty/ablations/` (`summary.md`, `summary.json`, `run_log.txt`)

### E4.1 Result (test, mean ± sd over seeds 2026–2028, 22,363 users)

Baseline here is **F2C**, not Mamba4Rec. Holm correction over 7 comparisons. The script's success bar for this suite is gain ≥ 2.7% (2 × F2C's seed CV of 1.3%) and Holm p < 0.05.

| Arm | Change | HR@10 | NDCG@10 | Δ vs F2C | Holm p | Δ vs Mamba4Rec (0.0419) | Best epoch | Train min |
|---|---|---|---|---|---|---|---|---|
| **f2c** | — (default) | 0.0712 ± 0.0015 | **0.0442 ± 0.0006** | — | — | +5.3% | 39 | 19.3 |
| t3_student_ce | student also gets CE loss (1.0) | 0.0720 ± 0.0005 | 0.0440 ± 0.0004 | −0.4% | 0.708 | +5.0% | 26 | 13.9 |
| t6_gate | gate_percentile = 0.9 | 0.0702 ± 0.0016 | 0.0432 ± 0.0009 | −2.1% | 0.0171 | +3.1% | 44 | 20.3 |
| t2_separate_backward | backward scan has its own weights | 0.0671 ± 0.0011 | 0.0425 ± 0.0004 | −3.7% | 0.00159 | +1.4% | 22 | 11.9 |
| t4_tau2 | temperature 2 | 0.0695 ± 0.0012 | 0.0425 ± 0.0006 | −3.7% | 5.4e-06 | +1.4% | 35 | 16.8 |
| t4_kd0.5 | KD weight 0.5 | 0.0685 ± 0.0007 | 0.0423 ± 0.0002 | −4.2% | 4.5e-06 | +1.0% | 33 | 16.1 |
| t7_sum_fusion | add the two directions, no gate | 0.0657 ± 0.0008 | 0.0388 ± 0.0005 | −12.2% | 1.7e-21 | −7.4% | 16 | 9.8 |
| kd_cosine | cosine loss instead of KL | 0.0578 ± 0.0017 | 0.0337 ± 0.0007 | −23.8% | 2.0e-66 | −19.6% | 24 | 11.6 |

Δ vs Mamba4Rec is computed from the E2 mean (0.0419); no new test was run against Mamba4Rec. Streaming and window evaluation agree for every arm (change ≤ 0.1%), as in E2.

### E4.2 Interpretation

1. **The default F2C is the best setting we have.** No arm beats it. Six of seven are significantly worse; the seventh (t3) ties.
2. **Gate fusion is essential.** Simply adding the forward and backward scans (t7) loses 12% and ends up below Mamba4Rec. The gate is what lets the teacher use the future without drowning the past.
3. **KL is the right distillation loss.** Cosine matching (kd_cosine) is the worst arm (−24%). Matching the full probability distribution over items matters; matching only its direction does not.
4. **Sharing backward weights helps** (t2 −3.7%), and it also keeps the teacher smaller. Separate weights likely let the teacher overfit faster (best epoch 22 vs 39).
5. **τ = 1 and KD weight 1.0 are already well chosen.** Softer targets (τ = 2) or weaker copying (0.5) both lose about 4%.
6. **Student CE is optional.** Adding it changes nothing measurable (p = 0.71) but makes training about 28% faster (13.9 vs 19.3 min, best epoch 26 vs 39). Worth keeping in mind as a cheaper variant.
7. **For the 6.7% bar vs Mamba4Rec:** the ablations do not close the gap. Tuning these knobs will not get there; a bigger change is needed (more seeds, a longer-sequence dataset such as ML-1M, or a stronger teacher).

### E4.3 Open caveats

- Each arm changes one setting at a time, so interactions (for example student CE with τ = 2) are not tested.
- t6 tests a single other gate percentile (0.9); the gate curve is not swept.
- Only 3 seeds and one short-sequence dataset, as in E2.

---

## E5. Beauty main suite with 5 seeds (2026-11-10)

**Question.** Does the F2C gain hold when every main-suite arm gets 2 more seeds (2029, 2030)? Does a more precise baseline seed CV move the success bar?

**Command.**
    python scripts/run_experiments.py --dataset beauty --suite main --seeds 2029 2030 --stream
    python scripts/analyze.py --dataset beauty --suite main

**Source.** runs/beauty/main/ (summary.md now covers 5 seeds; the 3-seed numbers are kept in E2).

**Result.** Baseline `mamba4rec`. Bar: gain ≥ 4.8% (max of 2% and 2 × baseline CV 2.4%) and Holm p < 0.05. Users: 22,363.

| Arm | Seeds | HR@10 | NDCG@10 | MRR@10 | NDCG@20 | Gain vs baseline | p (Holm) | Meets | Train min |
|---|---|---|---|---|---|---|---|---|---|
| f2c | 5 | 0.0709 ± 0.0012 | 0.0439 ± 0.0007 | 0.0357 ± 0.0006 | 0.0498 ± 0.0005 | +4.9% | 2.67e-06 | yes | 18.3 |
| t8_label_smoothing | 5 | 0.0686 ± 0.0013 | 0.0421 ± 0.0012 | 0.0341 ± 0.0014 | 0.0483 ± 0.0013 | +0.7% | 0.771 | no | 6.6 |
| t9_other_user_future | 5 | 0.0678 ± 0.0018 | 0.0419 ± 0.0011 | 0.0340 ± 0.0009 | 0.0483 ± 0.0011 | +0.1% | 1 | no | 12.9 |
| mamba4rec | 5 | 0.0680 ± 0.0013 | 0.0419 ± 0.0010 | 0.0339 ± 0.0009 | 0.0480 ± 0.0012 | — | — | — | 6.9 |
| t10_compute_matched | 5 | 0.0680 ± 0.0013 | 0.0419 ± 0.0010 | 0.0339 ± 0.0009 | 0.0480 ± 0.0012 | +0.0% | 1 | no | 8.6 |
| fdist | 5 | 0.0674 ± 0.0013 | 0.0415 ± 0.0006 | 0.0336 ± 0.0008 | 0.0478 ± 0.0010 | −0.9% | 0.477 | no | 6.8 |
| sasrec | 5 | 0.0808 ± 0.0013 | 0.0407 ± 0.0006 | 0.0284 ± 0.0005 | 0.0490 ± 0.0006 | −2.7% | 0.0884 | no | 1.6 |
| gru4rec | 5 | 0.0607 ± 0.0016 | 0.0342 ± 0.0008 | 0.0263 ± 0.0007 | 0.0410 ± 0.0011 | −18.2% | 4.95e-27 | no | 1.8 |

Streaming evaluation (full history, one step at a time) gives the same NDCG@10 as window evaluation for every arm (change ≤ 0.0%).

**Change from 3 seeds (E2) to 5 seeds.**

| | 3 seeds | 5 seeds |
|---|---|---|
| Baseline seed CV | 3.3% | 2.4% |
| Success bar | 6.7% | 4.8% |
| F2C gain | +5.3% | +4.9% |
| F2C Holm p | 2.0e-05 | 2.7e-06 |
| Meets bar | no | yes |

**Interpretation.**
1. F2C now meets the success criterion. Its gain shrank a little (5.3% → 4.9%), but the bar dropped more (6.7% → 4.8%), because with 5 seeds the baseline turned out less noisy than 3 seeds suggested.
2. The pass is narrow: 4.9% against a 4.8% bar. Report it as a pass on the pre-set rule, and give the margin openly.
3. The p-value got stronger (2.7e-6), so the gain is not luck from user sampling.
4. The controls still explain nothing. Label smoothing (+0.7%), another user's future (+0.1%) and more training epochs (+0.0%) give no real gain. So the gain comes from the user's own future, used through distillation.
5. F2C costs about 2.7× the training time of Mamba4Rec (18.3 vs 6.9 min). Inference cost is the same, since only the causal student is deployed.

**Open caveats.**
- The bar depends on the seed count. With 3 seeds F2C failed, with 5 it passes. A reader could say this is choosing seeds until it passes. Answer: the rule (≥ max(2%, 2×CV)) and the plan to add seeds were not changed, and every seed run is reported.
- T10 is still identical to Mamba4Rec on all 5 seeds (see E3).
- Ablations (E4) stay at 3 seeds.
- Only Beauty; ML-1M is parked.

## Template for the next experiment

```markdown
## E<n>. <name> (<date>)

**Question.** What this experiment tests.

**Command.**
    python scripts/... 

**Source.** runs/<dataset>/<suite>/

**Result.** Table copied from summary.md.

**Interpretation.** 2–5 numbered points.

**Open caveats.** What this does not settle.
```

Remember to also update the summary table at the top.
