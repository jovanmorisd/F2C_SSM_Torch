# D2 Execution Plan: F2C-SSM (Future-to-Causal Distillation for SSM Sequential Recommenders)

**Jovan Moris D (CS23B2058), IIITDM Kancheepuram · Advisor: Dr. B. Sivaselvan**

**Version 1.0 · 6 November 2026**

> **What this document is.** The working plan for D2, written after the TA meeting of November 2026 in which F2C-SSM was chosen as the main direction. The method itself (architecture, loss, leakage argument, full ablation list) is already specified in `SSM_Recommender_Research_Report.md` §5. This plan does not repeat it. It fixes the scope, the timeline, the decision gates, the compute budget and the exact novelty claim.
>
> Tags follow the earlier reports: **[Verified]** = checked in the source; **[Estimate]** = my estimate, to be replaced by measured numbers; **[Proposed]** = our design choice.

---

## Contents

1. Decision and why
2. What exactly is new (and what is not)
3. Research questions
4. Scope: what is in, what is cut
5. Timeline (26 weeks, Nov 2026 – May 2027)
6. Decision gates
7. Compute budget
8. Success criteria
9. Risks and fallbacks
10. Literature we must cite
11. Changes to the existing documents
12. Questions for Dr. Sivaselvan

---

## 1. Decision and why

**Decision.** D2 = **F2C-SSM**: during training, one Mamba model has a *teacher view* (forward scan over the past, late-fused with a backward scan over the future) and a *student view* (the ordinary causal scan). The student learns to imitate the teacher. Only the student is deployed, so serving cost is identical to Mamba4Rec.

**Why this direction (agreed with the TA).**
- **No one has done it on an SSM.** Future-aware training exists for Transformers, RNNs, MLPs and convolutions (DualRec, Oracle4Rec, PSD, FDistRec). Our searches found no paper or repository doing it for a selective SSM (Mamba / Mamba-2). Last checked 5 November 2026 **[Verified absence in the searches run]**.
- **Strong prior evidence that the principle works.** Four independent groups report gains of roughly +3% to +18% from future-aware training on non-SSM backbones (audit §7.2) **[Verified, within each paper]**.
- **The deployment story is clean.** The student is a plain causal Mamba with constant-time, constant-memory updates per interaction.

**What was set aside.** I1 (the train-window vs. stream-serving gap) is no longer the main line. It stays as the **fallback** if Gate G2 fails (Section 6), and its cheap check (E6) is still run in Phase 1 because the streaming evaluation of F2C needs the same code.

---

## 2. What exactly is new (and what is not)

This wording goes into the proposal and the paper. A reviewer will check it against PSD and FDistRec.

**We do not claim:**
- future-aware distillation as an idea (GRec 2020, DualRec 2022, Oracle4Rec 2025, FDistRec 2026, PSD 2026);
- a shared-weight, two-view teacher/student (PSD);
- multi-horizon future-state alignment, decay weighting or a stop-gradient teacher (FDistRec);
- carrying state across chunks as a fix for long histories (Buitrago Ruiz & Gu 2025, "state passing").

**We claim, if the results support it:**
1. **The first future-aware distillation for selective-SSM sequential recommenders**, using a late-fusion forward/backward-scan teacher that gives leakage-free teacher predictions for *every* position in one linear-time pass (report §5.4). We found no recommendation paper stating this design **[Verified absence in the papers read]**.
2. **The first per-interaction streaming evaluation of a distilled recommender**: do the gains survive when the student is served with a carried state over the user's whole history, rather than on the training window?
3. **The first controlled comparison of teacher-information designs on one backbone**: future-aware (ours, PSD-style) vs. future-state alignment (FDistRec-style objective) vs. history-only bidirectional vs. none, under full ranking, 5 seeds and paired tests.

**Why this is more than "PSD with the backbone swapped."** Claims 1 and 2 only make sense for a recurrent-state model: Transformers do not have a constant-size per-user state, and PSD does no streaming evaluation. Claim 3 does not exist for any backbone.

---

## 3. Research questions

Taken from the hypotheses in report §5.2, reduced to what the 6-month FYP track can answer.

| ID | Question | Core or stretch | Answered by |
|---|---|---|---|
| RQ1 (H1) | Does F2C improve a causal Mamba4Rec trained identically with cross-entropy alone? | **Core** | M1 vs. M2 |
| RQ2 | Is the gain real knowledge transfer, or just regularisation / extra compute? | **Core** | Controls M3 (label smoothing, shuffled future, compute-matched) |
| RQ3 (H3) | Which teacher information transfers best into an SSM student? | **Core** | M4 arms |
| RQ4 (H4) | Do the gains survive per-interaction streaming over the full history? | **Core** | M6 |
| RQ5 (H2) | Does the F2C student match a bidirectional SSM (SIGMA) at constant-time serving? | Stretch | SIGMA baseline + equivalence test |
| RQ6 (H5) | Are gains largest for short-history users? | Stretch | Per-length buckets, free from saved ranks |

---

## 4. Scope: what is in, what is cut

The full research report plans a 12-month programme of about 355–770 GPU-hours, most of it for the D1 experiments (E1–E6, 150–350 GPU-h). That does not fit the FYP. This plan uses the report's **compressed track** (report §6.1) and focuses it on F2C.

| Item | Status in this plan |
|---|---|
| D1-A literature audit | **Kept** as the related-work and motivation chapter. Already done (v1.2) |
| D1-B calibration re-runs (Mamba4Rec, SASRec-CE on ML-1M) | **Kept**, Phase 1. Proves our pipeline is trustworthy |
| E6 (streaming fidelity of Mamba4Rec) | **Kept**, Phase 1. Its code is reused for M6 |
| E5 (latency, state memory) | **Kept**, small, inside M6. Untrained weights are enough |
| Full D1 experiments E1–E4 across 7+ models and 4 datasets | **Cut** for the FYP. Possible in the fellowship year |
| Datasets | **Core:** Amazon Beauty (short histories) and ML-1M (long histories). **Stretch:** KuaiRand, Video Games |
| Baselines | **Core:** Mamba4Rec-CE (same training regime), SASRec-CE, GRU4Rec. **Stretch:** SIGMA, PSD on SASRec, DualRec |
| Ablations | **Core:** T2 (shared vs. separate backward weights), T3 (student CE on/off), T8–T10 controls. **Stretch:** T4–T7, T11, T12 |
| Splits | **Core:** leave-one-out (comparable with published numbers) + one temporal-split check on one dataset (M7) |

---

## 5. Timeline (26 weeks, 9 Nov 2026 – 9 May 2027)

Assumes the FYP ends around April–May 2027. **Confirm the deadline**; if it is earlier, Phase 4 is dropped first. Leave a buffer around end-semester exams.

| Phase | Weeks | Dates | Main tasks | Deliverable | GPU-h [Estimate] |
|---|---|---|---|---|---|
| **0. Set-up** | 1–2 | 9 – 22 Nov | Kaggle T4 environment (pinned stack, report §6.4); Mamba4Rec one epoch on Beauty; check RecBole works with the stack; CPU unit-test setup with a pure-PyTorch Mamba (mambapy) | Environment notebook; measured epoch times | 5–10 |
| **1. Pipeline + calibration** | 3–6 | 23 Nov – 20 Dec | One preprocessing pipeline (5-core; LOO + temporal); full-ranking evaluator that saves per-user ranks; calibration re-runs of Mamba4Rec and SASRec-CE on ML-1M; **E6** streaming check | Repository; calibration table | 20–40 |
| **2. F2C implementation** | 7–10 | 21 Dec – 17 Jan | Backward scan + late fusion + KD loss; "no future" boundary vector; leakage unit tests; FDistRec-style alignment arm; **teacher-vs-student pilot** on Beauty and ML-1M | Tested F2C code; Gate G2 result | 15–25 |
| **3. Main experiments** | 11–18 | 18 Jan – 14 Mar | M1–M3 (tuning ~12 trials, then 5 seeds), M4 teacher-information arms, M6 streaming + latency, M7 temporal split | Main results tables; Gate G3 result | 80–150 |
| **4. Ablations + stretch** | 19–22 | 15 Mar – 11 Apr | Core ablations T2, T3; then stretch items in priority order: SIGMA baseline → PSD on SASRec → a third dataset | Ablation tables | 30–60 |
| **5. Writing** | 23–26 | 12 Apr – 9 May | FYP report; paper draft; code release; fellowship report | Report, paper draft, public code | ≈ 5 |

**arXiv scoop check** every two weeks throughout (queries: "Mamba sequential recommendation distillation", "state space model recommendation future-aware", "bidirectional teacher causal student Mamba"). Claude Code can run these.

**Preprint.** Post to arXiv as soon as M1–M3 are complete on both core datasets (target: mid-March 2027). This is the main defence against being scooped.

### Implementation notes for Phase 2 [Proposed]

- **Reversing padded sequences.** The backward scan must start from each user's *real* last item, not from padding. Reverse only the valid part of each sequence (or use right-aligned padding and flip consistently), and unit-test it.
- **Boundary.** The last position has no future. Use a learned "no future" vector for $b_{N+1}$ (report §5.3).
- **Leakage tests first.** Changing $i_t$ must not change the teacher's prediction at $t$; changing $i_{t+1}$ must not change the student's prediction at $t$ (report §5.4). No result counts until both pass.
- **Develop on CPU, run on Kaggle.** mamba-ssm needs Linux + NVIDIA. Use mambapy on the laptop for tiny synthetic tests.

---

## 6. Decision gates

Each gate is checked before spending the next phase's compute.

| Gate | When | Pass condition [Proposed] | If it fails |
|---|---|---|---|
| **G1. Pipeline is trustworthy** | End of Phase 1 (20 Dec) | Our Mamba4Rec and SASRec-CE on ML-1M land within the published spread (audit §3.3), or the gap is explained | Fix the pipeline before anything else. A documented, unexplained gap is itself a D1 finding |
| **G2. There is something to distil** | End of Phase 2 (17 Jan) | (a) Both leakage tests pass. (b) The teacher view beats the CE-only Mamba4Rec on validation NDCG@10 by a clear margin (proposed: ≥ 10% relative, well outside seed spread) on both datasets. (c) The teacher is not suspiciously close to perfect (a sign of leakage) | **Switch to I1** (stream-serving gap). Phase 1's E6 result and pipeline carry over, so little is lost |
| **G3. F2C works** | End of Phase 3 (14 Mar) | The success criteria in Section 8 | Use the failure table in report §5.11. If the controls match F2C, reframe as "cheap regularisation for SSMs". Otherwise write up a negative result with the controls, which is still a valid FYP outcome |

---

## 7. Compute budget

| Phase | T4 GPU-h [Estimate] | Weeks of Kaggle quota at ~30 h/week |
|---|---|---|
| 0. Set-up | 5–10 | < 1 |
| 1. Pipeline + calibration + E6 | 20–40 | 1–1.5 |
| 2. F2C implementation + pilot | 15–25 | ≈ 1 |
| 3. Main experiments (M1–M4, M6, M7) | 80–150 | 3–5 |
| 4. Ablations + stretch | 30–60 | 1–2 |
| 5. Final runs | ≈ 5 | — |
| **Total** | **≈ 155–290** | **≈ 6–10 of the 26 weeks** |

- **Basis.** Mamba4Rec reports 56 s/epoch on ML-1M on an A5000 **[Verified]**; a T4 is assumed 2–3× slower; an F2C run costs about 2–3× a Mamba4Rec run (two scans) **[Estimate]**. Phase 0 replaces these with measured numbers.
- **Correction.** An earlier rough figure (6 November) of 55–75 GPU-h was too low: the audit's minimum F2C experiment set alone (M1–M7) is 80–150 GPU-h (audit §8.2). The table above is the corrected figure.
- **Headroom.** The plan uses well under half of the quota, which leaves room for reruns, a failed gate, or stretch items.

---

## 8. Success criteria (fixed before the experiments)

Adapted from report §5.12 to the two core datasets.

**F2C improves quality.** Against Mamba4Rec-CE (same all-position training regime, same tuning budget), on **both** core datasets under leave-one-out:
- NDCG@10 relative gain ≥ max(2%, 2 × seed-to-seed coefficient of variation);
- Holm-corrected paired test over users, p < 0.05;
- the same direction under the temporal split (M7).

**The gain is real transfer.** F2C beats the label-smoothing and shuffled-future controls, and a compute-matched CE baseline, by the same criterion on at least one core dataset.

**Serving cost is unchanged.** The F2C student's per-update latency and per-user state equal Mamba4Rec's within 5%, and latency does not grow with history length.

**Gains survive streaming (RQ4).** Reported either way. A gain that disappears in streaming mode is a finding, not a failure, and links directly to Buitrago Ruiz & Gu (2025).

**Expectation management.** FDistRec's gain was smallest on ML-1M (+3.2% HR@5, sampled metrics) **[Verified]**, and our protocol (full ranking, 5 seeds) is stricter than any of the prior papers. Beauty is the more likely place to see an effect (audit §7.5).

---

## 9. Risks and fallbacks

| Risk | Likelihood [Estimate] | Impact | Mitigation |
|---|---|---|---|
| Someone publishes "PSD on Mamba" first | Medium–High | High | Fortnightly arXiv checks; early preprint; claims 2 and 3 (streaming evaluation, teacher-information comparison) still stand even if a plain port appears |
| Teacher is not much stronger than the student (G2 fails) | Medium | High | Switch to I1, reusing Phase 1 |
| Gain is only regularisation | Medium | Medium | Controls M3 are pre-registered; reframe honestly |
| Gain within seed noise on ML-1M | Medium–High | Medium | Beauty is the primary place to look; report per-length buckets |
| mamba-ssm / Triton install fails on Kaggle | Medium | High | Phase 0 checks first; pinned stack; pure-PyTorch fallback for small models |
| GPU quota runs out | Low–Medium | High | Budget is under half the quota; ask about an IIITDM lab GPU early |
| Deadline earlier than May | Unknown | High | Drop Phase 4 first; Phases 0–3 alone give a complete FYP |

---

## 10. Literature we must cite

Missing any of these would make the novelty claim look careless.

| Paper | Why it must be cited |
|---|---|
| PSD — Tang et al., arXiv 2607.27055 (2026) | Closest design: shared-weight future-aware self-distillation (Transformers only) |
| FDistRec — Wang et al., ESWA 298 (2026) 129809 | Future-state alignment; our M4 arm uses its objective |
| DualRec — Zhang et al., CIKM 2022 | Future encoder + distillation, incl. GRU4Rec backbone |
| Oracle4Rec — Xia et al., WSDM 2025 | Two-phase future-aware training |
| GRec — Yuan et al., WWW 2020 | Earliest past + future gap-filling |
| DiSAM4Rec — Liu et al., JIIS 2026 | Self-distillation on Mamba, but without future information |
| Buitrago Ruiz & Gu, arXiv 2507.02782 (2025) | Recurrent models fail beyond training length; relevant to RQ4 |
| Shi et al., arXiv 2609.06219 (CIKM 2026) | Long-vs-short view gap in serving, without per-user state |
| Mamba4Rec, SIGMA, SSD4Rec, TiM4Rec | Backbones and bidirectional SSM baselines |

---

## 11. Changes to the existing documents

| Document | Change needed |
|---|---|
| `SSM_Recommender_Research_Report.md` (Draft v0.1) | Already recommends F2C-SSM (§4.7). Update §6 to point to this plan's 6-month timeline, and add FDistRec and Buitrago Ruiz & Gu to §4.1 and the references |
| `D1A_Literature_Audit.md` (v1.2) | §10 recommends I1 as the main line. Add a short v1.3 note that D2 = F2C-SSM after the TA meeting, with I1 as fallback; add Buitrago Ruiz & Gu |
| `D1A_Literature_Audit.pdf` / `.docx` | Still v1.0; regenerate from the .md before sending to the supervisor |

---

## 12. Questions for Dr. Sivaselvan

1. **Deadline.** When is the final FYP submission? This decides whether Phase 4 is kept.
2. **D1 scope.** Is it acceptable that D1 is the literature audit plus calibration re-runs, with the full D1 experiments moved to the fellowship year?
3. **Compute.** Is an IIITDM lab GPU available as a backup to Kaggle?
4. **Negative result.** If F2C passes G2 but fails G3, is a well-controlled negative result acceptable for the FYP?
5. **Venue.** Which venue should the paper target? This sets the writing deadline.
