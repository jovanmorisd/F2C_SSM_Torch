# F2C-SSM Training Walkthrough: splits, batches, algorithm and a worked example

**Jovan Moris D (CS23B2058), IIITDM Kancheepuram · Advisor: Dr. B. Sivaselvan**

**Version 1.0 · 8 November 2026**

> **What this document is.** A step-by-step explanation of how F2C-SSM is trained: how the data is split, what a batch is, the full training and serving algorithm as pseudocode, and one training step worked out with real numbers for two users. The numbers in Section 5 come from a toy model (2-dimensional embeddings and a simple averaging "reader") so that every value can be checked by hand. The real model is a learned Mamba layer with 64 dimensions; the steps are identical.

---

## 1. Running example

Six items. Id 0 is reserved for padding ("no item here").

| Id | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Item | phone | case | charger | earbuds | cable | power bank |

Two users, with full histories in time order:

| User | Date | Item |
|---|---|---|
| **A** | 3 Jan, 3 Jan, 10 Feb, 2 Mar, 15 May, 10 Jun | phone → case → charger → earbuds → cable → power bank |
| **B** | 20 Jan, 5 Apr, 20 May, 25 May, 12 Jun | case → phone → power bank → charger → cable |

---

## 2. Splitting the data

Every user's history must be divided into three parts: what the model **trains** on, what we use to pick the best epoch (**validation**), and what gives the final score (**test**). The test items must never be seen in training.

### 2.1 Leave-one-out split (LOO)

**Rule.** For every user: the **last** item is the test target, the **second-to-last** is the validation target, everything before is training data.

| User | Train | Validation (history → target) | Test (history → target) |
|---|---|---|---|
| A | phone, case, charger, earbuds | phone, case, charger, earbuds → **cable** | phone, case, charger, earbuds, cable → **power bank** |
| B | case, phone, power bank | case, phone, power bank → **charger** | case, phone, power bank, charger → **cable** |

- **Strength.** Every user is evaluated (ML-1M: 6,040 test users; Beauty: 22,363). It is what Mamba4Rec, SIGMA, TiM4Rec and most papers use, so our numbers can be compared with theirs.
- **Weakness.** It ignores the calendar. User A's test item is from June, but another user's *training* data may come from later dates. The model can learn "what became popular later" from other users, which a real system could not do.

### 2.2 Temporal split

**Rule.** Pick two calendar cut-offs for everybody (we use the dates by which 80% and 90% of all interactions had happened). In this example: **t_valid = 1 May**, **t_test = 1 June**.

- **Train:** every interaction **before 1 May**.
- **Validation:** each user's **first** interaction between 1 May and 1 June; the history is everything before it.
- **Test:** each user's **first** interaction on or after 1 June; the history is everything before 1 June.

| User | Train (before 1 May) | Validation | Test |
|---|---|---|---|
| A | phone, case, charger, earbuds | → **cable** (15 May) | phone … earbuds, cable → **power bank** (10 Jun) |
| B | case, phone | → **power bank** (20 May) | case, phone, power bank, charger → **cable** (12 Jun) |

Note user B's *charger* (25 May): it is never trained on and never a target. It only appears as history at test time.

- **Strength.** Realistic: nothing after the cut-off is used for training, for any user.
- **Weakness.** Users with no activity in the windows are not evaluated. On ML-1M only 1,180 users have a test item (most ratings are from 2000); on Beauty, 5,585.

### 2.3 Which we use

| | LOO | Temporal |
|---|---|---|
| Users evaluated (ML-1M / Beauty) | 6,040 / 22,363 | 1,180 / 5,585 |
| Comparable with published numbers | Yes | No |
| Realistic | Less | More |
| Role in this project | **Main results** | Robustness check (experiment M7), on Beauty |

---

## 3. Batches and batch size

A **batch** is a group of users processed together in one training step. For each user we take one window of up to `max_len + 1` items, shift it by one position to get inputs and targets, and pad on the right with 0.

With `max_len = 4`, the LOO training sequences of users A and B become:

| User | Training sequence | input | targets | length |
|---|---|---|---|---|
| A | phone, case, charger, earbuds | [1, 2, 3, 0] | [2, 3, 4, 0] | 3 |
| B | case, phone, power bank | [2, 1, 0, 0] | [1, 6, 0, 0] | 2 |

Read column by column: after *phone* predict *case*; after *phone, case* predict *charger*; and so on. A target of 0 is padding and is ignored. So this batch of **2 users** gives **5 predictions** (3 for A, 2 for B).

**Batch size used.** Mamba4Rec's configuration uses 2,048, but RecBole makes only **one** prediction per sample (the last position). We make a prediction at **every** position, which multiplies the size of the score table:

| | Score table per batch (users × positions × items) | Memory for one table (float32) |
|---|---|---|
| ML-1M, batch 2,048 | 2,048 × 200 × 3,417 | ≈ 5.6 GB, and F2C needs two (student + teacher) |
| ML-1M, batch 256 | 256 × 200 × 3,417 | ≈ 0.7 GB |
| Beauty, batch 256 | 256 × 50 × 12,102 | ≈ 0.6 GB |

We therefore use **256 users per batch** by default (`configs/base.yaml`). One epoch is then 24 steps on ML-1M (6,040 / 256) and 88 steps on Beauty (22,363 / 256). The batch size can be raised on a GPU with more memory.

---

## 4. The algorithm

### 4.1 Training

```text
ALGORITHM 1: F2C-SSM TRAINING
─────────────────────────────────────────────────────────────────────
INPUT
  D           training sequences, one per user: x = (x_1, ..., x_n)
  E           item embedding table                  (shared)
  FwdMamba    forward Mamba stack                   (shared; this IS the student)
  BwdMamba    backward Mamba stack                  (= FwdMamba by default; separate in ablation T2)
  Fuse        small fusion layer                    (training only)
  NoFuture    learned vector meaning "nothing comes after"
  λ  distillation weight,  τ  temperature,  μ  student-CE weight (0 or 1)

REPEAT for each epoch, until validation NDCG@10 stops improving:
  FOR each batch of user sequences x = (x_1 ... x_n):

    -- Step 1: forward reading (past -> present) ------------------------
    e_1..e_n  <- E[x_1..x_n]                       # look up embeddings
    f_1..f_n  <- FwdMamba(e_1, ..., e_n)           # f_t = summary of x_1..x_t

    -- Step 2: backward reading (future -> present) ---------------------
    r         <- reverse(e_1, ..., e_n)            # real items only, not padding
    b_n..b_1  <- BwdMamba(r)                       # b_t = summary of x_t..x_n
    b_{n+1}   <- NoFuture                          # the last item has no future

    -- Step 3: guesses for every target position t = 2..n --------------
    FOR t = 2 TO n:                                # done in parallel in code
        student_t <- f_{t-1}                       # sees x_1..x_{t-1}   (past only)
        teacher_t <- Fuse(f_{t-1}, b_{t+1})        # sees x_1..x_{t-1} AND x_{t+1}..x_n
                                                   # neither contains x_t -> no cheating
        zS_t <- E . student_t                      # student score for EVERY item
        zT_t <- E . teacher_t                      # teacher score for EVERY item

    -- Step 4: losses ----------------------------------------------------
    L_teacher <- mean_t CrossEntropy( softmax(zT_t), x_t )
    pT_t      <- STOP_GRADIENT( softmax(zT_t / τ) )
    pS_t      <- softmax(zS_t / τ)
    L_distill <- mean_t τ² · KL( pT_t || pS_t )
    L_student <- mean_t CrossEntropy( softmax(zS_t), x_t )      # optional
    L         <- L_teacher + λ · L_distill + μ · L_student

    -- Step 5: update -----------------------------------------------------
    compute gradients of L
    update E, FwdMamba, BwdMamba, Fuse, NoFuture

  evaluate the STUDENT on validation users; keep the best checkpoint

OUTPUT  E and FwdMamba only (BwdMamba, Fuse and NoFuture are discarded)
```

### 4.2 Serving after deployment

```text
ALGORITHM 2: SERVING THE STUDENT
─────────────────────────────────────────────────────────────────────
FOR each user u:
    state_u <- FwdMamba run over u's past items             # once
    store state_u                                           # fixed size per user

WHEN user u interacts with a new item x:
    state_u, out <- FwdMamba.step(state_u, E[x])            # ONE constant-cost update
    scores       <- E . out                                 # score every item
    RETURN the top-K items by score
```

### 4.3 The baseline (Mamba4Rec)

The same as Algorithm 1 with Step 2, the teacher half of Step 3 and the teacher losses removed:

```text
L <- mean_t CrossEntropy( softmax(E . f_{t-1}), x_t )        # student alone, no teacher
```

### 4.4 What each loss trains

| Loss | Updates | Purpose |
|---|---|---|
| L_teacher | E, FwdMamba, BwdMamba, Fuse, NoFuture | Teaches the teacher to fill the gap |
| L_distill | E, FwdMamba (teacher side frozen by STOP_GRADIENT) | Pulls the student towards the teacher, never the reverse |
| L_student (optional) | E, FwdMamba | The student also learns the true item directly |

FwdMamba is trained by both the teacher loss and the distillation loss, so the forward reader learns summaries that are useful to someone who knows the future, while reading only the past.

---

## 5. One training step, worked out

### 5.1 Toy set-up

To keep every number checkable by hand:

- **Embeddings** are 2-dimensional (the real model uses 64):

| Item | phone | case | charger | earbuds | cable | power bank |
|---|---|---|---|---|---|---|
| E | (1.0, 0.0) | (0.9, 0.3) | (0.3, 0.9) | (−0.2, 1.0) | (0.0, 0.8) | (0.5, 0.8) |

- **The "reader"** is the average of the embeddings it has read. A real Mamba layer is a learned, order-aware memory, but plays the same role: it turns a list of items into one summary vector.
- **Fuse(f, b) = f + b** (the "sum" fusion option of ablation T7). **NoFuture = (0, 0)**.
- **λ = 1, τ = 1, μ = 0** (no student cross-entropy).
- **Score of an item** = dot product of its embedding with the summary vector.

The batch is users A and B with `max_len = 4` (Section 3): **5 target positions**.

### 5.2 Steps 1–3: the readings for every position

| User | Target | Past (student reads) | Future (teacher also reads) | f (past) | b (future) | teacher = f + b |
|---|---|---|---|---|---|---|
| A | case | phone | charger, earbuds | (1.00, 0.00) | (0.05, 0.95) | (1.05, 0.95) |
| A | **charger** | phone, case | earbuds | (0.95, 0.15) | (−0.20, 1.00) | (0.75, 1.15) |
| A | earbuds | phone, case, charger | none | (0.73, 0.40) | (0, 0) | (0.73, 0.40) |
| B | phone | case | power bank | (0.90, 0.30) | (0.50, 0.80) | (1.40, 1.10) |
| B | power bank | case, phone | none | (0.95, 0.15) | (0, 0) | (0.95, 0.15) |

Example: for the target *charger*, f = average of phone (1.0, 0.0) and case (0.9, 0.3) = (0.95, 0.15). b = earbuds = (−0.2, 1.0). Neither contains charger.

### 5.3 Scoring every item: position "user A, target charger"

| Item | phone | case | **charger** | earbuds | cable | power bank |
|---|---|---|---|---|---|---|
| Student score zS = E · f | 0.950 | 0.900 | **0.420** | −0.040 | 0.120 | 0.595 |
| Student probability pS | 0.247 | 0.235 | **0.145** | 0.092 | 0.108 | 0.173 |
| Teacher score zT = E · (f + b) | 0.750 | 1.020 | **1.260** | 1.000 | 0.920 | 1.295 |
| Teacher probability pT | 0.122 | 0.160 | **0.204** | 0.157 | 0.145 | 0.211 |

- Example score: charger · f = 0.3 × 0.95 + 0.9 × 0.15 = 0.420.
- Probabilities are the softmax of the scores: pS(charger) = e^0.420 / Σ e^zS = 0.145.
- **Student** ranks charger **4th** (behind phone, case, power bank). **Teacher** ranks it **2nd** (just behind power bank): knowing that *earbuds* come next pulls the guess towards accessories.

**Losses at this position**
- Teacher cross-entropy = −ln pT(charger) = −ln 0.204 = **1.590**.
- Distillation KL(pT ‖ pS) = Σ pT · ln(pT / pS) = **0.091**.

**What the update does here.** With τ = 1, the gradient of the KL loss with respect to the student's scores is simply pS − pT:

| Item | phone | case | charger | earbuds | cable | power bank |
|---|---|---|---|---|---|---|
| pS − pT | +0.125 | +0.075 | **−0.058** | −0.065 | −0.037 | −0.038 |
| Effect on the student's score | down | down | **up** | up | up | up |

Gradient descent moves each score by −(learning rate) × gradient. So the student is told: *score phone and case lower, score charger, earbuds, cable and power bank higher.* That is the teacher's knowledge flowing into the student. The change reaches the student's scores by updating E and FwdMamba.

### 5.4 Step 4: losses for the whole batch

| User | Target | Student rank | Teacher rank | Teacher CE | Distillation KL |
|---|---|---|---|---|---|
| A | case | 2 | 2 | 1.624 | 0.054 |
| A | charger | 4 | 2 | 1.590 | 0.091 |
| A | earbuds | 6 | 6 | 2.117 | 0.000 |
| B | phone | 1 † | 4 | 1.718 | 0.010 |
| B | power bank | 3 | 3 | 1.753 | 0.000 |
| **Mean over 5 positions** | | | | **L_teacher = 1.760** | **L_distill = 0.031** |

† phone and case tie at 0.90; ties are counted in the target's favour.

**Total loss** L = L_teacher + λ · L_distill = 1.760 + 1 × 0.031 ≈ **1.792**.

### 5.5 Step 5: update

The optimiser computes the gradient of 1.792 with respect to every weight (E, FwdMamba, BwdMamba, Fuse, NoFuture) and changes each one slightly. Then the next batch is processed. One epoch is all batches; training stops when the student's validation NDCG@10 stops improving.

### 5.6 What to notice

1. **Positions with no future give no distillation signal** (earbuds, power bank: KL = 0, because here NoFuture = 0 makes teacher = student). In the real model NoFuture is learned, so these positions still contribute a little.
2. **The teacher can be wrong, especially early in training.** For user B, target *phone*, the teacher ranks it 4th while the student ranks it 1st. The teacher loss trains the teacher first; distillation only helps once the teacher is clearly better than the student. That is what Gate G2 checks, and what PSD's per-batch gate (ablation T6) is designed to handle.
3. **Every item is scored at every position.** In the real model this is 12,101 scores per position on Beauty and 3,416 on ML-1M, which is why the batch size matters (Section 3).
4. **No position ever reads its own target.** The leakage unit tests check exactly this.
