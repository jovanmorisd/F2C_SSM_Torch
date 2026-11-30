# F2C-SSM

Future-to-Causal distillation for SSM (Mamba) sequential recommenders.
Plan: [docs/D2_F2C_SSM_Plan.pdf](docs/D2_F2C_SSM_Plan.pdf). Method details: `../SSM_Recommender_Research_Report.md` §5.

## Pipeline

```
raw files ──► 1. preprocess ──► 2. data loaders ──► 3. model ──► 4. train ──► 5. evaluate ──► 6. analyse
(data/raw)    5-core, sort by    all-position       Mamba4Rec     CE / F2C      full ranking,    paired tests,
              time, re-index,    training windows,  or F2C-SSM    + KD loss,    per-user ranks,  tables
              LOO / temporal     eval batches                     checkpoints   streaming mode
```

## Layout

| Path | What it does | Phase |
|---|---|---|
| `configs/base.yaml`, `configs/<dataset>.yaml` | All hyper-parameters; dataset files override base | A |
| `f2c/config.py` | Load YAML + command-line overrides | A |
| `f2c/preprocess.py` | Raw → k-core → time-ordered sequences → saved `.npz` + stats | A |
| `f2c/data.py` | LOO / temporal splits; training and evaluation datasets | A |
| `f2c/metrics.py` | Full-ranking ranks, HR/NDCG/MRR@K, history masking | A |
| `f2c/models/mamba.py` | Mamba layer: `mamba-ssm` kernels on GPU, pure-PyTorch scan on CPU, `step()` for streaming | B |
| `f2c/models/mamba4rec.py` | Causal baseline (Mamba4Rec architecture) | B |
| `f2c/trainer.py` | Training loop, early stopping, checkpoint / resume, JSON logs | B |
| `f2c/models/f2c.py` | F2C-SSM: backward scan, late fusion, teacher + student heads | C |
| `f2c/losses.py` | CE, KD (KL with temperature), label smoothing, FDistRec-style cosine | C–D |
| `f2c/stream_eval.py` | Per-interaction streaming evaluation, latency, state memory | E |
| `f2c/models/sasrec.py`, `gru4rec.py` | Extra baselines | F |
| `scripts/preprocess.py` | CLI: build processed datasets | A |
| `scripts/train.py` | CLI: train + evaluate one model | B |
| `tests/` | Unit tests (metrics, data, **leakage**) | all |

Data lives in `data/raw/` (downloaded files) and `data/processed/` (generated). Runs go to `runs/`.

## Phases

| Phase | Builds | Done when |
|---|---|---|
| A. Data | preprocess, data, metrics | Stats match the papers: ML-1M 6,040 / 3,416 / 999,611; Beauty 22,363 / 12,101 / 198,502 |
| B. Baseline | Mamba layer, Mamba4Rec, trainer, train script | Mamba4Rec trains end-to-end on CPU (tiny) and GPU |
| C. F2C | F2C model, KD loss, leakage tests | Leakage tests pass; teacher > student on validation (Gate G2) |
| D. Controls | Label smoothing, shuffled future, FDistRec arm | All arms run from one config switch |
| E. Streaming | Streaming evaluation, latency | Streaming vs. window accuracy reported |
| F. Extras | SASRec, GRU4Rec, run scripts for the college GPU | — |

## Usage

```bash
pip install -r requirements.txt
python scripts/preprocess.py --dataset ml-1m
python scripts/preprocess.py --dataset beauty
python -m pytest tests -q
python scripts/train.py --dataset beauty --run-name m4r_seed2026          # Mamba4Rec baseline
python scripts/train.py --dataset beauty --run-name m4r_seed2026 --resume # continue a stopped run
```

On a GPU, install `mamba-ssm` and `causal-conv1d` for the fast kernels (`model.backend=auto` picks
them up). Without them the pure-PyTorch scan is used. Measured per Beauty epoch (pure-PyTorch scan):
about 100 s on the laptop CPU, about 11 s on the laptop's RTX 3050 (4 GB; PyTorch 2.14.1+cu132).
On ML-1M the 4 GB GPU fits batch 128 (2.0 GB peak), not 256 (3.9 GB).

## Status

| Phase | State |
|---|---|
| A. Data | Done. Both datasets match published statistics |
| B. Baseline | Done. Mamba4Rec trains end-to-end; 19 unit tests pass (causality, step = full sequence, padding, resume) |
| C. F2C | Done. `model.name=f2c`; 51 tests pass incl. 26 leakage tests; ~21 s per Beauty epoch on the RTX 3050. ML-1M needs batch 64 on a 4 GB GPU (128 peaks at 4.3 GB) |

| D. Controls | Done. 58 tests pass. Arms (all one config switch each, see table below) |

| Experiment arm | Command-line switch |
|---|---|
| Baseline (Mamba4Rec, CE) | `model.name=mamba4rec` |
| F2C-SSM (default) | `model.name=f2c` |
| T2 separate backward weights | `model.name=f2c model.f2c.share_backward=false` |
| T3 student CE on | `model.name=f2c model.f2c.student_ce=1.0` |
| T4 KD weight / temperature | `model.f2c.kd_weight=0.5 model.f2c.temperature=2` |
| T6 PSD gate | `model.name=f2c model.f2c.gate_percentile=0.9` |
| T7 fusion | `model.f2c.fusion=sum` (or `mlp`) |
| T8 control: label smoothing | `model.name=mamba4rec model.label_smoothing=0.1` |
| T9 control: another user's future | `model.name=f2c model.f2c.teacher_future=other_user` |
| T10 control: compute-matched CE | `model.name=mamba4rec train.patience=20` (report training time) |
| M4 FDistRec-style future-state alignment | `model.name=fdist` |
| Loss form: summaries instead of scores | `model.name=f2c model.f2c.kd_type=cosine` |

Not implemented yet: EMA teacher (T5), history-only bidirectional teacher (M4), PSD on SASRec (M5).

| E. Streaming | Done. `scripts/stream_eval.py --run-dir <run> [--latency]`: full-history streaming vs window accuracy, ms per update, state bytes |
| F. Extras | Done. SASRec, GRU4Rec; `scripts/run_experiments.py` (suites in `configs/experiments.yaml`, skips finished runs, resumes stopped ones); `scripts/analyze.py` (mean ± sd, paired t-test over users, Holm, success criterion). 65 tests pass |

Full pipeline for one dataset:

```bash
python scripts/preprocess.py --dataset beauty
python scripts/run_experiments.py --dataset beauty --suite main --stream
python scripts/analyze.py --dataset beauty --suite main            # -> runs/beauty/main/summary.md
```

Gate G2 pilot (teacher vs student on held-out users):

```bash
python scripts/train.py --dataset beauty --run-name g2_pilot model.name=f2c data.probe_users=2000
```
