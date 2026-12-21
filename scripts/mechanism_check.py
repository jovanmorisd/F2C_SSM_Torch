"""Is F2C's gain knowledge transfer or just regularisation? And why is F2C lower on validation?

  python scripts/mechanism_check.py --score-valid      # once: per-user validation ranks from best.pt (GPU)
  python scripts/mechanism_check.py                    # analysis only (CPU), prints Markdown tables

Uses runs/<dataset>/main/<arm>/seed*/ (and runs/<dataset>/regcheck/ for F2C+LS when present).
--score-valid writes valid_ranks.npy next to test_ranks.npy; nothing else in the run folders changes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze import ndcg_at  # noqa: E402
from f2c.data import EvalDataset, make_splits  # noqa: E402
from f2c.models import build_model  # noqa: E402
from f2c.trainer import evaluate, pick_device  # noqa: E402

DATASETS = ("beauty", "sports")
ARMS = {"mamba4rec": "main", "t8_label_smoothing": "main", "f2c": "main", "t9_other_user_future": "main",
        "f2c_label_smoothing": "regcheck"}


def seed_dirs(ds, arm):
    return sorted((ROOT / "runs" / ds / ARMS[arm] / arm).glob("seed*/results.json"))


def score_valid(ds):
    for arm in ("mamba4rec", "t8_label_smoothing", "f2c"):
        for res in seed_dirs(ds, arm):
            d = res.parent
            if (d / "valid_ranks.npy").exists():
                continue
            cfg = json.loads((d / "config.json").read_text())
            dev = pick_device(cfg["train"].get("device", "auto"))
            sp = make_splits(cfg)
            model = build_model(cfg, sp.n_items).to(dev)
            model.load_state_dict(torch.load(d / "best.pt", map_location=dev))
            loader = torch.utils.data.DataLoader(EvalDataset(sp.valid, cfg["data"]["max_len"]), batch_size=512)
            m, ranks, users = evaluate(model, loader, sp.valid, dev, (10,), False)
            stored = json.loads(res.read_text())["valid"]["NDCG@10"]
            assert abs(m["NDCG@10"] - stored) < 1e-6, (d, m["NDCG@10"], stored)   # same numbers as training
            np.save(d / "valid_ranks.npy", ranks)
            print(f"{ds}/{arm}/{d.name}: valid NDCG@10 {m['NDCG@10']:.4f}")


def per_user(ds, arm, which="test"):
    """Per-user NDCG@10 averaged over seeds (same order as the split), or None if not run."""
    dirs = [r.parent for r in seed_dirs(ds, arm)]
    if not dirs or not all((d / f"{which}_ranks.npy").exists() for d in dirs):
        return None
    return np.mean([ndcg_at(np.load(d / f"{which}_ranks.npy")) for d in dirs], axis=0), len(dirs)


def seed_values(ds, arm, which="test"):
    return [json.loads(r.read_text())[which]["NDCG@10"] for r in seed_dirs(ds, arm)]


def compare(a, b):
    t, p = stats.ttest_rel(a, b)
    return f"{(a.mean() / b.mean() - 1) * 100:+.1f}% (p = {p:.2g})"


def buckets(ds):
    """Test and valid users split by history length and by target popularity (train counts)."""
    cfg = json.loads((seed_dirs(ds, "mamba4rec")[0].parent / "config.json").read_text())
    sp = make_splits(cfg)
    pop = np.bincount(np.concatenate([s for s in sp.train if len(s)]), minlength=sp.n_items + 1)
    out = {}
    q = np.quantile(pop[sp.test.targets], [1 / 3, 2 / 3])        # same cut-offs for valid and test
    for which, split in (("test", sp.test), ("valid", sp.valid)):
        lens = np.array([len(h) for h in split.histories])
        tp = pop[split.targets]
        out[which] = {
            "history ≤ 4": lens <= 4, "history 5–8": (lens > 4) & (lens <= 8), "history > 8": lens > 8,
            f"rare target (≤ {q[0]:.0f} buys)": tp <= q[0],
            "mid target": (tp > q[0]) & (tp <= q[1]),
            f"popular target (> {q[1]:.0f} buys)": tp > q[1]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-valid", action="store_true")
    args = ap.parse_args()
    if args.score_valid:
        for ds in DATASETS:
            score_valid(ds)
        return

    for ds in DATASETS:
        T = {a: per_user(ds, a) for a in ARMS}
        T = {a: v[0] for a, v in T.items() if v}
        V = {a: v[0] for a in ("mamba4rec", "t8_label_smoothing", "f2c") if (v := per_user(ds, a, "valid"))}
        print(f"\n## {ds}\n")

        print("### 1. Pairwise tests on test NDCG@10 (per-user mean over seeds, paired t-test, no Holm)\n")
        print("| Comparison | Gain (p) | Per-seed gain |\n|---|---|---|")
        pairs = [("f2c", "t9_other_user_future"), ("f2c", "t8_label_smoothing"), ("f2c", "mamba4rec"),
                 ("f2c_label_smoothing", "t8_label_smoothing"), ("f2c_label_smoothing", "f2c"),
                 ("f2c_label_smoothing", "mamba4rec")]
        for a, b in pairs:
            if a in T and b in T:
                ps = [f"{x / y * 100 - 100:+.1f}" for x, y in zip(seed_values(ds, a), seed_values(ds, b))]
                print(f"| {a} vs {b} | {compare(T[a], T[b])} | {', '.join(ps)} |")

        d_f2c, d_ls = T["f2c"] - T["mamba4rec"], T["t8_label_smoothing"] - T["mamba4rec"]
        r = np.corrcoef(d_f2c, d_ls)[0, 1]
        print(f"\nCorrelation of per-user gains over Mamba4Rec, F2C vs label smoothing: r = {r:.2f}")

        B = buckets(ds)
        print("\n### 2. Test NDCG@10 gain over Mamba4Rec by user group\n")
        cols = [a for a in ("t8_label_smoothing", "t9_other_user_future", "f2c", "f2c_label_smoothing") if a in T]
        print("| Group | Users | Mamba4Rec | " + " | ".join(cols) + " |\n|---|---|---|" + "---|" * len(cols))
        for g, m in B["test"].items():
            base = T["mamba4rec"][m].mean()
            print(f"| {g} | {m.sum()} | {base:.4f} | " +
                  " | ".join(f"{(T[a][m].mean() / base - 1) * 100:+.1f}%" for a in cols) + " |")

        if len(V) == 3:
            print("\n### 3. Validation vs test (per-user mean over seeds)\n")
            print("| | Valid | Test |\n|---|---|---|")
            for a, b in (("f2c", "mamba4rec"), ("f2c", "t8_label_smoothing"), ("t8_label_smoothing", "mamba4rec")):
                print(f"| {a} vs {b} | {compare(V[a], V[b])} | {compare(T[a], T[b])} |")
            print("\nF2C gain over Mamba4Rec by group, validation vs test:\n")
            print("| Group | Valid users | Valid gain | Test users | Test gain |\n|---|---|---|---|---|")
            for g in B["test"]:
                mv, mt = B["valid"][g], B["test"][g]
                print(f"| {g} | {mv.sum()} | {(V['f2c'][mv].mean() / V['mamba4rec'][mv].mean() - 1) * 100:+.1f}% | "
                      f"{mt.sum()} | {(T['f2c'][mt].mean() / T['mamba4rec'][mt].mean() - 1) * 100:+.1f}% |")
            # selection bias: valid at the chosen epoch is a max over epochs; compare the neighbourhood mean
            print("\nValid NDCG@10 at best epoch vs mean of best±2 epochs (selection optimism):\n")
            print("| Arm | At best epoch | Mean of best±2 | Optimism |\n|---|---|---|---|")
            for a in ("mamba4rec", "t8_label_smoothing", "f2c"):
                best, near = [], []
                for res in seed_dirs(ds, a):
                    log = [json.loads(l) for l in (res.parent / "log.jsonl").read_text().splitlines() if l.strip()]
                    k = json.loads(res.read_text())["best_epoch"]
                    best.append(log[k - 1]["valid_NDCG@10"])
                    near.append(np.mean([x["valid_NDCG@10"] for x in log if abs(x["epoch"] - k) <= 2]))
                print(f"| {a} | {np.mean(best):.4f} | {np.mean(near):.4f} | {(np.mean(best) / np.mean(near) - 1) * 100:+.1f}% |")


if __name__ == "__main__":
    main()
