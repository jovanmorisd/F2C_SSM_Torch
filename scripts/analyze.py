"""Summarise a suite: mean +- sd over seeds, gains vs the baseline arm, paired tests over users.

  python scripts/analyze.py --dataset beauty --suite main

Statistics (plan §8 / report §2.6):
- per-user NDCG@10 from the saved test ranks, averaged over seeds for each arm;
- paired t-test over users, arm vs baseline; Holm-Bonferroni correction across arms;
- success criterion: relative NDCG@10 gain >= max(2%, 2 x baseline seed-to-seed CV) AND Holm p < 0.05.
Writes runs/<dataset>/<suite>/summary.md and summary.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
METRICS = ["HR@10", "NDCG@10", "MRR@10", "HR@20", "NDCG@20"]


def ndcg_at(ranks, k=10):
    ranks = np.asarray(ranks, dtype=float)
    return (ranks <= k) / np.log2(ranks + 1)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def load_arm(arm_dir: Path) -> list[dict]:
    runs = []
    for seed_dir in sorted(arm_dir.glob("seed*")):
        if not (seed_dir / "results.json").exists():
            continue
        r = json.loads((seed_dir / "results.json").read_text())
        log = [json.loads(l) for l in (seed_dir / "log.jsonl").read_text().splitlines() if l.strip()]
        r["train_minutes"] = sum(row["seconds"] for row in log) / 60
        r["ranks"] = np.load(seed_dir / "test_ranks.npy")
        r["users"] = np.load(seed_dir / "test_users.npy")
        sp = seed_dir / "stream_results.json"
        r["stream"] = json.loads(sp.read_text()) if sp.exists() else None
        r["seed"] = seed_dir.name
        runs.append(r)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--suite", default="main")
    args = ap.parse_args()
    suite_cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())["suites"][args.suite]
    base_name = suite_cfg["baseline"]
    suite_dir = ROOT / "runs" / args.dataset / args.suite
    arms = {a: load_arm(suite_dir / a) for a in suite_cfg["arms"] if (suite_dir / a).exists()}
    arms = {a: r for a, r in arms.items() if r}
    if base_name not in arms:
        raise SystemExit(f"baseline '{base_name}' has no finished runs yet")

    users = arms[base_name][0]["users"]
    per_user = {}
    for a, runs in arms.items():
        for r in runs:
            assert np.array_equal(r["users"], users), "test users differ between runs"
        per_user[a] = np.mean([ndcg_at(r["ranks"]) for r in runs], axis=0)

    base_ndcg = np.array([r["test"]["NDCG@10"] for r in arms[base_name]])
    base_cv = base_ndcg.std(ddof=1) / base_ndcg.mean() if len(base_ndcg) > 1 else float("nan")
    threshold = max(0.02, 2 * base_cv) if np.isfinite(base_cv) else 0.02
    pvals = {a: stats.ttest_rel(per_user[a], per_user[base_name]).pvalue for a in arms if a != base_name}
    p_holm = holm(pvals) if pvals else {}

    rows = {}
    for a, runs in arms.items():
        row = {"seeds": len(runs)}
        for m in METRICS:
            v = np.array([r["test"][m] for r in runs])
            row[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        row["valid_NDCG@10"] = float(np.mean([r["valid"]["NDCG@10"] for r in runs]))
        row["best_epoch"] = float(np.mean([r["best_epoch"] for r in runs]))
        row["train_minutes"] = float(np.mean([r["train_minutes"] for r in runs]))
        if a != base_name:
            gain = row["NDCG@10"][0] / base_ndcg.mean() - 1
            row["gain_vs_baseline"] = float(gain)
            row["p_holm"] = float(p_holm[a])
            row["meets_criterion"] = bool(gain >= threshold and p_holm[a] < 0.05)
        streams = [r["stream"] for r in runs if r["stream"]]
        if streams:
            row["stream_NDCG@10"] = float(np.mean([s["stream"]["NDCG@10"] for s in streams]))
            row["window_NDCG@10"] = float(np.mean([s["window"]["NDCG@10"] for s in streams]))
        rows[a] = row

    lines = [f"# {args.dataset} / {args.suite}: test results (mean ± sd over seeds)", "",
             f"Baseline: `{base_name}`. Success threshold: NDCG@10 gain ≥ {threshold:.1%} "
             f"(max of 2% and 2 × baseline CV {base_cv:.1%}) and Holm p < 0.05. Users: {len(users)}.", "",
             "| Arm | Seeds | HR@10 | NDCG@10 | MRR@10 | NDCG@20 | Gain vs baseline | p (Holm) | Meets | Best epoch | Train min |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda t: f"{t[0]:.4f} ± {t[1]:.4f}"
    for a, r in sorted(rows.items(), key=lambda kv: -kv[1]["NDCG@10"][0]):
        gain = f"{r['gain_vs_baseline']:+.1%}" if "gain_vs_baseline" in r else "—"
        p = f"{r['p_holm']:.3g}" if "p_holm" in r else "—"
        meets = ("yes" if r["meets_criterion"] else "no") if "meets_criterion" in r else "—"
        lines.append(f"| {a} | {r['seeds']} | {fmt(r['HR@10'])} | {fmt(r['NDCG@10'])} | {fmt(r['MRR@10'])} | "
                     f"{fmt(r['NDCG@20'])} | {gain} | {p} | {meets} | {r['best_epoch']:.0f} | {r['train_minutes']:.1f} |")
    streamed = {a: r for a, r in rows.items() if "stream_NDCG@10" in r}
    if streamed:
        lines += ["", "## Streaming (full history, one interaction at a time) vs window (last max_len)", "",
                  "| Arm | Window NDCG@10 | Stream NDCG@10 | Change |", "|---|---|---|---|"]
        for a, r in streamed.items():
            lines.append(f"| {a} | {r['window_NDCG@10']:.4f} | {r['stream_NDCG@10']:.4f} | "
                         f"{r['stream_NDCG@10'] / r['window_NDCG@10'] - 1:+.1%} |")
    text = "\n".join(lines) + "\n"
    (suite_dir / "summary.md").write_text(text, encoding="utf-8")
    (suite_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    sys.stdout.reconfigure(encoding="utf-8")         # Windows consoles default to cp1252
    print(text)


if __name__ == "__main__":
    main()
