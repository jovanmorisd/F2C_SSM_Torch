"""Run a whole experiment suite: every arm x every seed, one after another.

  python scripts/run_experiments.py --dataset beauty --suite main
  python scripts/run_experiments.py --dataset ml-1m --suite main --arms mamba4rec f2c --seeds 2026
  python scripts/run_experiments.py --dataset ml-1m --suite main train.batch_size=64 train.max_hours=11

Runs go to runs/<dataset>/<suite>/<arm>/seed<seed>/. Finished runs (results.json present) are
skipped and stopped runs are resumed, so the same command can simply be re-run after any
interruption (e.g. a Kaggle session ending). Extra key=value overrides apply to every run.
With --stream, streaming evaluation (Phase E) runs after each finished run of a streamable model.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from f2c.config import load_config  # noqa: E402
from f2c.trainer import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--suite", default="main")
    ap.add_argument("--arms", nargs="*", help="subset of arms (default: all)")
    ap.add_argument("--seeds", nargs="*", type=int, help="subset of seeds (default: suite seeds)")
    ap.add_argument("--stream", action="store_true", help="also run streaming evaluation")
    ap.add_argument("overrides", nargs="*", help="key.sub=value applied to every run")
    args = ap.parse_args()

    suite = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())["suites"][args.suite]
    arms = {k: v for k, v in suite["arms"].items() if not args.arms or k in args.arms}
    seeds = args.seeds or suite["seeds"]
    todo = [(seed, arm) for seed in seeds for arm in arms]          # seed-major: early full comparisons
    print(f"{len(todo)} runs: {len(arms)} arms x {len(seeds)} seeds on {args.dataset}")

    for i, (seed, arm) in enumerate(todo, 1):
        run_dir = ROOT / "runs" / args.dataset / args.suite / arm / f"seed{seed}"
        if (run_dir / "results.json").exists():
            print(f"[{i}/{len(todo)}] {arm} seed {seed}: done, skipping")
            continue
        print(f"\n[{i}/{len(todo)}] {arm} seed {seed}")
        cfg = load_config(args.dataset, arms[arm] + [f"seed={seed}"] + args.overrides)
        t0 = time.time()
        res = Trainer(cfg, run_dir, resume=True).fit()
        if res.get("status") != "finished":
            print("Stopped before finishing (time limit). Re-run the same command to resume.")
            return
        res["train_minutes"] = round((time.time() - t0) / 60, 2)
        (run_dir / "results.json").write_text(json.dumps(res, indent=2))
        if args.stream and cfg["model"]["name"] in ("mamba4rec", "f2c", "fdist"):
            import stream_eval  # scripts/stream_eval.py
            stream_eval.run(run_dir)
        gc.collect()
        torch.cuda.empty_cache()
    print("\nSuite complete. Summarise with: python scripts/analyze.py "
          f"--dataset {args.dataset} --suite {args.suite}")


if __name__ == "__main__":
    main()
