"""Train and evaluate one model.

Examples
  python scripts/train.py --dataset beauty
  python scripts/train.py --dataset ml-1m --run-name m4r_seed1 seed=1 train.lr=0.0005
  python scripts/train.py --dataset ml-1m --run-name m4r_seed1 --resume          # continue a stopped run
  python scripts/train.py --dataset beauty --run-name smoke data.limit_users=500 train.epochs=2 model.backend=torch
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f2c.config import load_config  # noqa: E402
from f2c.trainer import Trainer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-name", default=None, help="folder name under runs/<dataset>/<model>/")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder")
    ap.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    args = ap.parse_args()

    cfg = load_config(args.dataset, args.overrides)
    name = args.run_name or time.strftime("%Y%m%d-%H%M%S") + f"_seed{cfg['seed']}"
    run_dir = ROOT / "runs" / cfg["dataset"] / cfg["model"]["name"] / name
    print(f"Run folder: {run_dir}")
    Trainer(cfg, run_dir, resume=args.resume).fit()


if __name__ == "__main__":
    main()
