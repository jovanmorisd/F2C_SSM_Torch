"""Build a processed dataset.  Usage: python scripts/preprocess.py --dataset ml-1m"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f2c.config import load_config  # noqa: E402
from f2c.preprocess import preprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="config name, e.g. ml-1m or beauty")
    ap.add_argument("overrides", nargs="*", help="key.sub=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.dataset, args.overrides)
    stats = preprocess(cfg)
    print(json.dumps(stats, indent=2))
    if not stats["matches_published"]:
        print("WARNING: statistics differ from the published numbers:", *stats["mismatches"], sep="\n  ")
        sys.exit(1)
    print(f"OK: {args.dataset} matches the published statistics.")


if __name__ == "__main__":
    main()
