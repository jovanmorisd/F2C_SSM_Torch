"""Streaming evaluation of a finished run.

  python scripts/stream_eval.py --run-dir runs/beauty/main/f2c/seed2026
  python scripts/stream_eval.py --run-dir runs/ml-1m/main/f2c/seed2026 --latency

Writes stream_results.json in the run folder: test metrics with the last-max_len window (standard)
and with the full history streamed one interaction at a time, plus (optionally) latency per update.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f2c.data import EvalDataset, make_splits  # noqa: E402
from f2c.models import build_model  # noqa: E402
from f2c.stream_eval import latency_profile, streaming_eval  # noqa: E402
from f2c.trainer import evaluate, pick_device  # noqa: E402


def run(run_dir: Path, latency: bool = False) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())
    device = pick_device(cfg["train"].get("device", "auto"))
    splits = make_splits(cfg)
    model = build_model(cfg, splits.n_items).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    if not hasattr(model, "step"):
        raise SystemExit(f"{cfg['model']['name']} has no step(); it cannot be streamed")
    ks = tuple(cfg["eval"]["ks"])
    loader = torch.utils.data.DataLoader(EvalDataset(splits.test, cfg["data"]["max_len"]), batch_size=1024)
    window, _, _ = evaluate(model, loader, splits.test, device, ks, False)
    stream, _ = streaming_eval(model, splits.test, device, ks)
    lens = [len(h) for h in splits.test.histories]
    res = {"window": window, "stream": stream,
           "users_longer_than_max_len": int(sum(n > cfg["data"]["max_len"] for n in lens)),
           "n_users": len(lens), "max_len": cfg["data"]["max_len"]}
    if latency:
        res["latency"] = latency_profile(model, splits.n_items, device)
    (run_dir / "stream_results.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    res = run(Path(args.run_dir), args.latency)
    for k in ("HR@10", "NDCG@10"):
        print(f"{k}: window {res['window'][k]:.4f} | stream {res['stream'][k]:.4f}")
    print(f"users with history > max_len: {res['users_longer_than_max_len']} / {res['n_users']}")
    if "latency" in res:
        print(f"state per user: {res['latency']['state_bytes_per_user']} bytes")
        for r in res["latency"]["rows"]:
            print(f"N={r['history_len']:5d}: step {r['step_ms_median']:.2f} ms | re-encode {r['reencode_ms_median']:.2f} ms")


if __name__ == "__main__":
    main()
