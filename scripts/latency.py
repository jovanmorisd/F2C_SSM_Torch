"""Per-update serving latency and state size of finished runs (plan: E5 / M6, "same serving cost").

  python scripts/latency.py --out runs/sports/latency.json runs/sports/main/mamba4rec/seed2026 runs/sports/regcheck/f2c_label_smoothing/seed2026

Unlike `stream_eval.py --latency`, this skips the streaming accuracy pass and leaves stream_results.json alone.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f2c.data import make_splits  # noqa: E402
from f2c.models import build_model  # noqa: E402
from f2c.stream_eval import latency_profile  # noqa: E402
from f2c.trainer import pick_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    out = {}
    for d in map(Path, args.run_dirs):
        cfg = json.loads((d / "config.json").read_text())
        device = pick_device(args.device)
        n_items = make_splits(cfg).n_items
        model = build_model(cfg, n_items).to(device)
        model.load_state_dict(torch.load(d / "best.pt", map_location=device))
        res = latency_profile(model, n_items, device)
        out[str(d)] = res
        print(f"{d}  state {res['state_bytes_per_user']} B")
        for r in res["rows"]:
            print(f"  N={r['history_len']:5d}: step {r['step_ms_median']:.3f} ms (p95 {r['step_ms_p95']:.3f})"
                  f" | re-encode {r['reencode_ms_median']:.3f} ms")
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
