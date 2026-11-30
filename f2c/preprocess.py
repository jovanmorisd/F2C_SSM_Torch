"""Raw interaction files -> filtered, time-ordered user sequences, saved as one .npz + stats .json.

Steps
1. Load (user, item, timestamp) triples; every interaction counts as implicit feedback.
2. Iterative k-core filtering: drop users and items with < k interactions until nothing changes
   (same result as RecBole's `[k, inf)` interval filters; the k-core is unique).
3. Sort each user's interactions by timestamp. Ties keep the raw-file order (stable sort), which
   matters for Amazon data, whose timestamps have one-day resolution.
4. Re-index: items -> 1..n_items (0 is reserved for padding), users -> 0..n_users-1.
5. Save sequences in CSR form (flat item/timestamp arrays + per-user offsets).
"""
from __future__ import annotations

import ast
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- loaders
def load_ml1m(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z, z.open("ml-1m/ratings.dat") as f:
        df = pd.read_csv(f, sep="::", engine="python", header=None,
                         names=["user", "item", "rating", "ts"], encoding="latin-1")
    return df[["user", "item", "ts"]]


def load_amazon(path: Path) -> pd.DataFrame:
    """McAuley 2014 Amazon review files (one JSON object per line; some files need literal_eval)."""
    users, items, ts = [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                d = ast.literal_eval(line)
            users.append(d["reviewerID"])
            items.append(d["asin"])
            ts.append(int(d["unixReviewTime"]))
    return pd.DataFrame({"user": users, "item": items, "ts": ts})


LOADERS = {"ml1m": load_ml1m, "amazon": load_amazon}


# ---------------------------------------------------------------- processing
def k_core(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Iteratively keep users and items with at least k interactions."""
    while True:
        n = len(df)
        df = df[df.groupby("item")["user"].transform("size") >= k]
        df = df[df.groupby("user")["item"].transform("size") >= k]
        if len(df) == n:
            return df


def build_sequences(df: pd.DataFrame) -> dict:
    """Sort by (user, time, raw order), re-index, and return CSR arrays plus id maps."""
    df = df.copy()
    df["raw_order"] = np.arange(len(df))
    df = df.sort_values(["user", "ts", "raw_order"], kind="mergesort")

    item_ids = np.sort(df["item"].unique())
    user_ids = np.sort(df["user"].unique())
    item_map = {raw: i + 1 for i, raw in enumerate(item_ids)}   # 0 = padding
    user_map = {raw: u for u, raw in enumerate(user_ids)}

    items = df["item"].map(item_map).to_numpy(np.int64)
    ts = df["ts"].to_numpy(np.int64)
    users = df["user"].map(user_map).to_numpy(np.int64)
    counts = np.bincount(users, minlength=len(user_ids))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return {"items": items, "ts": ts, "offsets": offsets,
            "item_ids": item_ids.astype(str), "user_ids": user_ids.astype(str)}


def compute_stats(seq: dict) -> dict:
    lengths = np.diff(seq["offsets"])
    n_users, n_items, n_inter = len(lengths), len(seq["item_ids"]), int(lengths.sum())
    dup = 0
    for u in range(n_users):
        s = seq["items"][seq["offsets"][u]:seq["offsets"][u + 1]]
        dup += len(s) - len(np.unique(s))
    return {
        "users": n_users, "items": n_items, "interactions": n_inter,
        "density": n_inter / (n_users * n_items),
        "seq_len_mean": float(lengths.mean()), "seq_len_median": float(np.median(lengths)),
        "seq_len_min": int(lengths.min()), "seq_len_max": int(lengths.max()),
        "repeat_interactions": int(dup),   # same user-item pair seen again later
        "ts_min": int(seq["ts"].min()), "ts_max": int(seq["ts"].max()),
    }


def check_expected(stats: dict, expected: dict | None) -> list[str]:
    if not expected:
        return []
    return [f"{k}: got {stats[k]}, expected {v}" for k, v in expected.items() if stats[k] != v]


def preprocess(cfg: dict) -> dict:
    """Run the whole pipeline for one dataset config; returns the stats dict."""
    dcfg = cfg["data"]
    root = Path(dcfg["root"])
    raw_path = root / "raw" / dcfg["raw_file"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")
    df = LOADERS[dcfg["format"]](raw_path)
    raw_rows = len(df)
    df = k_core(df, int(dcfg["k_core"]))
    seq = build_sequences(df)
    stats = compute_stats(seq)
    stats["raw_rows"] = raw_rows
    mismatches = check_expected(stats, dcfg.get("expected"))
    stats["matches_published"] = not mismatches
    stats["mismatches"] = mismatches

    out_dir = root / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{cfg['dataset']}.npz", **seq)
    (out_dir / f"{cfg['dataset']}.stats.json").write_text(json.dumps(stats, indent=2))
    return stats
