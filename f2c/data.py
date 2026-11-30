"""Splits and PyTorch datasets.

Padding convention: sequences are RIGHT-padded with item 0, and every batch carries `lengths`.
Real items always start at position 0, so a causal SSM never scans padding before real items
(Mamba's conv bias would turn left-padding into a non-zero state). The backward (teacher) scan in
F2C reverses only the valid part of each sequence, using `lengths`.

Splits
- loo:      per user, last item = test target, second-to-last = validation target, rest = train.
- temporal: two global time cut-offs t_valid < t_test (quantiles of all timestamps).
            train      = interactions before t_valid;
            validation = first interaction in [t_valid, t_test), given everything before it;
            test       = first interaction at/after t_test, given everything before t_test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class EvalSplit:
    users: np.ndarray            # [n] user index
    histories: list              # list of 1-D int arrays (full history, before truncation)
    targets: np.ndarray          # [n] target item


@dataclass
class Splits:
    n_items: int                 # number of real items; ids are 1..n_items
    train: list                  # list of 1-D int arrays, one per user (may be empty)
    valid: EvalSplit
    test: EvalSplit
    info: dict = field(default_factory=dict)


def load_sequences(cfg: dict) -> tuple[list, list, int]:
    path = Path(cfg["data"]["root"]) / "processed" / f"{cfg['dataset']}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run scripts/preprocess.py --dataset {cfg['dataset']}")
    with np.load(path) as z:   # read each array ONCE: z["x"] decompresses the whole array on every access
        items, ts, off, n_items = z["items"], z["ts"], z["offsets"], len(z["item_ids"])
    seqs = np.split(items, off[1:-1])
    times = np.split(ts, off[1:-1])
    limit = cfg["data"].get("limit_users")
    if limit:                                  # smoke tests only; n_items stays the full catalogue
        seqs, times = seqs[:limit], times[:limit]
    return seqs, times, n_items


def split_loo(seqs: list, n_items: int) -> Splits:
    users = np.arange(len(seqs))
    train = [s[:-2] for s in seqs]
    valid = EvalSplit(users, [s[:-2] for s in seqs], np.array([s[-2] for s in seqs]))
    test = EvalSplit(users, [s[:-1] for s in seqs], np.array([s[-1] for s in seqs]))
    return Splits(n_items, train, valid, test, {"split": "loo"})


def split_temporal(seqs: list, times: list, n_items: int, quantiles=(0.8, 0.9)) -> Splits:
    all_ts = np.concatenate(times)
    t_valid, t_test = (int(np.quantile(all_ts, q)) for q in quantiles)
    train, v_u, v_h, v_t, t_u, t_h, t_t = [], [], [], [], [], [], []
    for u, (s, t) in enumerate(zip(seqs, times)):
        n_tr = int(np.searchsorted(t, t_valid, side="left"))     # items with ts < t_valid
        n_te = int(np.searchsorted(t, t_test, side="left"))      # items with ts < t_test
        train.append(s[:n_tr])
        if n_tr > 0 and n_tr < n_te:                              # has history and a validation item
            v_u.append(u); v_h.append(s[:n_tr]); v_t.append(s[n_tr])
        if n_te > 0 and n_te < len(s):                            # has history and a test item
            t_u.append(u); t_h.append(s[:n_te]); t_t.append(s[n_te])
    valid = EvalSplit(np.array(v_u), v_h, np.array(v_t))
    test = EvalSplit(np.array(t_u), t_h, np.array(t_t))
    return Splits(n_items, train, valid, test,
                  {"split": "temporal", "t_valid": t_valid, "t_test": t_test})


def make_splits(cfg: dict) -> Splits:
    seqs, times, n_items = load_sequences(cfg)
    mode = cfg["data"]["split"]
    if mode == "loo":
        return split_loo(seqs, n_items)
    if mode == "temporal":
        return split_temporal(seqs, times, n_items, tuple(cfg["data"]["temporal_quantiles"]))
    raise ValueError(f"Unknown split '{mode}'")


def _right_pad(seq: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.int64)
    out[:len(seq)] = seq
    return out


class TrainDataset(Dataset):
    """All-position training: one window of up to max_len+1 items per user.

    input[t] -> target[t] = the next item.  Positions >= length are padding (target 0 = ignore).
    For F2C, the teacher's "future" at position t is target[t+1:length], all inside the training split.
    """

    def __init__(self, train_seqs: list, max_len: int, crop: str = "last", seed: int = 0):
        self.seqs = [s for s in train_seqs if len(s) >= 2]
        self.max_len = max_len
        self.crop = crop
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, i: int) -> dict:
        s = self.seqs[i]
        w = self.max_len + 1
        if len(s) > w:
            end = len(s) if self.crop == "last" else int(self.rng.integers(w, len(s) + 1))
            s = s[end - w:end]
        inp, tgt = s[:-1], s[1:]
        return {"items": torch.from_numpy(_right_pad(inp, self.max_len)),
                "targets": torch.from_numpy(_right_pad(tgt, self.max_len)),
                "lengths": torch.tensor(len(inp))}


class EvalDataset(Dataset):
    """One sample per evaluated user: the last max_len history items -> the target item."""

    def __init__(self, split: EvalSplit, max_len: int):
        self.split = split
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.split.targets)

    def __getitem__(self, i: int) -> dict:
        h = self.split.histories[i][-self.max_len:]
        return {"items": torch.from_numpy(_right_pad(h, self.max_len)),
                "lengths": torch.tensor(len(h)),
                "targets": torch.tensor(int(self.split.targets[i])),
                "index": torch.tensor(i)}
