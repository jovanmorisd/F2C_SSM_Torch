from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from f2c.config import load_config
from f2c.data import EvalDataset, TrainDataset, make_splits, split_loo, split_temporal
from f2c.preprocess import build_sequences, k_core


def test_k_core_reaches_fixpoint():
    # item c has 1 interaction -> removed; then user 3 drops to 1 interaction -> removed.
    df = pd.DataFrame({"user": [1, 1, 2, 2, 3, 3], "item": ["a", "b", "a", "b", "a", "c"], "ts": range(6)})
    out = k_core(df, 2)
    assert set(out["user"]) == {1, 2} and set(out["item"]) == {"a", "b"}


def test_sort_is_stable_on_timestamp_ties():
    df = pd.DataFrame({"user": ["u"] * 3, "item": ["x", "y", "z"], "ts": [5, 5, 1]})
    seq = build_sequences(df)
    ids = {raw: i + 1 for i, raw in enumerate(seq["item_ids"])}
    assert list(seq["items"]) == [ids["z"], ids["x"], ids["y"]]   # z first (earlier), x before y (file order)
    assert seq["items"].min() >= 1                                # 0 is reserved for padding


def test_loo_split_and_train_window():
    seqs = [np.array([1, 2, 3, 4, 5]), np.array([6, 7, 8])]
    sp = split_loo(seqs, n_items=8)
    assert list(sp.train[0]) == [1, 2, 3] and sp.valid.targets[0] == 4 and sp.test.targets[0] == 5
    assert list(sp.test.histories[0]) == [1, 2, 3, 4]

    ds = TrainDataset(sp.train, max_len=4)
    b = ds[0]
    assert b["lengths"] == 2
    assert b["items"].tolist() == [1, 2, 0, 0] and b["targets"].tolist() == [2, 3, 0, 0]


def test_train_window_keeps_last_items():
    ds = TrainDataset([np.arange(1, 11)], max_len=4)
    b = ds[0]
    assert b["items"].tolist() == [6, 7, 8, 9] and b["targets"].tolist() == [7, 8, 9, 10]


def test_eval_dataset_truncates_from_the_left():
    sp = split_loo([np.arange(1, 11)], n_items=10)
    b = EvalDataset(sp.test, max_len=3)[0]
    assert b["items"].tolist() == [7, 8, 9] and b["targets"] == 10 and b["lengths"] == 3


def test_temporal_split_respects_cutoffs():
    seqs = [np.array([1, 2, 3, 4]), np.array([5, 6])]
    times = [np.array([1, 2, 8, 9]), np.array([1, 2])]
    sp = split_temporal(seqs, times, n_items=6, quantiles=(0.5, 0.9))
    tv, tt = sp.info["t_valid"], sp.info["t_test"]
    for s, t, tr in zip(seqs, times, sp.train):
        assert all(t[: len(tr)] < tv)
    assert all(len(h) > 0 for h in sp.test.histories)
    assert tv < tt


processed = Path(__file__).resolve().parent.parent / "data" / "processed"


@pytest.mark.parametrize("ds,users", [("ml-1m", 6040), ("beauty", 22363)])
def test_real_loo_split(ds, users):
    if not (processed / f"{ds}.npz").exists():
        pytest.skip("processed data not built")
    sp = make_splits(load_config(ds))
    assert len(sp.test.targets) == users
    assert sp.test.targets.min() >= 1 and sp.test.targets.max() <= sp.n_items
