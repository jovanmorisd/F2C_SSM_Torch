import json

import numpy as np
import pytest
import torch

from f2c.config import load_config
from f2c.trainer import Trainer


def _tiny_dataset(root, n_users=40, n_items=15, seed=0):
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(1, n_items + 1, size=rng.integers(5, 12)) for _ in range(n_users)]
    items = np.concatenate(seqs)
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    (root / "processed").mkdir(parents=True)
    np.savez_compressed(root / "processed" / "beauty.npz", items=items, ts=np.arange(len(items)),
                        offsets=offsets, item_ids=np.arange(n_items).astype(str),
                        user_ids=np.arange(n_users).astype(str))


def _cfg(root, epochs, device="cpu"):
    return load_config("beauty", [f"data.root={root.as_posix()}", "data.max_len=8", "model.d_model=16",
                                  "model.d_state=8", "model.backend=torch", f"train.epochs={epochs}",
                                  "train.batch_size=16", f"train.device={device}", "train.patience=50"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_resume_on_gpu(tmp_path):
    _tiny_dataset(tmp_path / "data")
    run = tmp_path / "run"
    Trainer(_cfg(tmp_path / "data", 1, "cuda"), run).fit()
    res = Trainer(_cfg(tmp_path / "data", 2, "cuda"), run, resume=True).fit()
    assert res["epochs_run"] == 2


def test_train_test_and_resume(tmp_path):
    _tiny_dataset(tmp_path / "data")
    run = tmp_path / "run"
    res = Trainer(_cfg(tmp_path / "data", 2), run).fit()
    assert res["status"] == "finished" and res["epochs_run"] == 2
    for f in ["config.json", "log.jsonl", "last.pt", "best.pt", "results.json", "test_ranks.npy"]:
        assert (run / f).exists(), f
    assert len(np.load(run / "test_ranks.npy")) == 40

    res2 = Trainer(_cfg(tmp_path / "data", 3), run, resume=True).fit()   # continues at epoch 3
    assert res2["epochs_run"] == 3
    lines = (run / "log.jsonl").read_text().strip().splitlines()
    assert [json.loads(l)["epoch"] for l in lines] == [1, 2, 3]
