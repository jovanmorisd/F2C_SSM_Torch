"""Phase E (streaming) and Phase F (baselines, analysis helpers)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from f2c.models import F2CSSM, GRU4Rec, Mamba4Rec, SASRec
from f2c.stream_eval import latency_profile, streaming_scores

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from analyze import holm  # noqa: E402

SMALL = dict(n_items=20, d_model=16, d_state=8, dropout=0.0, backend="torch")


@pytest.mark.parametrize("cls", [Mamba4Rec, F2CSSM])
def test_streaming_equals_window_prediction_for_short_histories(cls):
    torch.manual_seed(0)
    m = cls(**SMALL).eval()
    hist = [np.array([3, 5, 7]), np.array([1, 2, 3, 4, 5, 6]), np.array([9])]
    L = 8
    items = torch.zeros(3, L, dtype=torch.long)
    for i, h in enumerate(hist):
        items[i, :len(h)] = torch.as_tensor(h)
    lengths = torch.tensor([len(h) for h in hist])
    window = m.predict(items, lengths)
    stream = streaming_scores(m, hist, torch.device("cpu"), batch_size=2)
    assert torch.allclose(window, stream, atol=1e-5)


def test_streaming_uses_history_beyond_the_window():
    torch.manual_seed(0)
    m = Mamba4Rec(**SMALL).eval()
    long_h = np.array([4, 8, 15, 16, 2, 3, 7, 9, 11, 1])
    s_full = streaming_scores(m, [long_h], torch.device("cpu"))
    s_cut = streaming_scores(m, [long_h[-4:]], torch.device("cpu"))
    assert not torch.allclose(s_full, s_cut)               # older items still influence the state


def test_latency_profile_runs():
    torch.manual_seed(0)
    res = latency_profile(Mamba4Rec(**SMALL), 20, torch.device("cpu"), lengths=(5, 10), repeats=3)
    assert res["state_bytes_per_user"] > 0 and len(res["rows"]) == 2


@pytest.mark.parametrize("model", [SASRec(20, max_len=8, d_model=16, dropout=0.0),
                                   GRU4Rec(20, d_model=16, hidden=32, dropout=0.0)])
def test_baselines_are_causal_and_train(model):
    model.eval()
    items = torch.tensor([[3, 5, 7, 2, 9, 0, 0, 0]])
    h = model.encode(items)
    items2 = items.clone()
    items2[0, 3:] = torch.tensor([11, 12, 13, 14, 15])     # change the future and the padding
    h2 = model.encode(items2)
    assert torch.allclose(h[0, :3], h2[0, :3], atol=1e-5)
    model.train()
    out = model.calculate_loss({"items": items, "targets": torch.tensor([[5, 7, 2, 9, 4, 0, 0, 0]]),
                                "lengths": torch.tensor([5])})
    out["loss"].backward()
    assert torch.isfinite(out["loss"])


def test_holm_correction():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)
