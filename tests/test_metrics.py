import math

import numpy as np
import torch

from f2c.metrics import metrics_from_ranks, target_ranks


def test_rank_ignores_padding_column():
    scores = torch.tensor([[100.0, 0.1, 0.9, 0.5]])   # column 0 is padding and must not count
    assert target_ranks(scores, torch.tensor([2])).item() == 1
    assert target_ranks(scores, torch.tensor([1])).item() == 3


def test_history_mask_never_masks_target():
    scores = torch.tensor([[0.0, 0.9, 0.8, 0.1]])
    hist = [np.array([1, 2])]          # item 2 is also the target
    assert target_ranks(scores, torch.tensor([2]), hist).item() == 1   # item 1 masked, target kept


def test_metric_values():
    m = metrics_from_ranks(np.array([1, 3, 20]), ks=(10,))
    assert math.isclose(m["HR@10"], 2 / 3)
    assert math.isclose(m["NDCG@10"], (1 + 1 / math.log2(4)) / 3)
    assert math.isclose(m["MRR@10"], (1 + 1 / 3) / 3)
