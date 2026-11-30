"""Full-ranking evaluation: every item is a candidate (no sampled negatives).

rank = 1 + number of items scored strictly higher than the target (ties favour the target;
with float scores, exact ties are rare). Per-user ranks are kept so paired significance tests
can be run later without re-evaluating.
"""
from __future__ import annotations

import numpy as np
import torch


def target_ranks(scores: torch.Tensor, targets: torch.Tensor,
                 histories: list | None = None) -> torch.Tensor:
    """scores: [B, n_items+1] (column 0 = padding); targets: [B] item ids (1..n_items).

    histories: optional list of B arrays; those items are masked out (target never masked).
    """
    scores = scores.float().clone()
    scores[:, 0] = float("-inf")
    if histories is not None:
        rows = np.concatenate([np.full(len(h), r) for r, h in enumerate(histories)]) if histories else []
        cols = np.concatenate(histories) if histories else []
        if len(rows):
            rows_t = torch.as_tensor(rows, device=scores.device)
            cols_t = torch.as_tensor(cols, device=scores.device)
            keep = cols_t != targets[rows_t]
            scores[rows_t[keep], cols_t[keep]] = float("-inf")
    tgt = scores.gather(1, targets.view(-1, 1))
    return (scores > tgt).sum(dim=1) + 1


def metrics_from_ranks(ranks: np.ndarray, ks=(5, 10, 20)) -> dict:
    ranks = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in ks:
        hit = ranks <= k
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float((hit / np.log2(ranks + 1)).mean())
        out[f"MRR@{k}"] = float((hit / ranks).mean())
    return out
