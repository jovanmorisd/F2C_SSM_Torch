"""Phase E: streaming evaluation (experiment M6, E5/E6 protocols).

1. Streaming accuracy. A deployed SSM keeps one state per user and updates it with each new
   interaction, over the user's WHOLE history. Training and the standard evaluation only ever see
   the last max_len items. `streaming_scores` runs `model.step` over the full history (no
   truncation) and scores the next item; comparing it with the window evaluation shows whether
   accuracy survives constant-time serving (hypothesis H4; the I1 question).

2. Cost per interaction. `latency_profile` measures, for history lengths N, (a) one `step`
   update from a stored state and (b) re-encoding the last N items from scratch (what a model
   without a carried state must do). It also reports the state size per user.

Only models with `step` (Mamba4Rec, F2C student, FDistRec arm) can be streamed.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .metrics import metrics_from_ranks, target_ranks


def _merge_state(active, new, old):
    """Keep the old state for users whose history has already ended."""
    a = active.view(-1, 1, 1)
    return [(torch.where(a, n[0], o[0]), torch.where(a, n[1], o[1])) for n, o in zip(new, old)]


@torch.no_grad()
def streaming_scores(model, histories: list, device, batch_size: int = 256) -> torch.Tensor:
    """Scores for the next item after streaming each FULL history one interaction at a time.
    Returns [n_users, n_items + 1] on CPU, in the order of `histories`."""
    model.eval()
    order = np.argsort([len(h) for h in histories])          # similar lengths together = fewer wasted steps
    out = [None] * len(histories)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        hs = [histories[i] for i in idx]
        lens = torch.tensor([len(h) for h in hs], device=device)
        items = torch.zeros(len(hs), int(lens.max()), dtype=torch.long, device=device)
        for r, h in enumerate(hs):
            items[r, :len(h)] = torch.as_tensor(h, device=device)
        state = model.init_state(len(hs), device)
        last = None
        for t in range(items.size(1)):
            h_t, new_state = model.step(items[:, t], state)
            active = t < lens
            state = _merge_state(active, new_state, state)
            last = h_t if last is None else torch.where(active[:, None], h_t, last)
        scores = model.score(last).cpu()
        for r, i in enumerate(idx):
            out[i] = scores[r]
    return torch.stack(out)


@torch.no_grad()
def streaming_eval(model, split, device, ks=(5, 10, 20), batch_size: int = 256) -> tuple[dict, np.ndarray]:
    ranks = []
    for s in range(0, len(split.targets), 1024):
        scores = streaming_scores(model, split.histories[s:s + 1024], device, batch_size)
        ranks.append(target_ranks(scores, torch.as_tensor(split.targets[s:s + 1024])).numpy())
    ranks = np.concatenate(ranks)
    return metrics_from_ranks(ranks, ks), ranks


def _time(fn, repeats: int, device) -> list[float]:
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return times


@torch.no_grad()
def latency_profile(model, n_items: int, device, lengths=(50, 200, 1000, 2000), repeats: int = 50) -> dict:
    """Milliseconds per new interaction for ONE user: carried-state step vs full re-encode."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    state_bytes = sum(t.numel() * t.element_size() for s in model.init_state(1, device) for t in s)
    rows = []
    for n in lengths:
        seq = torch.randint(1, n_items + 1, (1, n), generator=g).to(device)
        state = model.init_state(1, device)
        for t in range(n):                                   # build the state for an N-item history
            _, state = model.step(seq[:, t], state)
        nxt = seq[:, -1]
        step_ms = _time(lambda: model.step(nxt, state), repeats, device)
        enc_ms = _time(lambda: model.encode(seq), max(3, repeats // 10), device)
        rows.append({"history_len": n,
                     "step_ms_median": float(np.median(step_ms)), "step_ms_p95": float(np.percentile(step_ms, 95)),
                     "reencode_ms_median": float(np.median(enc_ms)), "reencode_ms_p95": float(np.percentile(enc_ms, 95))})
    return {"state_bytes_per_user": int(state_bytes), "device": str(device), "rows": rows}
