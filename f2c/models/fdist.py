"""FDistRec-style arm (Wang et al., ESWA 298, 2026) on the Mamba4Rec backbone.

FDistRec aligns the student's state with FUTURE states of a causal teacher (cosine, decaying weights
e^(-λ(k-1)), α = 0.03, λ = 0.01). FDistRec's own model is not reproducible (no code; horizon W and
other settings unreported), so — as planned in the audit (§7.5, points 2 and 5) — we implement its
OBJECTIVE on our backbone: the student state f_t is pulled towards the stop-gradient states
f_{t+1} .. f_{t+W} of the same forward reading. Note those future states have read the target
s_{t+1}; that is FDistRec's design, it only shapes training, and predictions still use f_t alone.

This gives experiment M4 its "future-state alignment" teacher-information arm, next to F2C's
"past + future suffix" teacher and the no-teacher baseline.
"""
from __future__ import annotations

import math

import torch

from ..losses import cosine_alignment, cross_entropy
from .mamba4rec import Mamba4Rec


class FutureStateAlign(Mamba4Rec):
    def __init__(self, *args, horizon: int = 3, align_weight: float = 0.03, decay: float = 0.01, **kw):
        super().__init__(*args, **kw)
        self.horizon, self.align_weight, self.decay = horizon, align_weight, decay

    def alignment_loss(self, f: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, L, _ = f.shape
        pos = torch.arange(L, device=f.device)[None, :]
        total, wsum = f.new_zeros(()), 0.0
        for k in range(1, self.horizon + 1):
            if k >= L:
                break
            valid = (pos[:, : L - k] + k) < lengths[:, None]          # both t and t+k are real items
            if not valid.any():
                continue
            w = math.exp(-self.decay * (k - 1))
            total = total + w * cosine_alignment(f[:, : L - k][valid], f[:, k:][valid])
            wsum += w
        return total / wsum if wsum else total

    def calculate_loss(self, batch: dict) -> dict:
        f = self.encode(batch["items"])
        mask = batch["targets"] > 0
        ce = cross_entropy(self.score(f[mask]), batch["targets"][mask])
        align = self.alignment_loss(f, batch["lengths"])
        return {"loss": ce + self.align_weight * align, "ce_student": ce.detach(), "align": align.detach()}
