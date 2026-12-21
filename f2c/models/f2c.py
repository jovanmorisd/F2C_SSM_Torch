"""F2C-SSM: future-to-causal self-distillation on a Mamba4Rec backbone.

One model, two views of the same training window s_0 .. s_m
(batch["items"] = s_0..s_{m-1}, batch["targets"] = s_1..s_m, right-padded, m = lengths):

  student at position t:  f_t           = forward reading of s_0..s_t                -> predicts s_{t+1}
  teacher at position t:  Fuse(f_t, b_t) where b_t = backward reading of s_{t+2}..s_m
                          (b_t = NoFuture when t is the last position)

Neither f_t nor b_t ever reads the target s_{t+1} (checked by tests/test_leakage.py).

The backward reading runs the Mamba stack over the TARGETS array reversed (valid part only, so
padding stays at the end and is never scanned before real items), then un-reverses it.
By default the backward reading reuses the forward Mamba layers (share_backward=True), so the
teacher's only advantage is the extra information, not extra capacity.

Deployment uses only the student: `predict` and `step` are inherited unchanged from Mamba4Rec.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import cosine_alignment, cross_entropy, distillation_kl
from .mamba4rec import Mamba4Rec, MambaLayer


class Fusion(nn.Module):
    """Combine past summary f and future summary b into the teacher's summary."""

    def __init__(self, d_model: int, kind: str = "gate"):
        super().__init__()
        self.kind = kind
        if kind == "gate":
            self.gate = nn.Linear(2 * d_model, d_model)          # g = sigmoid(W[f;b]); g*f + (1-g)*b
        elif kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.norm = nn.LayerNorm(d_model, eps=1e-12)
        elif kind != "sum":
            raise ValueError(f"Unknown fusion '{kind}'")

    def forward(self, f: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.kind == "sum":
            return f + b
        fb = torch.cat([f, b], dim=-1)
        if self.kind == "gate":
            g = torch.sigmoid(self.gate(fb))
            return g * f + (1 - g) * b
        return self.norm(f + self.mlp(fb))


def reverse_valid(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse the first `lengths[i]` positions of each row; padding positions stay where they are.

    x: [B, L, ...]. Applying it twice gives back x.
    """
    B, L = x.shape[:2]
    pos = torch.arange(L, device=x.device).expand(B, L)
    idx = torch.where(pos < lengths[:, None], lengths[:, None] - 1 - pos, pos)
    return x.gather(1, idx.view(B, L, *([1] * (x.dim() - 2))).expand_as(x))


class F2CSSM(Mamba4Rec):
    def __init__(self, n_items: int, d_model: int = 64, n_layers: int = 1, d_state: int = 32,
                 d_conv: int = 4, expand: int = 2, dropout: float = 0.2, backend: str = "auto",
                 share_backward: bool = True, fusion: str = "gate", kd_weight: float = 1.0,
                 temperature: float = 1.0, student_ce: float = 0.0, teacher_ce: float = 1.0,
                 kd_type: str = "kl", gate_percentile: float | None = None, teacher_future: str = "real",
                 label_smoothing: float = 0.0):
        # label_smoothing smooths the teacher CE only (the student learns through the teacher): arm F2C+LS
        super().__init__(n_items, d_model, n_layers, d_state, d_conv, expand, dropout, backend, label_smoothing)
        if kd_type not in ("kl", "cosine") or teacher_future not in ("real", "other_user"):
            raise ValueError(f"bad kd_type '{kd_type}' or teacher_future '{teacher_future}'")
        self.kd_type = kd_type                  # kl: match score distributions; cosine: match summaries
        self.gate_percentile = gate_percentile  # PSD per-batch gate (ablation T6); None = off
        self.teacher_future = teacher_future    # real | other_user (control T9: destroys real future info)
        self.share_backward = share_backward
        self.backward_layers = None if share_backward else nn.ModuleList([
            MambaLayer(d_model, d_state, d_conv, expand, dropout, n_layers, backend) for _ in range(n_layers)])
        self.fusion = Fusion(d_model, fusion)
        self.no_future = nn.Parameter(torch.empty(d_model))
        self.kd_weight, self.tau = kd_weight, temperature
        self.student_ce, self.teacher_ce = student_ce, teacher_ce
        # same initialisation rule as Mamba4Rec for the new parts
        for module in [self.fusion] + ([self.backward_layers] if self.backward_layers is not None else []):
            module.apply(self._init_weights)
        nn.init.normal_(self.no_future, std=0.02)

    # ------------------------------------------------------------------ the two readings
    def _backward_reading(self, targets: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """b_t = summary of s_{t+2}..s_m for every position t: [B, L, d]."""
        layers = self.layers if self.backward_layers is None else self.backward_layers
        h = self.LayerNorm(self.dropout(self.item_embedding(targets)))     # s_1..s_m
        h = reverse_valid(h, lengths)                                       # s_m..s_1, padding last
        for layer in layers:
            h = layer(h)
        r = reverse_valid(h, lengths)               # r_k = summary of targets[k..m-1] = s_{k+1}..s_m
        B, L, d = r.shape
        nxt = torch.cat([r[:, 1:], r.new_zeros(B, 1, d)], dim=1)            # position t <- r_{t+1}
        pos = torch.arange(L, device=r.device)[None, :]
        has_future = (pos + 1 < lengths[:, None]).unsqueeze(-1)
        return torch.where(has_future, nxt, self.no_future.expand(B, L, d))

    def hidden_states(self, batch: dict):
        """Student summaries f and teacher summaries Fuse(f, b), both [B, L, d]."""
        f = self.encode(batch["items"])
        targets, lengths = batch["targets"], batch["lengths"]
        if self.teacher_future == "other_user":
            # Control T9: the teacher reads ANOTHER user's future (neighbour in the shuffled batch).
            # Same architecture, same item statistics, but no information about this user's future.
            targets, lengths = targets.roll(1, dims=0), lengths.roll(1, dims=0)
        b = self._backward_reading(targets, lengths)
        return f, self.fusion(f, b)

    # ------------------------------------------------------------------ training
    def calculate_loss(self, batch: dict) -> dict:
        f, h_t = self.hidden_states(batch)
        mask = batch["targets"] > 0
        tgt = batch["targets"][mask]
        z_s = self.score(f[mask])                       # student scores, every item
        z_t = self.score(h_t[mask])                     # teacher scores, every item
        l_teacher = cross_entropy(z_t, tgt, self.label_smoothing)
        if self.kd_type == "kl":
            l_kd = distillation_kl(z_t, z_s, self.tau, self.gate_percentile)
        else:                                           # loss-form ablation: align summaries, not scores
            l_kd = cosine_alignment(f[mask], h_t[mask])
        l_student = cross_entropy(z_s, tgt)
        loss = self.teacher_ce * l_teacher + self.kd_weight * l_kd
        if self.student_ce:
            loss = loss + self.student_ce * l_student
        return {"loss": loss, "ce_teacher": l_teacher.detach(), "kd": l_kd.detach(),
                "ce_student": l_student.detach()}
