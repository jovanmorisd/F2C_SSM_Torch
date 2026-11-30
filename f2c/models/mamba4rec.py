"""Mamba4Rec (Liu et al., 2024), re-implemented from chengkai-liu/Mamba4Rec (mamba4rec.py).

Kept identical to the reference:
  embedding -> dropout -> LayerNorm(eps 1e-12) -> MambaLayer x n_layers
  MambaLayer: Mamba -> dropout -> LayerNorm (residual only if n_layers > 1) -> FeedForward(4x, GELU)
  init: every Linear/Embedding weight ~ N(0, 0.02), Linear biases 0 (this also resets Mamba's
        internal Linear layers, exactly as the reference's `self.apply(self._init_weights)` does)
  scores: dot product with the item-embedding table (CE over all items)

Differences, on purpose:
  - Training is all-position (a prediction at every position of the window) instead of RecBole's
    one-target-per-prefix samples. Same model, more predictions per sequence.
  - `encode` returns the hidden state at every position; `step` updates one interaction at a time.

This forward stack is also the F2C student.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import build_mamba, init_mamba_state


class FeedForward(nn.Module):
    def __init__(self, d_model: int, inner: int, dropout: float):
        super().__init__()
        self.w_1 = nn.Linear(d_model, inner)
        self.w_2 = nn.Linear(inner, d_model)
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, x):
        h = self.dropout(self.w_2(self.dropout(F.gelu(self.w_1(x)))))
        return self.LayerNorm(h + x)


class MambaLayer(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand, dropout, n_layers, backend):
        super().__init__()
        self.residual = n_layers > 1
        self.mamba = build_mamba(d_model, d_state, d_conv, expand, backend)
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.ffn = FeedForward(d_model, d_model * 4, dropout)

    def _post(self, m_out, x):
        h = self.dropout(m_out)
        h = self.LayerNorm(h + x if self.residual else h)
        return self.ffn(h)

    def forward(self, x):
        return self._post(self.mamba(x), x)

    def step(self, x_t, state):
        out, conv_s, ssm_s = self.mamba.step(x_t, *state)
        return self._post(out, x_t), (conv_s, ssm_s)


class Mamba4Rec(nn.Module):
    def __init__(self, n_items: int, d_model: int = 64, n_layers: int = 1, d_state: int = 32,
                 d_conv: int = 4, expand: int = 2, dropout: float = 0.2, backend: str = "auto",
                 label_smoothing: float = 0.0):
        super().__init__()
        self.n_items = n_items
        self.label_smoothing = label_smoothing     # control T8 (0 = plain Mamba4Rec)
        self.item_embedding = nn.Embedding(n_items + 1, d_model, padding_idx=0)   # 0 = padding
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            MambaLayer(d_model, d_state, d_conv, expand, dropout, n_layers, backend)
            for _ in range(n_layers)])
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    # ------------------------------------------------------------------ core
    def encode(self, items: torch.Tensor) -> torch.Tensor:
        """items [B, L] (right-padded) -> hidden [B, L, d]. Position t depends only on items[:, :t+1]."""
        h = self.LayerNorm(self.dropout(self.item_embedding(items)))
        for layer in self.layers:
            h = layer(h)
        return h

    def score(self, h: torch.Tensor) -> torch.Tensor:
        """hidden [..., d] -> a score for every item id (column 0 = padding) [..., n_items + 1]."""
        return h @ self.item_embedding.weight.T

    # ------------------------------------------------------------------ training / evaluation
    def calculate_loss(self, batch: dict) -> dict:
        """All-position cross-entropy. batch: items [B, L], targets [B, L] (0 = ignore)."""
        h = self.encode(batch["items"])
        mask = batch["targets"] > 0
        logits = self.score(h[mask])                                  # only real positions
        tgt = batch["targets"][mask]
        loss = F.cross_entropy(logits, tgt, label_smoothing=self.label_smoothing)
        ce = loss if not self.label_smoothing else F.cross_entropy(logits.detach(), tgt)
        return {"loss": loss, "ce_student": ce.detach()}

    def predict(self, items: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Scores for the next item after each user's last real position: [B, n_items + 1]."""
        h = self.encode(items)
        last = h[torch.arange(h.size(0), device=h.device), lengths - 1]
        return self.score(last)

    # ------------------------------------------------------------------ streaming
    def init_state(self, batch: int, device=None):
        return [init_mamba_state(layer.mamba, batch, device) for layer in self.layers]

    def step(self, items_t: torch.Tensor, state: list):
        """One new interaction per user: items_t [B]. Returns (hidden [B, d], new state)."""
        h = self.LayerNorm(self.dropout(self.item_embedding(items_t))).unsqueeze(1)
        new_state = []
        for layer, s in zip(self.layers, state):
            h, s = layer.step(h, s)
            new_state.append(s)
        return h.squeeze(1), new_state
