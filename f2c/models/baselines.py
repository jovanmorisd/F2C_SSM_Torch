"""Non-SSM baselines, trained exactly like Mamba4Rec (all-position CE over all items, same data,
same evaluation): SASRec (Transformer) and GRU4Rec (RNN). Settings follow RecBole's defaults
[Proposed until tuned]: SASRec 2 layers, 2 heads, inner size 4d, GELU, post-norm;
GRU4Rec 1 GRU layer with a dense projection back to the embedding size.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NextItemModel(nn.Module):
    """Shared scoring / loss / prediction. Subclasses define item_embedding and encode()."""

    label_smoothing = 0.0

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def score(self, h):
        return h @ self.item_embedding.weight.T

    def calculate_loss(self, batch: dict) -> dict:
        h = self.encode(batch["items"])
        mask = batch["targets"] > 0
        loss = F.cross_entropy(self.score(h[mask]), batch["targets"][mask], label_smoothing=self.label_smoothing)
        return {"loss": loss, "ce_student": loss.detach()}

    def predict(self, items, lengths):
        h = self.encode(items)
        return self.score(h[torch.arange(h.size(0), device=h.device), lengths - 1])


class SASRec(NextItemModel):
    def __init__(self, n_items: int, max_len: int, d_model: int = 64, n_layers: int = 2, n_heads: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.item_embedding = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, layer_norm_eps=1e-12)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.apply(self._init_weights)

    def encode(self, items):
        L = items.size(1)
        pos = torch.arange(L, device=items.device)
        h = self.dropout(self.LayerNorm(self.item_embedding(items) + self.position_embedding(pos)))
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=items.device), diagonal=1)
        return self.encoder(h, mask=causal)          # right padding + causal mask: no leakage


class GRU4Rec(NextItemModel):
    def __init__(self, n_items: int, d_model: int = 64, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.item_embedding = nn.Embedding(n_items + 1, d_model, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(d_model, hidden, batch_first=True)
        self.dense = nn.Linear(hidden, d_model)
        self.apply(self._init_weights)

    def encode(self, items):
        out, _ = self.gru(self.dropout(self.item_embedding(items)))
        return self.dense(out)
