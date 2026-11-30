"""Mamba (v1) selective-SSM block.

Two interchangeable back-ends with IDENTICAL parameter names (so checkpoints load into either):
- "cuda":  `mamba_ssm.Mamba` (official fused kernels; Linux + NVIDIA GPU, compute capability >= 7.5).
- "torch": `MambaTorch` below, a pure-PyTorch re-implementation of the same maths. Runs anywhere
           (CPU unit tests, GPUs where mamba-ssm will not install). Slower: the scan is a Python loop.

Both provide `step(x_t, conv_state, ssm_state)` for one-interaction-at-a-time (streaming) updates.

Reference: state-spaces/mamba, mamba_ssm/modules/mamba_simple.py (forward and step).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional fast kernels
    from mamba_ssm import Mamba as _MambaCUDA  # type: ignore
except Exception:  # ImportError, or CUDA libraries missing
    _MambaCUDA = None


class MambaTorch(nn.Module):
    """Pure-PyTorch Mamba block. Input/output: [batch, length, d_model]. Causal."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_min: float = 0.001, dt_max: float = 0.1, dt_init_floor: float = 1e-4):
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Same initialisation as mamba_simple.py (Mamba4Rec later re-initialises the Linear layers).
        dt_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_std, dt_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))          # A = -exp(A_log), shape [d_inner, d_state]
        self.D = nn.Parameter(torch.ones(self.d_inner))  # skip connection

    # ------------------------------------------------------------------ full sequence
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        _, L, _ = h.shape
        x, z = self.in_proj(h).chunk(2, dim=-1)                                   # [B, L, Di] each
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2))       # causal conv
        dt, Bm, Cm = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                                      # [B, L, Di]
        A = -torch.exp(self.A_log.float())                                        # [Di, N]
        y = self._scan(x, delta, A, Bm, Cm)
        y = (y + x * self.D) * F.silu(z)
        return self.out_proj(y)

    @staticmethod
    def _scan(x, delta, A, Bm, Cm):
        """h_t = exp(delta_t A) * h_{t-1} + delta_t B_t x_t ;  y_t = C_t . h_t"""
        B_, L, Di = x.shape
        state = x.new_zeros(B_, Di, A.shape[1])
        ys = []
        for t in range(L):
            d_t = delta[:, t, :, None]                                            # [B, Di, 1]
            state = torch.exp(d_t * A) * state + d_t * Bm[:, t, None, :] * x[:, t, :, None]
            ys.append(torch.einsum("bdn,bn->bd", state, Cm[:, t]))
        return torch.stack(ys, dim=1)

    # ------------------------------------------------------------------ one step (streaming)
    def step(self, h_t: torch.Tensor, conv_state: torch.Tensor, ssm_state: torch.Tensor):
        """h_t: [B, 1, d_model]. Returns (out [B, 1, d_model], conv_state, ssm_state)."""
        x, z = self.in_proj(h_t.squeeze(1)).chunk(2, dim=-1)                      # [B, Di]
        conv_state = torch.cat([conv_state[:, :, 1:], x.unsqueeze(-1)], dim=-1)   # shift in new x
        x = (conv_state * self.conv1d.weight.squeeze(1)).sum(-1) + self.conv1d.bias
        x = F.silu(x)
        dt, Bm, Cm = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())
        ssm_state = torch.exp(delta[..., None] * A) * ssm_state + delta[..., None] * Bm[:, None, :] * x[..., None]
        y = torch.einsum("bdn,bn->bd", ssm_state, Cm) + self.D * x
        y = y * F.silu(z)
        return self.out_proj(y).unsqueeze(1), conv_state, ssm_state


def cuda_available() -> bool:
    return _MambaCUDA is not None and torch.cuda.is_available()


def build_mamba(d_model: int, d_state: int, d_conv: int, expand: int, backend: str = "auto") -> nn.Module:
    """backend: 'auto' (CUDA kernels if usable, else torch), 'cuda', or 'torch'."""
    if backend == "cuda" or (backend == "auto" and cuda_available()):
        if _MambaCUDA is None:
            raise RuntimeError("backend='cuda' requested but mamba_ssm is not installed")
        return _MambaCUDA(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return MambaTorch(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)


def init_mamba_state(m: nn.Module, batch: int, device=None, dtype=torch.float32):
    """Zero (conv_state, ssm_state) for `m.step` — works for both back-ends."""
    device = device or m.out_proj.weight.device
    d_inner = int(m.expand * m.d_model)
    return (torch.zeros(batch, d_inner, m.d_conv, device=device, dtype=dtype),
            torch.zeros(batch, d_inner, m.d_state, device=device, dtype=dtype))
