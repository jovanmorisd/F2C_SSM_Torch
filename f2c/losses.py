"""Loss functions. Logits have shape [P, n_items + 1] for P real (non-padding) positions."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)


def kl_per_position(teacher_logits: torch.Tensor, student_logits: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """tau^2 * KL( softmax(teacher/tau) || softmax(student/tau) ) for each position: [P].
    The teacher side is detached (stop-gradient): this only moves the student."""
    log_p_t = F.log_softmax(teacher_logits.detach() / tau, dim=-1)
    log_p_s = F.log_softmax(student_logits / tau, dim=-1)
    return (tau ** 2) * (log_p_t.exp() * (log_p_t - log_p_s)).sum(-1)


def distillation_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor, tau: float = 1.0,
                    gate_percentile: float | None = None) -> torch.Tensor:
    """Mean KL over positions.

    gate_percentile (PSD's per-batch gate, ablation T6): distil only positions whose KL is at or
    below this percentile of the batch (e.g. 0.9 skips the 10% hardest-to-match positions).
    """
    kl = kl_per_position(teacher_logits, student_logits, tau)
    if gate_percentile is None or gate_percentile >= 1.0:
        return kl.mean()
    keep = kl.detach() <= torch.quantile(kl.detach().float(), gate_percentile)
    return (kl * keep).sum() / keep.sum().clamp(min=1)


def cosine_alignment(student: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean (1 - cos) between student vectors and stop-gradient target vectors: [P, d] -> scalar."""
    return (1 - F.cosine_similarity(student, target.detach(), dim=-1)).mean()
