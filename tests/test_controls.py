"""Phase D: controls and ablation arms."""
import pytest
import torch

from f2c.config import load_config
from f2c.losses import distillation_kl, kl_per_position
from f2c.models import MODELS, build_model
from f2c.models.f2c import F2CSSM
from f2c.models.fdist import FutureStateAlign
from f2c.models.mamba4rec import Mamba4Rec


def _batch():
    torch.manual_seed(1)
    items = torch.randint(1, 21, (4, 6))
    targets = torch.randint(1, 21, (4, 6))
    lengths = torch.tensor([6, 5, 3, 2])
    for i, n in enumerate(lengths):
        items[i, n:] = 0
        targets[i, n:] = 0
    return {"items": items, "targets": targets, "lengths": lengths}


SMALL = dict(n_items=20, d_model=16, d_state=8, dropout=0.0, backend="torch")


def test_every_model_builds_from_config_and_trains_one_step():
    for name in MODELS:
        cfg = load_config("beauty", [f"model.name={name}", "model.d_model=16", "model.d_state=8",
                                     "model.backend=torch"])
        m = build_model(cfg, n_items=20)
        out = m.calculate_loss(_batch())
        out["loss"].backward()
        assert torch.isfinite(out["loss"]), name


def test_label_smoothing_changes_the_training_loss_only():
    torch.manual_seed(0)
    a = Mamba4Rec(**SMALL)
    torch.manual_seed(0)
    b = Mamba4Rec(**SMALL, label_smoothing=0.1)
    oa, ob = a.calculate_loss(_batch()), b.calculate_loss(_batch())
    assert not torch.isclose(oa["loss"], ob["loss"])
    assert torch.isclose(oa["ce_student"], ob["ce_student"])          # monitored CE is plain CE


def test_f2c_label_smoothing_changes_only_the_teacher_ce():
    torch.manual_seed(0)
    a = F2CSSM(**SMALL)
    torch.manual_seed(0)
    b = F2CSSM(**SMALL, label_smoothing=0.1)
    a.eval(), b.eval()
    la, lb = a.calculate_loss(_batch()), b.calculate_loss(_batch())
    assert torch.allclose(la["kd"], lb["kd"]) and torch.allclose(la["ce_student"], lb["ce_student"])
    assert not torch.allclose(la["ce_teacher"], lb["ce_teacher"])
    cfg = load_config("beauty", ["model.name=f2c", "model.label_smoothing=0.1", "model.d_model=16",
                                 "model.d_state=8", "model.backend=torch"])
    assert build_model(cfg, n_items=20).label_smoothing == 0.1


def test_other_user_teacher_ignores_this_users_future():
    torch.manual_seed(0)
    m = F2CSSM(**SMALL, teacher_future="other_user").eval()
    b = _batch()
    _, h = m.hidden_states(b)
    b2 = {k: v.clone() for k, v in b.items()}
    b2["targets"][0, 2:6] = torch.tensor([17, 18, 19, 20])              # change user 0's future
    b2["items"][0, 3:6] = torch.tensor([17, 18, 19])
    _, h2 = m.hidden_states(b2)
    assert torch.allclose(h[0, :2], h2[0, :2], atol=1e-5)               # user 0's teacher unaffected
    assert not torch.allclose(h[1], h2[1], atol=1e-5)                   # user 1 reads user 0's future


def test_gate_skips_the_hardest_positions():
    torch.manual_seed(0)
    t, s = torch.randn(10, 21), torch.randn(10, 21)
    kl = kl_per_position(t, s)
    gated = distillation_kl(t, s, gate_percentile=0.5)
    assert gated < kl.mean()
    assert torch.isclose(distillation_kl(t, s, gate_percentile=None), kl.mean())


@pytest.mark.parametrize("kd_type", ["kl", "cosine"])
def test_kd_types_train(kd_type):
    torch.manual_seed(0)
    m = F2CSSM(**SMALL, kd_type=kd_type, gate_percentile=0.9 if kd_type == "kl" else None)
    out = m.calculate_loss(_batch())
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and out["kd"] >= 0


def test_fdist_alignment_only_uses_real_positions_and_is_zero_for_identical_states():
    m = FutureStateAlign(**SMALL, horizon=2)
    f = torch.ones(2, 5, 16)
    assert m.alignment_loss(f, torch.tensor([5, 3])).abs() < 1e-6       # identical states -> 0
    f2 = torch.randn(2, 5, 16)
    f3 = f2.clone()
    f3[1, 3:] = torch.randn(2, 16)                                       # change only user 1's padding
    lengths = torch.tensor([5, 3])
    assert torch.isclose(m.alignment_loss(f2, lengths), m.alignment_loss(f3, lengths))
