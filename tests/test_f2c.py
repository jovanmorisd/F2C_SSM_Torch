import torch

from f2c.losses import distillation_kl
from f2c.models.f2c import F2CSSM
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


def _model(**kw):
    torch.manual_seed(0)
    return F2CSSM(n_items=20, d_model=16, d_state=8, dropout=0.0, backend="torch", **kw)


def test_kd_is_zero_for_identical_logits_and_positive_otherwise():
    z = torch.randn(5, 21)
    assert distillation_kl(z, z).abs() < 1e-6
    assert distillation_kl(z, torch.randn(5, 21)) > 0


def test_kd_gradient_never_reaches_the_teacher_only_parts():
    m = _model(share_backward=False)
    out = m.calculate_loss(_batch())
    m.zero_grad()
    # backward through the distillation term only
    f, h = m.hidden_states(_batch())
    mask = _batch()["targets"] > 0
    distillation_kl(m.score(h[mask]), m.score(f[mask])).backward()
    teacher_only = list(m.fusion.parameters()) + list(m.backward_layers.parameters()) + [m.no_future]
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in teacher_only)
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in m.layers.parameters())
    assert torch.isfinite(out["loss"])


def test_student_is_exactly_a_mamba4rec():
    m = _model()
    base = Mamba4Rec(n_items=20, d_model=16, d_state=8, dropout=0.0, backend="torch")
    missing, unexpected = base.load_state_dict(m.state_dict(), strict=False)
    assert not missing                                   # every Mamba4Rec weight exists in F2C
    m.eval(), base.eval()
    b = _batch()
    assert torch.allclose(m.predict(b["items"], b["lengths"]), base.predict(b["items"], b["lengths"]), atol=1e-6)


def test_training_reduces_teacher_and_student_loss():
    m = _model(student_ce=1.0)
    seq = torch.arange(1, 9).repeat(8, 1)
    b = {"items": seq[:, :-1], "targets": seq[:, 1:], "lengths": torch.full((8,), 7)}
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    first = m.calculate_loss(b)
    for _ in range(60):
        out = m.calculate_loss(b)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    assert out["ce_teacher"] < 0.3 * first["ce_teacher"]
    assert out["ce_student"] < 0.3 * first["ce_student"]
