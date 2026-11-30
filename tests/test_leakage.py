"""Leakage tests (report §5.4). No experiment counts unless these pass.

Window s_0..s_5 = [3, 5, 7, 2, 9, 4]  ->  items = [3, 5, 7, 2, 9], targets = [5, 7, 2, 9, 4], length 5.
Position t predicts s_{t+1} = targets[t] = items[t+1].
"""
import pytest
import torch

from f2c.models.f2c import F2CSSM, reverse_valid

WINDOW = [3, 5, 7, 2, 9, 4]
L = 7                                   # max_len, so 2 padding slots


def _batch(window):
    m = len(window) - 1
    items = torch.zeros(1, L, dtype=torch.long)
    targets = torch.zeros(1, L, dtype=torch.long)
    items[0, :m] = torch.tensor(window[:-1])
    targets[0, :m] = torch.tensor(window[1:])
    return {"items": items, "targets": targets, "lengths": torch.tensor([m])}


def _model(share=True, fusion="gate", n_layers=1):
    torch.manual_seed(0)
    return F2CSSM(n_items=20, d_model=16, n_layers=n_layers, d_state=8, dropout=0.0, backend="torch",
                  share_backward=share, fusion=fusion).eval()


def _logits(m, window):
    f, h = m.hidden_states(_batch(window))
    return m.score(f)[0], m.score(h)[0]          # student, teacher: [L, n_items + 1]


CASES = [(s, fu, n) for s in (True, False) for fu in ("gate", "sum", "mlp") for n in (1, 2)]


@pytest.mark.parametrize("share,fusion,n_layers", CASES)
def test_teacher_never_sees_its_own_target(share, fusion, n_layers):
    m = _model(share, fusion, n_layers)
    _, t0 = _logits(m, WINDOW)
    for t in range(len(WINDOW) - 1):             # position t, target s_{t+1}
        w = list(WINDOW)
        w[t + 1] = 17                            # change only the target item
        _, t1 = _logits(m, w)
        assert torch.allclose(t0[t], t1[t], atol=1e-5), f"teacher at position {t} saw its target"


@pytest.mark.parametrize("share,fusion,n_layers", CASES)
def test_student_never_sees_the_future(share, fusion, n_layers):
    m = _model(share, fusion, n_layers)
    s0, _ = _logits(m, WINDOW)
    for t in range(len(WINDOW) - 1):
        w = list(WINDOW)
        for k in range(t + 1, len(w)):          # change the target and everything after it
            w[k] = 17
        s1, _ = _logits(m, w)
        assert torch.allclose(s0[t], s1[t], atol=1e-5), f"student at position {t} saw the future"


def test_teacher_does_use_the_future():
    m = _model()
    _, t0 = _logits(m, WINDOW)
    w = list(WINDOW)
    w[3] = 17                                    # s_3 is future for position 1 (target s_2)
    _, t1 = _logits(m, w)
    assert not torch.allclose(t0[1], t1[1], atol=1e-4)


def test_padding_never_leaks():
    m = _model()
    b = _batch(WINDOW)
    f, h = m.hidden_states(b)
    b2 = {k: v.clone() for k, v in b.items()}
    b2["items"][0, 5:] = torch.tensor([11, 12])
    b2["targets"][0, 5:] = torch.tensor([13, 14])
    f2, h2 = m.hidden_states(b2)
    assert torch.allclose(f[0, :5], f2[0, :5], atol=1e-5) and torch.allclose(h[0, :5], h2[0, :5], atol=1e-5)


def test_reverse_valid_keeps_padding_in_place_and_is_its_own_inverse():
    x = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]]).unsqueeze(-1)
    lengths = torch.tensor([3, 2])
    r = reverse_valid(x, lengths)
    assert r.squeeze(-1).tolist() == [[3, 2, 1, 0, 0], [5, 4, 0, 0, 0]]
    assert torch.equal(reverse_valid(r, lengths), x)


def test_last_position_uses_no_future_vector():
    m = _model(fusion="sum")
    b = _batch(WINDOW)
    f, h = m.hidden_states(b)
    assert torch.allclose(h[0, 4] - f[0, 4], m.no_future, atol=1e-6)   # sum fusion: h = f + NoFuture
