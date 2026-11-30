import torch

from f2c.models.mamba import MambaTorch, init_mamba_state


def _block():
    torch.manual_seed(0)
    return MambaTorch(d_model=16, d_state=8, d_conv=4, expand=2).eval()


def test_shape():
    m = _block()
    assert m(torch.randn(3, 7, 16)).shape == (3, 7, 16)


def test_causal_future_inputs_do_not_change_past_outputs():
    m = _block()
    x = torch.randn(2, 10, 16)
    y = m(x)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(2, 4, 16)          # change positions 6..9
    y2 = m(x2)
    assert torch.allclose(y[:, :6], y2[:, :6], atol=1e-6)
    assert not torch.allclose(y[:, 6:], y2[:, 6:])


def test_step_by_step_equals_full_sequence():
    m = _block()
    x = torch.randn(2, 9, 16)
    full = m(x)
    state = init_mamba_state(m, batch=2)
    outs = []
    for t in range(9):
        o, *state = m.step(x[:, t:t + 1], *state)
        outs.append(o)
    assert torch.allclose(full, torch.cat(outs, dim=1), atol=1e-5)
