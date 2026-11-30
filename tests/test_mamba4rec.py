import torch

from f2c.models.mamba4rec import Mamba4Rec


def _model(n_layers=1, dropout=0.0):
    torch.manual_seed(0)
    return Mamba4Rec(n_items=20, d_model=16, n_layers=n_layers, d_state=8, dropout=dropout, backend="torch")


def test_predict_shape_and_padding_independence():
    m = _model().eval()
    items = torch.tensor([[3, 5, 7, 0, 0], [1, 2, 0, 0, 0]])
    lengths = torch.tensor([3, 2])
    s = m.predict(items, lengths)
    assert s.shape == (2, 21)
    junk = items.clone()
    junk[0, 3:] = torch.tensor([9, 11])        # garbage in the padding area
    junk[1, 2:] = torch.tensor([4, 4, 4])
    assert torch.allclose(s, m.predict(junk, lengths), atol=1e-6)   # right padding never leaks in


def test_streaming_steps_match_encode():
    for n_layers in (1, 2):
        m = _model(n_layers).eval()
        items = torch.tensor([[3, 5, 7, 2, 9]])
        h_full = m.encode(items)
        state = m.init_state(1)
        for t in range(items.size(1)):
            h_t, state = m.step(items[:, t], state)
            assert torch.allclose(h_t, h_full[:, t], atol=1e-5)


def test_loss_decreases_on_a_learnable_pattern():
    m = _model(dropout=0.0)
    # every user follows 1 -> 2 -> 3 -> ... so the next item is fully predictable
    seq = torch.arange(1, 9).repeat(16, 1)
    batch = {"items": seq[:, :-1], "targets": seq[:, 1:]}
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    first = None
    for _ in range(60):
        loss = m.calculate_loss(batch)["loss"]
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3 * first


def test_init_matches_reference():
    m = _model()
    dt_bias = m.layers[0].mamba.dt_proj.bias
    assert torch.all(dt_bias == 0)               # reference's apply(_init_weights) zeroes it
    assert abs(m.item_embedding.weight.std().item() - 0.02) < 0.01
