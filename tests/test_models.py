"""Test 11: the nets are what their docstrings say.

The sparse RNN is the tanh RNN with its recurrent matrix restricted to the pattern: each unit reads fan_in distinct
units, a step equals the dense formula with that matrix, and the pattern is saved with the weights. Every net of a kind
can be built and stepped, and its declared FLOPs (a step, a readout, a forward pass) are exactly what torch counts; a
net that leaves out part of its kind's protocol cannot be built.
"""
import pytest
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
import models


def test_sparse_step_is_the_dense_formula_on_its_pattern():
    torch.manual_seed(0)
    m = models.make(models.RecurrentNet, name='sparse_rnn', hidden=12, fan_in=3)
    assert all(len(set(r.tolist())) == 3 for r in m.idx)                 # distinct inputs per unit
    W = m.dense()
    assert ((W != 0).sum(1) == 3).all()
    h, x = torch.randn(12), torch.tensor(7)
    want = torch.tanh(m.rec['E'][x] + W @ h + m.rec['b'])
    assert torch.allclose(m.step(h, x), want, atol=1e-14, rtol=0)
    H, X = torch.randn(4, 12), torch.tensor([1, 2, 3, 4])                  # batched the same way
    assert torch.allclose(m.step(H, X), torch.stack([m.step(a, b) for a, b in zip(H, X)]), atol=1e-14, rtol=0)


@pytest.mark.parametrize('n,k', [(4096, 1024), (4096, 64), (50, 49), (7, 7), (3000, 55)])
def test_sparse_pattern_is_distinct_and_finishes_at_any_fan_in(n, k):
    """Each row holds k distinct units, on both sides of the birthday bound k^2 = n (past it the rejection draw would
    never end) and at fan_in = hidden."""
    torch.manual_seed(0)
    idx = models.sparse_rnn.pattern(n, k)
    assert idx.shape == (n, k) and (idx.sort(1).values.diff(1) > 0).all() and idx.min() >= 0 and idx.max() < n


@pytest.mark.parametrize('hidden,fan_in', [(64, 8), (16, 16), (40, 39)])
def test_sparse_self_weight_is_the_diagonal_and_follows_a_loaded_pattern(hidden, fan_in):
    """self_weight() is the diagonal of the dense matrix (0 where a unit does not read itself), from the pattern the
    net was built with and from one loaded with the weights."""
    torch.manual_seed(3)
    m = models.make(models.RecurrentNet, name='sparse_rnn', hidden=hidden, fan_in=fan_in)
    assert torch.equal(m.self_weight(), m.dense().diagonal())
    torch.manual_seed(4)
    other = models.make(models.RecurrentNet, name='sparse_rnn', hidden=hidden, fan_in=fan_in)
    assert fan_in == hidden or not torch.equal(m.idx, other.idx)
    m.load_state_dict(other.state_dict())
    assert torch.equal(m.idx, other.idx) and torch.equal(m.self_weight(), other.dense().diagonal())
    h = torch.randn(3, hidden).tanh()
    assert torch.allclose(m.diag_jacobian(None, h, None), (1 - h * h) * other.dense().diagonal())


def test_sparse_pattern_is_saved_with_the_weights():
    torch.manual_seed(0)
    a = models.make(models.RecurrentNet, name='sparse_rnn', hidden=12, fan_in=3)
    torch.manual_seed(1)
    b = models.make(models.RecurrentNet, name='sparse_rnn', hidden=12, fan_in=3)
    assert not torch.equal(a.idx, b.idx)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.idx, b.idx) and torch.equal(a.dense(), b.dense())


@pytest.mark.parametrize('fan_in', [0, 13])
def test_sparse_fan_in_must_fit(fan_in):
    with pytest.raises(ValueError):
        models.make(models.RecurrentNet, name='sparse_rnn', hidden=12, fan_in=fan_in)


@pytest.mark.parametrize('net', [dict(name='rnn', hidden=5, cell='tanh'), dict(name='rnn', hidden=5, cell='gru'),
                                 dict(name='sparse_rnn', hidden=5, fan_in=2)], ids=lambda n: n.get('cell') or n['name'])
def test_recurrent_nets_step_and_read_out(net):
    m = models.make(models.RecurrentNet, **net)
    h = m.step(m.h0(), torch.tensor(3))
    assert h.shape == (5,) and m.readout(h).shape == (256,)
    assert F.cross_entropy(m.readout(h)[None], torch.tensor([1])).isfinite()


def test_a_net_missing_part_of_its_protocol_cannot_be_built():
    class NoReadout(models.RecurrentNet):
        def h0(self): ...
        def step_with(self, p, h, x): ...
        def step_flops(self): ...
        def readout_flops(self): ...
    with pytest.raises(TypeError, match='readout'):
        NoReadout()


def counted(f):
    with FlopCounterMode(display=False) as fc:
        f()
    return fc.get_total_flops()


@pytest.mark.parametrize('net', [dict(name='rnn', hidden=7, cell='tanh'), dict(name='rnn', hidden=7, cell='gru'),
                                 dict(name='sparse_rnn', hidden=40, fan_in=5)], ids=lambda n: n.get('cell') or n['name'])
def test_recurrent_flops_are_exact(net):
    m = models.make(models.RecurrentNet, **net)
    h = torch.randn(m.n)
    assert m.step_flops() == counted(lambda: m.step(h, torch.tensor(3)))
    assert m.readout_flops() == counted(lambda: m.readout(h))


def test_window_flops_are_exact():
    m = models.make(models.WindowNet, name='gpt', n_layer=2, n_head=2, n_embd=16, context=8)
    from test_costs import CPU_ATTENTION
    with FlopCounterMode(display=False, custom_mapping=CPU_ATTENTION) as fc:
        m(torch.randint(0, 256, (3, 8)))
    assert m.forward_flops(3, 8) == fc.get_total_flops()
