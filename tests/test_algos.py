"""Tests 2, 4, 5, 7 for the algorithms.

2  No peeking: changing byte j leaves every prediction of bytes up to j unchanged, while learning (lr > 0).
4  Carried state is right: with lr = 0, any update size gives the same predictions as one pass over the stream.
5  Gradients are right: exact algorithms match the true gradient (autograd through the full history, or finite
   differences); truncated BPTT matches the truncated gradient; UORO's estimate, averaged over every possible draw of
   its random signs, equals the true gradient exactly (unbiased).
7  Training matches an independent plain loop (a nanoGPT-style loop for window backprop, plain TBPTT for the RNN).
"""
import itertools
import pytest
import torch
import torch.nn.functional as F
from conftest import GPT, RNN, GRU, SPARSE, DIAG, PASSES, net_id, settings, build, run_stream, random_bytes
import models
from data import V

SETTINGS = [  # (algorithm, net, its other settings)
    ('window_backprop', GPT, dict(next_n=1)),
    ('window_backprop', GPT, dict(next_n=3)),
    ('window_backprop', GPT, dict(next_n=8)),
    ('window_backprop', GPT, dict(next_n=16, steps=2)),
    ('bptt', RNN, dict(next_n=1, T=1)),
    ('bptt', RNN, dict(next_n=1, T=5)),
    ('bptt', RNN, dict(next_n=4, T=4)),
    ('bptt', GRU, dict(next_n=3, T=7)),
    ('rtrl', RNN, dict(next_n=1)),
    ('rtrl', RNN, dict(next_n=4)),
    ('rtrl', GRU, dict(next_n=2)),
    ('bptt', SPARSE, dict(next_n=3, T=5)),
    ('rtrl', SPARSE, dict(next_n=2)),
    ('uoro', RNN, dict(next_n=1)),
    ('uoro', GRU, dict(next_n=3)),
    ('uoro', SPARSE, dict(next_n=2)),
    ('uoro', RNN, dict(next_n=2, rank=3)),
    ('eprop', RNN, dict(next_n=1)),
    ('eprop', SPARSE, dict(next_n=3)),
    ('eprop', DIAG, dict(next_n=2)),
    ('bptt', DIAG, dict(next_n=1, T=1)),
    ('rtrl', DIAG, dict(next_n=2)),
    ('uoro', DIAG, dict(next_n=1)),
    ('snap2', SPARSE, dict(next_n=1)),
    ('snap2', SPARSE, dict(next_n=3)),
    ('snap2', dict(name='sparse_rnn', hidden=5, fan_in=5), dict(next_n=2)),
    ('bptt', PASSES[0], dict(next_n=2, T=4)),
    ('rtrl', PASSES[1], dict(next_n=2)),
    ('uoro', PASSES[2], dict(next_n=1)),
    ('rtrl', PASSES[3], dict(next_n=3)),
]
ids = [f"{a}-{net_id(net)}-n{kw['next_n']}-T{kw.get('T', '')}{'-k' + str(kw['rank']) if 'rank' in kw else ''}"
       for a, net, kw in SETTINGS]


# ---------------------------------------------------------------- 2. no peeking

@pytest.mark.parametrize('algo,net,kw', SETTINGS, ids=ids)
def test_no_peeking(algo, net, kw):
    s = random_bytes(60, seed=1, vocab=12)
    for j in (5, 17, 33):
        t = s.clone()
        t[j] = (t[j] + 1) % 256
        a, _ = run_stream(build(settings(algo, net, lr=0.05, **kw))[1], s)
        b, _ = run_stream(build(settings(algo, net, lr=0.05, **kw))[1], t)
        # scored target i is byte i + 1: targets 0 .. j-1 (bytes 1 .. j) must not depend on byte j
        assert torch.equal(a[:j], b[:j]), f'prediction of byte <= {j} changed when byte {j} changed'
        assert not torch.equal(a[j:j + 20], b[j:j + 20])                   # and the change is seen afterwards


# ---------------------------------------------------------------- 4. carried state, lr = 0

def reference_rnn(m, s):
    h, out = m.h0(), []
    for x in s[:-1]:
        h = m.step(h, x)
        out.append(m.readout(h))
    return torch.stack(out)


def reference_gpt(m, s, n):
    """The documented semantics of algorithms/window_backprop.py: an update of n < k bytes starting at input position p sees
    s[max(0, p - (k - n)) : p + n]; n >= k runs consecutive windows of k."""
    k, out, p = m.context, [], 0
    while p + n + 1 <= len(s):
        if n < k:
            out.append(m(s[max(0, p - (k - n)):p + n][None])[0, -n:])
        else:
            out.append(m(s[p:p + n].view(n // k, k)).reshape(n, V))
        p += n
    return torch.cat(out)


@pytest.mark.parametrize('algo,net,kw', SETTINGS, ids=ids)
def test_lr0_matches_one_pass(algo, net, kw):
    s = random_bytes(70, seed=2, vocab=20)
    m, a = build(settings(algo, net, lr=0.0, **kw))
    got, _ = run_stream(a, s)
    with torch.no_grad():
        want = reference_gpt(m, s, kw['next_n']) if algo == 'window_backprop' else reference_rnn(m, s)[:len(got)]
    assert torch.allclose(got, want, atol=1e-12, rtol=0)


def test_window_backprop_n1_sees_full_window():
    """With n = 1 every byte is predicted from the last k bytes, exactly as one pass with a sliding window."""
    s = random_bytes(40, seed=3)
    m, a = build(settings('window_backprop', GPT, lr=0.0, next_n=1))
    got, _ = run_stream(a, s)
    k = m.context
    with torch.no_grad():
        want = torch.stack([m(s[max(0, p - k + 1):p + 1][None])[0, -1] for p in range(len(s) - 1)])
    assert torch.allclose(got, want, atol=1e-12, rtol=0)


def test_initial_loss_is_about_8_bits():
    s = random_bytes(500, seed=4)
    for algo, net in [('window_backprop', GPT), ('bptt', RNN), ('rtrl', RNN), ('rtrl', SPARSE), ('uoro', RNN),
                      ('eprop', DIAG), ('snap2', SPARSE), ('bptt', PASSES[0])]:
        logits, y = run_stream(build(settings(algo, net, lr=0.0, next_n=4))[1], s)
        bits = F.cross_entropy(logits, y).item() / torch.log(torch.tensor(2.0)).item()
        assert abs(bits - 8.0) < 0.1, (algo, bits)


# ---------------------------------------------------------------- 5. gradients

def rec_grad(m):
    return torch.cat([m.rec[k].grad.flatten() for k in m.rec])


def true_grad_last(net, s, t, back=None, seed=0):
    """Gradient of loss_t (the prediction after input t) w.r.t. the recurrent weights, by autograd through the history.
    back = None: through all of it; else only through the last `back` steps (the state before them is held fixed)."""
    torch.manual_seed(seed)
    m = models.make(models.RecurrentNet, **net)
    h = m.h0()
    start = 0 if back is None else max(0, t + 1 - back)
    with torch.no_grad():
        for x in s[:start]:
            h = m.step(h, x)
    for x in s[start:t + 1]:
        h = m.step(h, x)
    F.cross_entropy(m.readout(h)[None], s[t + 1:t + 2]).backward()
    return rec_grad(m)


@pytest.mark.parametrize('net', [RNN, GRU, SPARSE, DIAG, *PASSES], ids=net_id)
@pytest.mark.parametrize('algo,kw', [('rtrl', dict(next_n=1)), ('bptt', dict(next_n=1, T=100))], ids=['rtrl', 'bptt-full'])
def test_online_gradient_is_exact_through_full_history(net, algo, kw):
    """With lr = 0 and one byte per update, every update's gradient equals the true gradient of that byte's loss
    through the whole past. Checks RTRL's carried sensitivity across updates."""
    s = random_bytes(12, seed=5, vocab=10)
    m, a = build(settings(algo, net, lr=0.0, **kw))
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
        assert torch.allclose(rec_grad(m), true_grad_last(net, s, t), atol=1e-10, rtol=0), t


@pytest.mark.parametrize('net', [dict(name='rnn', hidden=3, cell='tanh'), dict(name='rnn', hidden=3, cell='gru'),
                                 dict(name='sparse_rnn', hidden=3, fan_in=2), dict(name='diag_rnn', hidden=3),
                                 dict(name='rnn', hidden=3, cell='tanh', passes=2)], ids=net_id)
def test_uoro_is_unbiased(net):
    """lr = 0, one byte per update, three updates: over all 8^3 equally likely sign draws, the mean of UORO's gradient at
    each update equals the true gradient of that byte's loss through the whole past."""
    s = random_bytes(4, seed=11, vocab=10)
    signs = torch.tensor([[1.0 if b == '1' else -1.0 for b in f'{i:03b}'] for i in range(8)])
    total = [0.0] * 3
    for draw in itertools.product(range(8), repeat=3):
        m, a = build(settings('uoro', net, lr=0.0, next_n=1))
        nus = iter(signs[list(draw)])
        a.signs = lambda: next(nus)
        for t in range(3):
            a.predict(s[t:t + 1])
            a.learn(s[t + 1:t + 2])
            total[t] = total[t] + rec_grad(m) / 8 ** 3
    for t in range(3):
        want = true_grad_last(net, s, t)
        assert torch.allclose(total[t], want, atol=1e-10, rtol=0), t
        assert want.abs().max() > 1e-3                                     # and the gradient is not trivially zero


def test_uoro_rank_k_with_equal_draws_is_rank_one():
    """Rank k with the same signs in every row is the rank-one estimate exactly: the k estimates coincide and their
    mean is each of them."""
    s = random_bytes(5, seed=13, vocab=10)
    grads = []
    for rank in (1, 3):
        m, a = build(settings('uoro', RNN, lr=0.0, next_n=1, rank=rank))
        g = torch.Generator().manual_seed(3)
        a.signs = lambda: (torch.randint(0, 2, (RNN['hidden'],), generator=g).float() * 2 - 1).repeat(rank)
        for t in range(4):
            a.predict(s[t:t + 1])
            a.learn(s[t + 1:t + 2])
        grads.append(rec_grad(m))
    assert torch.allclose(grads[0], grads[1], atol=1e-6, rtol=1e-5)


def test_uoro_rank_k_has_less_variance():
    """Same weights, 128 draws of the signs: the rank-4 estimate's mean squared error around the true gradient is well
    under half of rank one's (it should be a quarter)."""
    s = random_bytes(6, seed=14, vocab=10)
    want = true_grad_last(RNN, s, 4)
    err = {}
    for rank in (1, 4):
        sq = 0.0
        for seed in range(128):
            m, a = build(settings('uoro', RNN, lr=0.0, next_n=1, rank=rank))
            a.gen.manual_seed(seed)
            for t in range(5):
                a.predict(s[t:t + 1])
                a.learn(s[t + 1:t + 2])
            sq += (rec_grad(m) - want).pow(2).sum().item() / 128
        err[rank] = sq
    assert err[4] < 0.5 * err[1], err


def decouple(m):
    """Stop the units reading each other: keep only the diagonal of a dense W; zero a sparse W (its pattern rarely
    puts a unit on its own row)."""
    with torch.no_grad():
        if hasattr(m, 'idx'):
            m.rec['W'].zero_()
        else:
            m.rec['W'].mul_(torch.eye(m.n))


def decoupled_grad_last(net, s, t, seed=0):
    """true_grad_last for the decoupled net with the same weights (same seed, same zeroing)."""
    torch.manual_seed(seed)
    m = models.make(models.RecurrentNet, **net)
    decouple(m)
    h = m.h0()
    for x in s[:t + 1]:
        h = m.step(h, x)
    F.cross_entropy(m.readout(h)[None], s[t + 1:t + 2]).backward()
    return rec_grad(m)


@pytest.mark.parametrize('net', [RNN, SPARSE], ids=net_id)
def test_eprop_is_exact_when_units_are_decoupled(net):
    """E-prop drops the credit that flows between units. With no such flow (W diagonal, or zero), its trace is the
    full sensitivity and every update's gradient is the true one through the whole past, with lr = 0."""
    s = random_bytes(10, seed=15, vocab=10)
    m, a = build(settings('eprop', net, lr=0.0, next_n=1))
    decouple(m)
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
        assert torch.allclose(rec_grad(m), decoupled_grad_last(net, s, t), atol=1e-10, rtol=0), t


def reference_eprop(a, y):
    """E-prop as the per-step recursion over all P weights at once (the first implementation here, 2026-12-08): the
    direct terms by one reverse-mode product of ones through the cell, the trace advanced every step, gathers by owner."""
    from torch.func import vjp
    m = a.model
    g = a._readout_backward(y)
    owner = torch.cat([m.owners()[k].flatten() for k in a.names])
    parts = [m.rec[k].detach() for k in a.names]
    ones, grad = torch.ones_like(a.h), torch.zeros_like(a.e)
    for t in range(len(y)):
        prev, x, h = a.prev[t], a.x[t], a.H[t]
        d = vjp(lambda *ps: a._cell_parts(ps, prev, x), *parts)[1](ones)
        with torch.no_grad():
            a.e.mul_(m.diag_jacobian(prev, h, x)[owner]).add_(torch.cat([p.flatten() for p in d]))
            grad.addcmul_(a.e, g[t][owner])
    a._step_with_recurrent_grad(grad)


@pytest.mark.parametrize('net,T', [(RNN, 1), (RNN, 5), (SPARSE, 1), (SPARSE, 7), (SPARSE, 16), (DIAG, 1), (DIAG, 6)],
                         ids=lambda v: net_id(v) if isinstance(v, dict) else f'T{v}')
def test_eprop_window_trace_equals_the_per_step_recursion(net, T):
    """The input table's trace advanced once per update (closed form over the window) and the other weights' in their
    own shapes give the same trace, gradient and weights as the per-step recursion over all weights, update after
    update, with Adam acting on both. Bytes from 3 values, so rows repeat inside a window."""
    s = random_bytes(12 * T + 1, seed=18, vocab=3)
    ma, a = build(settings('eprop', net, lr=1e-2, next_n=T))
    mb, b = build(settings('eprop', net, lr=1e-2, next_n=T))
    pos = 0
    while pos + T + 1 <= len(s):
        x, y = s[pos:pos + T], s[pos + 1:pos + T + 1]
        a.predict(x), b.predict(x)
        a.learn(y), reference_eprop(b, y)
        assert torch.allclose(rec_grad(ma), rec_grad(mb), atol=1e-12, rtol=1e-9), pos
        assert torch.allclose(a.e, b.e, atol=1e-12, rtol=1e-9), pos
        for k in a.names:
            assert torch.allclose(ma.rec[k], mb.rec[k], atol=1e-12, rtol=1e-9), (pos, k)
        pos += T


@pytest.mark.parametrize('net', [RNN, SPARSE, DIAG], ids=net_id)
def test_direct_terms_equal_the_reverse_mode_product(net):
    """A net's closed-form direct terms are what reverse mode gives for a vector of ones through its step: the input
    table's row x, and zero elsewhere in the table."""
    from torch.func import vjp
    torch.manual_seed(19)
    m, a = build(settings('eprop', net, lr=0.0, next_n=1))
    prev, x = torch.randn(m.n).tanh(), torch.tensor(7)
    h = m.step(prev, x)
    want = dict(zip(a.names, vjp(lambda *ps: a._cell_parts(ps, prev, x), *[m.rec[k].detach() for k in a.names])[1](torch.ones_like(h))))
    got = m.direct_terms(prev, h, x)
    assert torch.allclose(got['E'], want['E'][x], atol=1e-12, rtol=1e-9)
    assert want['E'].sum(0).allclose(want['E'][x], atol=1e-12, rtol=0)      # every other row is zero
    for k in set(a.names) - {'E'}:
        assert got[k].shape == m.rec[k].shape and torch.allclose(got[k], want[k], atol=1e-12, rtol=1e-9), k


def test_eprop_is_biased_when_units_are_coupled():
    """With the units coupled, e-prop's gradient differs from the true one (it is an approximation, not a bug)."""
    s = random_bytes(8, seed=16, vocab=10)
    m, a = build(settings('eprop', RNN, lr=0.0, next_n=1))
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
    assert not torch.allclose(rec_grad(m), true_grad_last(RNN, s, len(s) - 2), atol=1e-6, rtol=0)


def test_eprop_trace_carries_no_graph():
    """The trace is state, not a function of the weights: it must not require grad after an update (if it did, the
    graph would grow with every byte; seen as a 44 GB run of a 1.6M-weight net, 2026-12-08)."""
    s = random_bytes(6, seed=17, vocab=10)
    for net in (RNN, SPARSE, DIAG):
        m, a = build(settings('eprop', net, lr=1e-2, next_n=2))
        run_stream(a, s)
        assert not a.e.requires_grad and a.e.grad_fn is None


def test_eprop_refuses_a_gru():
    with pytest.raises(NotImplementedError):
        build(settings('eprop', GRU, lr=0.0, next_n=1))


@pytest.mark.parametrize('algo,net', [('eprop', PASSES[0]), ('eprop', PASSES[3]), ('snap2', PASSES[2]), ('snap2', RNN),
                                      ('snap2', DIAG)], ids=lambda v: net_id(v) if isinstance(v, dict) else v)
def test_rules_written_for_one_pass_or_one_net_refuse_the_rest(algo, net):
    with pytest.raises(NotImplementedError):
        build(settings(algo, net, lr=0.0, next_n=1))


# e-prop on the diagonal net: no unit reads another, so nothing is dropped.

def test_eprop_on_the_diagonal_net_is_the_true_gradient():
    """lr = 0, one byte per update: every update's gradient is the true one through the whole past, with the weights
    as they are drawn (nothing zeroed, unlike the decoupled test above)."""
    s = random_bytes(14, seed=21, vocab=10)
    m, a = build(settings('eprop', DIAG, lr=0.0, next_n=1))
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
        want = true_grad_last(DIAG, s, t)
        assert torch.allclose(rec_grad(m), want, atol=1e-10, rtol=0), t
    assert want.abs().max() > 1e-3


@pytest.mark.parametrize('n', [1, 4])
def test_eprop_on_the_diagonal_net_trains_exactly_as_rtrl(n):
    """While learning (Adam, lr > 0): the same predictions, gradients and weights as RTRL, update after update, and
    e-prop's trace is RTRL's sensitivity where it is not zero by construction."""
    s = random_bytes(40 * n + 1, seed=22, vocab=5)
    me, e = build(settings('eprop', DIAG, lr=1e-2, next_n=n))
    mr, r = build(settings('rtrl', DIAG, lr=1e-2, next_n=n))
    owner = torch.cat([me.owners()[k].flatten() for k in e.names])
    for pos in range(0, len(s) - n, n):
        x, y = s[pos:pos + n], s[pos + 1:pos + n + 1]
        assert torch.allclose(e.predict(x), r.predict(x), atol=1e-10, rtol=0), pos
        e.learn(y), r.learn(y)
        assert torch.allclose(rec_grad(me), rec_grad(mr), atol=1e-10, rtol=0), pos
        assert torch.allclose(e.e, r.S.gather(0, owner[None])[0], atol=1e-10, rtol=0), pos
        off = r.S.clone().scatter_(0, owner[None], 0.0)
        assert off.abs().max() == 0, pos                                   # RTRL's S is zero off the owners
    for k in e.names:
        assert torch.allclose(me.rec[k], mr.rec[k], atol=1e-10, rtol=0), k
    assert not torch.allclose(me.rec['w'], build(settings('eprop', DIAG, next_n=n))[0].rec['w'])   # and it did move


# SnAp-2

SNAP_NETS = [SPARSE, dict(name='sparse_rnn', hidden=12, fan_in=3), dict(name='sparse_rnn', hidden=5, fan_in=5),
             dict(name='sparse_rnn', hidden=8, fan_in=7), dict(name='sparse_rnn', hidden=9, fan_in=1)]
snap_id = lambda v: f"n{v['hidden']}k{v['fan_in']}" if isinstance(v, dict) else f'T{v}'


def snap_mask(m, names):
    """(n, P) bool: unit i keeps weight p iff i is the unit p feeds or reads it. Built from the dense matrix's pattern."""
    owner = torch.cat([m.owners()[k].flatten() for k in names])
    reads = torch.zeros(m.n, m.n, dtype=torch.bool)
    for i in range(m.n):
        reads[i, i] = True
        for j in m.idx[i].tolist():
            reads[i, j] = True
    return reads[:, owner]


def reference_snap(a, S, mask, y):
    """SnAp-2 as its definition: RTRL's step on the dense (n, P) sensitivity with full Jacobians from autograd, then
    everything outside the mask dropped. Returns the new S."""
    from torch.func import jacrev
    g = a._readout_backward(y)
    grad = torch.zeros(a.P)
    for t in range(len(y)):
        J_theta, J_h = jacrev(a._cell, argnums=(0, 1))(a.theta, a.prev[t], a.x[t])
        S = mask * (J_h @ S + J_theta)
        grad += g[t] @ S
    a._step_with_recurrent_grad(grad)
    return S


def snap_dense(a):
    """The algorithm's slot storage laid out as the dense (n, P) sensitivity (zero where nothing is kept)."""
    m = a.model
    n, k = m.n, m.fan_in
    S = torch.zeros(n, a.P)
    for r in range(len(a.unit)):
        i, j = a.unit[r].item(), a.owner[r].item()
        cols = [v * n + j for v in range(V)] + [V * n + j * k + c for c in range(k)] + [V * n + n * k + j]
        assert S[i, cols].abs().max() == 0                                 # no slot twice
        S[i, cols] = a.S[r]
    return S


@pytest.mark.parametrize('net', SNAP_NETS, ids=snap_id)
def test_snap_slots_and_edges_are_the_pattern(net):
    """The slots are exactly the pairs (i, j) with i = j or i reading j, the first n the pairs (j, j); the edges are
    exactly the triples (i, m, j) with i reading m and both (i, j) and (m, j) slots, each pointing at J_h[i, m]."""
    m, a = build(settings('snap2', net, lr=0.0, next_n=1), seed=3)
    n, idx = m.n, m.idx.tolist()
    want = {(j, j) for j in range(n)} | {(i, j) for i in range(n) for j in idx[i]}
    slots = list(zip(a.unit.tolist(), a.owner.tolist()))
    assert len(slots) == len(set(slots)) and set(slots) == want
    assert slots[:n] == [(j, j) for j in range(n)]
    assert snap_mask(m, a.names).sum() == len(slots) * (V + m.fan_in + 1)
    edges = [(slots[d], slots[s], c) for d, s, c in zip(a.dst.tolist(), a.src.tolist(), a.col.tolist())]
    want_edges = {((i, j), (mm, j), c) for (i, j) in want for c, mm in enumerate(idx[i]) if (mm, j) in want}
    assert len(edges) == len(set(edges)) and set(edges) == want_edges
    assert torch.equal(a.row, a.unit[a.dst])


@pytest.mark.parametrize('net', SNAP_NETS, ids=snap_id)
@pytest.mark.parametrize('T', [1, 3])
def test_snap_equals_masked_rtrl(net, T):
    """The same sensitivity, gradient and weights as RTRL with the mask applied after every step, update after update,
    with Adam acting on both. Bytes from 3 values, so the table's rows repeat."""
    s = random_bytes(15 * T + 1, seed=23, vocab=3)
    ma, a = build(settings('snap2', net, lr=1e-2, next_n=T), seed=4)
    mb, b = build(settings('snap2', net, lr=1e-2, next_n=T), seed=4)
    mask, S = snap_mask(mb, b.names), torch.zeros(mb.n, b.P)
    for pos in range(0, len(s) - T, T):
        x, y = s[pos:pos + T], s[pos + 1:pos + T + 1]
        a.predict(x), b.predict(x)
        a.learn(y)
        S = reference_snap(b, S, mask, y)
        assert torch.allclose(rec_grad(ma), rec_grad(mb), atol=1e-12, rtol=1e-9), pos
        assert torch.allclose(snap_dense(a), S, atol=1e-12, rtol=1e-9), pos
        for k in a.names:
            assert torch.allclose(ma.rec[k], mb.rec[k], atol=1e-12, rtol=1e-9), (pos, k)
    assert rec_grad(ma).abs().max() > 1e-4 and S.abs().max() > 1e-3


@pytest.mark.parametrize('net', [dict(name='sparse_rnn', hidden=5, fan_in=5), dict(name='sparse_rnn', hidden=7, fan_in=7)],
                         ids=snap_id)
def test_snap_is_exact_when_every_unit_reads_every_unit(net):
    """fan_in = hidden: every weight reaches every unit in two steps, nothing is dropped, and every update's gradient
    is the true one through the whole past (lr = 0)."""
    s = random_bytes(12, seed=24, vocab=10)
    m, a = build(settings('snap2', net, lr=0.0, next_n=1))
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
        assert torch.allclose(rec_grad(m), true_grad_last(net, s, t), atol=1e-10, rtol=0), t


def test_snap_is_exact_for_two_steps_then_biased_and_beats_eprop_at_the_second():
    """From a zero state the first two gradients need only two-step paths, which SnAp-2 keeps: exact. The third needs
    a three-step path and differs. E-prop is already off at the second (it keeps one-step paths only)."""
    net = dict(name='sparse_rnn', hidden=12, fan_in=3)
    s = random_bytes(8, seed=25, vocab=10)
    grads = {}
    for algo in ('snap2', 'eprop'):
        m, a = build(settings(algo, net, lr=0.0, next_n=1))
        grads[algo] = []
        for t in range(4):
            a.predict(s[t:t + 1])
            a.learn(s[t + 1:t + 2])
            grads[algo].append(rec_grad(m))
    true = [true_grad_last(net, s, t) for t in range(4)]
    assert torch.allclose(grads['snap2'][0], true[0], atol=1e-10, rtol=0)
    assert torch.allclose(grads['snap2'][1], true[1], atol=1e-10, rtol=0)
    assert not torch.allclose(grads['snap2'][2], true[2], atol=1e-6, rtol=0)
    assert torch.allclose(grads['eprop'][0], true[0], atol=1e-10, rtol=0)
    assert not torch.allclose(grads['eprop'][1], true[1], atol=1e-6, rtol=0)
    err = lambda algo, t: (grads[algo][t] - true[t]).norm().item()
    assert err('snap2', 2) < err('eprop', 2) and err('snap2', 3) < err('eprop', 3)


def test_snap_with_no_connections_kept_twice_is_eprop():
    """With W zero nothing crosses a connection, so SnAp-2's extra slots stay zero and its gradient is e-prop's (and
    the true one)."""
    s = random_bytes(10, seed=26, vocab=10)
    ms, a = build(settings('snap2', SPARSE, lr=0.0, next_n=1))
    me, e = build(settings('eprop', SPARSE, lr=0.0, next_n=1))
    decouple(ms), decouple(me)
    for t in range(len(s) - 1):
        for algo in (a, e):
            algo.predict(s[t:t + 1])
            algo.learn(s[t + 1:t + 2])
        assert torch.allclose(rec_grad(ms), rec_grad(me), atol=1e-12, rtol=0), t
        assert torch.allclose(rec_grad(ms), decoupled_grad_last(SPARSE, s, t), atol=1e-10, rtol=0), t
    assert a.S[ms.n:].abs().max() == 0


def test_snap_sensitivity_carries_no_graph():
    m, a = build(settings('snap2', SPARSE, lr=1e-2, next_n=2))
    run_stream(a, random_bytes(8, seed=17, vocab=10))
    assert not a.S.requires_grad and a.S.grad_fn is None


def test_uoro_single_draws_vary():
    """Not the exact gradient on any one draw (it is an estimate), but a draw is reproduced by the same seed."""
    s = random_bytes(6, seed=12, vocab=10)
    grads = []
    for seed in (0, 0, 1):
        m, a = build(settings('uoro', RNN, lr=0.0, next_n=1), seed=seed)
        for t in range(4):
            a.predict(s[t:t + 1])
            a.learn(s[t + 1:t + 2])
        grads.append(rec_grad(m))
    assert torch.equal(grads[0], grads[1]) and not torch.equal(grads[0], grads[2])


@pytest.mark.parametrize('T', [1, 3])
def test_bptt_gradient_is_the_truncated_gradient(T):
    s = random_bytes(12, seed=6, vocab=10)
    m, a = build(settings('bptt', RNN, lr=0.0, next_n=1, T=T))
    for t in range(len(s) - 1):
        a.predict(s[t:t + 1])
        a.learn(s[t + 1:t + 2])
        assert torch.allclose(rec_grad(m), true_grad_last(RNN, s, t, back=T), atol=1e-12, rtol=0), t


@pytest.mark.parametrize('net', [RNN, GRU, SPARSE, DIAG, *PASSES], ids=net_id)
def test_rtrl_matches_finite_differences(net):
    """One update over a whole short sequence: the RTRL gradient of the mean loss vs central finite differences."""
    s = random_bytes(7, seed=7, vocab=6)
    m, a = build(settings('rtrl', net, lr=0.0, next_n=6))
    a.predict(s[:6])
    a.learn(s[1:7])
    got = rec_grad(m)

    def loss():
        with torch.no_grad():
            return F.cross_entropy(reference_rnn(m, s), s[1:]).item()
    fd, eps = [], 1e-6
    for k in m.rec:
        p = m.rec[k].data.view(-1)
        for i in range(p.numel()):
            old = p[i].item()
            p[i] = old + eps
            up = loss()
            p[i] = old - eps
            down = loss()
            p[i] = old
            fd.append((up - down) / (2 * eps))
    assert torch.allclose(got, torch.tensor(fd), atol=1e-7, rtol=0)


@pytest.mark.parametrize('n', [3, 8])
def test_backprop_matches_finite_differences(n):
    s = random_bytes(n + 9, seed=8, vocab=30)
    m, a = build(settings('window_backprop', GPT, lr=0.0, next_n=n))
    a.predict(s[:n])                                                       # first update: no carried context
    a.learn(s[1:n + 1])
    params = [p for p in m.parameters()]
    g = torch.Generator().manual_seed(0)

    def loss():
        with torch.no_grad():
            return F.cross_entropy(reference_gpt(m, s[:n + 1], n), s[1:n + 1]).item()
    for p in params:
        flat, gflat = p.data.view(-1), p.grad.view(-1)
        for i in torch.randint(0, flat.numel(), (3,), generator=g).tolist():
            old = flat[i].item()
            flat[i] = old + 1e-6
            up = loss()
            flat[i] = old - 1e-6
            down = loss()
            flat[i] = old
            assert abs((up - down) / 2e-6 - gflat[i].item()) < 1e-7


# ---------------------------------------------------------------- 7. matches an independent plain loop

def test_backprop_matches_plain_nanogpt_style_loop():
    """n = k: consecutive windows, one AdamW step per window. Same init, same bytes, written independently."""
    s = random_bytes(8 * 12 + 1, seed=9, vocab=40)
    m, a = build(settings('window_backprop', GPT, lr=3e-3, betas=(0.9, 0.95), next_n=8))
    got, _ = run_stream(a, s)
    torch.manual_seed(0)
    ref = models.make(models.WindowNet, **GPT)
    opt = torch.optim.AdamW(ref.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    want = []
    for p in range(0, len(s) - 8, 8):
        logits = ref(s[p:p + 8][None])[0]
        want.append(logits.detach())
        opt.zero_grad()
        F.cross_entropy(logits, s[p + 1:p + 9]).backward()
        opt.step()
    assert torch.allclose(got, torch.cat(want), atol=1e-12, rtol=0)


def test_bptt_matches_plain_tbptt_loop():
    s = random_bytes(5 * 9 + 1, seed=10, vocab=15)
    m, a = build(settings('bptt', RNN, lr=1e-2, next_n=5, T=5))
    got, _ = run_stream(a, s)
    torch.manual_seed(0)
    ref = models.make(models.RecurrentNet, **RNN)
    opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    h, want = ref.h0(), []
    for p in range(0, len(s) - 5, 5):
        h, hs = h.detach(), []
        for x in s[p:p + 5]:
            h = ref.step(h, x)
            hs.append(h)
        logits = ref.readout(torch.stack(hs))
        want.append(logits.detach())
        opt.zero_grad()
        F.cross_entropy(logits, s[p + 1:p + 6]).backward()
        opt.step()
    assert torch.allclose(got, torch.cat(want), atol=1e-12, rtol=0)


def test_uoro_resets_an_overflowing_sensitivity():
    """When the two UORO vectors are no longer finite, or their product passes CAP, learn resets them to zero, counts
    the reset, and the weights stay finite; otherwise it leaves them alone."""
    from algorithms.uoro import CAP
    a = build(settings('uoro', dict(name='rnn', hidden=8, cell='tanh'), lr=1e-3, next_n=1))[1]
    s = random_bytes(40, seed=3)
    a.predict(s[:1]); a.learn(s[1:2])
    assert int(a.resets) == 0 and torch.isfinite(a.th).all()
    a.th.fill_(CAP * 10)                            # after the step |s| |th| ~ |th_old| |J_h s|: far past the cap
    a.s.fill_(1.0)
    a.predict(s[2:3]); a.learn(s[3:4])
    assert int(a.resets) == 1 and float(a.th.norm()) == 0 and float(a.s.norm()) == 0
    a.th.fill_(float('inf'))
    a.predict(s[4:5]); a.learn(s[5:6])
    assert int(a.resets) == 2 and all(torch.isfinite(p).all() for p in a.model.parameters())
    a.predict(s[6:7]); a.learn(s[7:8])                                     # the next step is ordinary again
    assert int(a.resets) == 2 and float(a.th.norm()) > 0
