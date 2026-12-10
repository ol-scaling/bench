"""Test 6: the analytic costs are honest.

FLOPs: each algorithm's cost()['flops_per_update'] agrees with what is counted on one steady-state update: the nets'
matrix multiplies (torch's FlopCounterMode, 2 per multiply-add) and the optimiser's step (all of its elementwise work,
as optimizers/base.py defines it), and, for a rule that is itself elementwise work over the weights (e-prop's trace),
that work counted the same way. The formulas take the backward pass as twice the
forward; for BPTT that is slightly high (the first step needs no gradient for its input state), hence 5%.
Memory: what an algorithm actually carries between updates (its state tensors plus its optimiser's state) is exactly
what it declares (pred_memory + learn_memory): neither more nor less.
"""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count, sdpa_backward_flop_count
from conftest import Elementwise, settings, build, run_stream, random_bytes

CASES = [  # (algorithm, its net, its other settings, tolerance on the FLOP ratio)
    ('window_backprop', dict(name='gpt', n_layer=2, n_head=2, n_embd=32, context=16), dict(next_n=16), 0.02),
    ('window_backprop', dict(name='gpt', n_layer=2, n_head=2, n_embd=32, context=16), dict(next_n=4), 0.02),
    ('window_backprop', dict(name='gpt', n_layer=1, n_head=4, n_embd=64, context=32), dict(next_n=64, steps=2), 0.02),
    ('bptt', dict(name='rnn', hidden=32, cell='tanh'), dict(next_n=8, T=8), 0.05),
    ('bptt', dict(name='rnn', hidden=32, cell='tanh'), dict(next_n=1, T=6), 0.05),
    ('bptt', dict(name='rnn', hidden=16, cell='gru'), dict(next_n=4, T=4), 0.05),
    ('rtrl', dict(name='rnn', hidden=16, cell='tanh'), dict(next_n=2), 0.02),
    ('rtrl', dict(name='rnn', hidden=8, cell='gru'), dict(next_n=3), 0.02),
    ('bptt', dict(name='sparse_rnn', hidden=64, fan_in=8), dict(next_n=4, T=8), 0.05),
    ('rtrl', dict(name='sparse_rnn', hidden=16, fan_in=4), dict(next_n=2), 0.02),
    ('uoro', dict(name='rnn', hidden=32, cell='tanh'), dict(next_n=1), 0.02),
    ('uoro', dict(name='rnn', hidden=16, cell='gru'), dict(next_n=3), 0.02),
    ('uoro', dict(name='sparse_rnn', hidden=64, fan_in=8), dict(next_n=2), 0.02),
    ('uoro', dict(name='rnn', hidden=32, cell='tanh'), dict(next_n=2, rank=4), 0.02),
    ('eprop', dict(name='rnn', hidden=32, cell='tanh'), dict(next_n=2), 0.02),
    ('eprop', dict(name='sparse_rnn', hidden=64, fan_in=8), dict(next_n=3), 0.02),
    ('eprop', dict(name='diag_rnn', hidden=64), dict(next_n=2), 0.02),
    ('bptt', dict(name='diag_rnn', hidden=64), dict(next_n=1, T=1), 0.05),
    ('snap2', dict(name='sparse_rnn', hidden=64, fan_in=8), dict(next_n=1), 0.02),
    ('snap2', dict(name='sparse_rnn', hidden=48, fan_in=4), dict(next_n=3), 0.02),
    ('snap2', dict(name='sparse_rnn', hidden=12, fan_in=12), dict(next_n=2), 0.02),
    ('bptt', dict(name='rnn', hidden=32, cell='tanh', passes=3), dict(next_n=4, T=8), 0.05),
    ('rtrl', dict(name='sparse_rnn', hidden=16, fan_in=4, passes=2), dict(next_n=2), 0.02),
    ('uoro', dict(name='rnn', hidden=16, cell='gru', passes=2), dict(next_n=2), 0.02),
]


# torch counts attention only for its CUDA kernels; on CPU the flash kernel needs the same formulas registered.
CPU_ATTENTION = {
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu:
        lambda q, k, v, *a, out_shape=None, **kw: sdpa_flop_count(q, k, v),
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward:
        lambda g, q, k, v, *a, out_shape=None, **kw: sdpa_backward_flop_count(g, q, k, v),
}


def ids(c):
    return f"{c[0]}-{c[1].get('cell') or c[1]['name']}-h{c[1].get('hidden', '')}-p{c[1].get('passes', 1)}-n{c[2]['next_n']}"


@pytest.mark.parametrize('algo,net,kw,tol', CASES, ids=[ids(c) for c in CASES])
def test_flops_match_counter(algo, net, kw, tol):
    c = settings(algo, net, lr=1e-3, **kw)
    m, a = build(c)
    s = random_bytes(2000, seed=1)
    n = a.next_n()
    pos = 0
    while pos < 200:                                                       # reach steady state (full context, full T)
        a.predict(s[pos:pos + n])
        a.learn(s[pos + 1:pos + n + 1])
        pos += n
    a.optimizer.kernel = 'foreach'                                         # the written-out update, op by op (adamw)
    step, counted = a.optimizer.step, Elementwise()

    def counted_step():                                                    # the optimiser's elementwise work counts too
        with counted:
            step()
    a.optimizer.step = counted_step
    if hasattr(a, 'trace'):                                                # a rule that is itself elementwise work over
        trace = a.trace                                                    # the weights (e-prop) exposes it as trace

        def counted_trace(*args):
            with counted:
                return trace(*args)
        a.trace = counted_trace
    with FlopCounterMode(display=False, custom_mapping=CPU_ATTENTION) as fc:
        a.predict(s[pos:pos + n])
        a.learn(s[pos + 1:pos + n + 1])
    declared, total = a.cost()['flops_per_update'], fc.get_total_flops() + counted.n
    assert abs(declared / total - 1) < tol, f'declared {declared:.3g}, counted {total:.3g}'


@pytest.mark.parametrize('algo,net,kw,tol', CASES, ids=[ids(c) for c in CASES])
def test_declared_memory_is_what_is_held(algo, net, kw, tol):
    c = settings(algo, net, lr=1e-3, **kw)
    m, a = build(c)
    run_stream(a, random_bytes(120, seed=2))
    held = sum(t.numel() for t in a.state())
    held += a.optimizer.state_numbers()
    d = a.cost()
    assert held == d['pred_memory'] + d['learn_memory'], (held, d)
