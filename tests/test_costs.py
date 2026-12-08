"""Test 6: the analytic costs are honest.

FLOPs: each algorithm's cost(cfg)['flops_per_update'] agrees with torch's FlopCounterMode, which counts the same thing
(matrix multiplies, 2 per multiply-add), on one steady-state update. The formulas take the backward pass as twice the
forward; for BPTT that is slightly high (the first step needs no gradient for its input state), hence 5%.
Memory: what an algorithm actually carries between updates (its state tensors plus its optimiser's state) is never more
than it declares (pred_memory + learn_memory).
"""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count, sdpa_backward_flop_count
import algos
from conftest import cfg, build, run_stream, random_bytes

CASES = [  # (model, algo, tolerance on the FLOP ratio)
    (dict(arch='gpt', n_layer=2, n_head=2, n_embd=32, context=16), dict(name='backprop', next_n=16), 0.02),
    (dict(arch='gpt', n_layer=2, n_head=2, n_embd=32, context=16), dict(name='backprop', next_n=4), 0.02),
    (dict(arch='gpt', n_layer=1, n_head=4, n_embd=64, context=32), dict(name='backprop', next_n=64, steps=2), 0.02),
    (dict(arch='rnn', n=32, cell='tanh'), dict(name='bptt', next_n=8, T=8), 0.05),
    (dict(arch='rnn', n=32, cell='tanh'), dict(name='bptt', next_n=1, T=6), 0.05),
    (dict(arch='rnn', n=16, cell='gru'), dict(name='bptt', next_n=4, T=4), 0.05),
    (dict(arch='rnn', n=16, cell='tanh'), dict(name='rtrl', next_n=2), 0.02),
    (dict(arch='rnn', n=8, cell='gru'), dict(name='rtrl', next_n=3), 0.02),
]


# torch counts attention only for its CUDA kernels; on CPU the flash kernel needs the same formulas registered.
CPU_ATTENTION = {
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu:
        lambda q, k, v, *a, out_shape=None, **kw: sdpa_flop_count(q, k, v),
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward:
        lambda g, q, k, v, *a, out_shape=None, **kw: sdpa_backward_flop_count(g, q, k, v),
}


def ids(c):
    return f"{c[1]['name']}-{c[0]['arch']}-n{c[1]['next_n']}"


@pytest.mark.parametrize('model,algo,tol', CASES, ids=[ids(c) for c in CASES])
def test_flops_match_counter(model, algo, tol):
    c = cfg(model, algo, lr=1e-3)
    m, a = build(c)
    s = random_bytes(2000, seed=1)
    n = a.next_n()
    pos = 0
    while pos < 200:                                                       # reach steady state (full context, full T)
        a.predict(s[pos:pos + n])
        a.learn(s[pos + 1:pos + n + 1])
        pos += n
    with FlopCounterMode(display=False, custom_mapping=CPU_ATTENTION) as fc:
        a.predict(s[pos:pos + n])
        a.learn(s[pos + 1:pos + n + 1])
    declared = algos.cost(c)['flops_per_update']
    ratio = declared / fc.get_total_flops()
    assert abs(ratio - 1) < tol, f'declared {declared:.3g}, counted {fc.get_total_flops():.3g}'


@pytest.mark.parametrize('model,algo,tol', CASES, ids=[ids(c) for c in CASES])
def test_declared_memory_covers_what_is_held(model, algo, tol):
    c = cfg(model, algo, lr=1e-3)
    m, a = build(c)
    run_stream(a, random_bytes(120, seed=2))
    held = sum(t.numel() for t in a.state())
    held += sum(v.numel() for st in a.opt.opt.state.values() for k, v in st.items() if k != 'step')
    d = algos.cost(c)
    assert held <= d['pred_memory'] + d['learn_memory'], (held, d)
