"""--graphs: the update replayed as CUDA graphs is the eager update.

Needs a GPU for the comparison itself (skipped without one); the refusals are checked anywhere.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')              # deterministic matmuls on CUDA (conftest asks for them)
import pytest
import torch
from conftest import RNN, SPARSE, net_id, settings, build, random_bytes
import algorithms

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU')


def graphed(net, T, lr, seed=0):
    torch.manual_seed(seed)
    m, a = build(settings('eprop', net, lr=lr, next_n=T), seed=seed)
    return m, a


@CUDA
@pytest.mark.parametrize('net,T', [(RNN, 1), (RNN, 4), (SPARSE, 3), (SPARSE, 16)],
                         ids=lambda v: net_id(v) if isinstance(v, dict) else f'T{v}')
def test_graphed_eprop_is_the_eager_eprop(net, T):
    """Same seed, same bytes: the logits of every update and the weights, trace and optimiser state after 40 updates
    (4 eager, 1 captured, 35 replayed) agree with an eager run, in float32 on the GPU, to rounding; the optimiser's
    step count is kept on both sides."""
    torch.set_default_dtype(torch.float32)
    s = random_bytes(40 * T + 1, seed=21, vocab=5).cuda()
    runs = []
    for wrap in (False, True):
        torch.manual_seed(0)
        c = settings('eprop', net, lr=3e-3, next_n=T)
        c.device = 'cuda'
        a = algorithms.ALGORITHMS['eprop']('cuda', **{k: v for k, v in c.algo.items() if k != 'name'})
        if wrap:
            a = algorithms.Graphed(a)
        logits = []
        for u in range(40):
            x, y = s[u * T:(u + 1) * T], s[u * T + 1:(u + 1) * T + 1]
            logits.append(a.predict(x).clone())
            a.learn(y)
        runs.append((a, torch.stack(logits)))
    (e, le), (g, lg) = runs
    inner = g.inner
    assert torch.allclose(le, lg, atol=1e-5, rtol=1e-5)
    for k in e.names:
        assert torch.allclose(e.model.rec[k], inner.model.rec[k], atol=1e-6, rtol=1e-5), k
    assert torch.allclose(e.e, inner.e, atol=1e-6, rtol=1e-5)
    assert e.optimizer.t == inner.optimizer.t == 40 and inner.optimizer.t_dev.item() == 40
    for k in ('m', 'v'):
        for t1, t2 in zip(e.optimizer.state[k], inner.optimizer.state[k]):
            assert torch.allclose(t1, t2, atol=1e-7, rtol=1e-5), k


def test_graphs_refuse_a_cpu_run_and_an_uncapturable_algorithm():
    c = settings('eprop', SPARSE, lr=1e-3, next_n=2)
    m, a = build(c)
    with pytest.raises(ValueError, match='cuda'):
        algorithms.Graphed(a)
    m, a = build(settings('uoro', RNN, lr=1e-3, next_n=2))
    with pytest.raises(ValueError, match='capturable'):
        algorithms.Graphed(a)


def test_optimizer_step_count_is_kept_on_the_device_too():
    """t_dev follows t through steps and a checkpoint, and the compiled kernel's bias corrections read it."""
    m, a = build(settings('eprop', RNN, lr=1e-3, next_n=2))
    s = random_bytes(21, seed=22, vocab=5)
    for u in range(10):
        a.predict(s[2 * u:2 * u + 2])
        a.learn(s[2 * u + 1:2 * u + 3])
    o = a.optimizer
    assert o.t == 10 and o.t_dev.item() == 10
    d = o.state_dict()
    o.t_dev.zero_()
    o.load_state_dict(d)
    assert o.t_dev.item() == 10
