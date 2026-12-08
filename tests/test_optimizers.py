"""Test 10: the optimisers are what they say.

Each matches torch's own implementation of the same rule, step for step (with clipping, weight decay on matrices only,
and a warmup schedule), and AdamW's compiled and fused kernels match torch's and AdamW written out; its declared
FLOPs per step equal what is counted (for AdamW, written out); a stop and resume continues it exactly; and a subclass
that leaves out the update rule or its cost cannot be built.
"""
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode
from conftest import Elementwise
import optimizers

CASES = [  # (name, settings, torch's optimiser, its settings)
    ('adamw', dict(betas=(0.9, 0.95), kernel='foreach'), torch.optim.AdamW, dict(betas=(0.9, 0.95))),
    ('adamw', dict(betas=(0.8, 0.99), weight_decay=0.1, clip=0.5, kernel='foreach'), torch.optim.AdamW,
     dict(betas=(0.8, 0.99))),
    ('adamw', dict(betas=(0.9, 0.95), kernel='fused'), torch.optim.AdamW, dict(betas=(0.9, 0.95), fused=True)),
    ('adamw', dict(betas=(0.8, 0.99), weight_decay=0.1, clip=0.5, kernel='fused'), torch.optim.AdamW,
     dict(betas=(0.8, 0.99), fused=True)),
    ('adamw', dict(betas=(0.9, 0.95)), torch.optim.AdamW, dict(betas=(0.9, 0.95))),
    ('adamw', dict(betas=(0.8, 0.99), weight_decay=0.1, clip=0.5), torch.optim.AdamW, dict(betas=(0.8, 0.99))),
    ('sgd', dict(), torch.optim.SGD, dict()),
    ('sgd', dict(clip=6.0), torch.optim.SGD, dict()),                     # a norm below the clip: left as it is
    ('sgd', dict(momentum=0.9, weight_decay=0.1, clip=0.5), torch.optim.SGD, dict(momentum=0.9)),
]
ids = [f"{c[0]}-{'-'.join(f'{k}{v}' for k, v in c[1].items())}" for c in CASES]


def params(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(5, 3, generator=g)), torch.nn.Parameter(torch.randn(4, generator=g))]


def grads(ps, step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(p.shape, generator=g) for p in ps]


@pytest.mark.parametrize('name,kw,ref,ref_kw', CASES, ids=ids)
def test_matches_torch(name, kw, ref, ref_kw):
    ours, theirs = params(), params()
    o = optimizers.make(ours, name=name, lr=1e-2, schedule='warmup_constant', warmup=3, **kw)
    decay = kw.get('weight_decay', 0.0)
    r = ref([dict(params=[theirs[0]], weight_decay=decay), dict(params=[theirs[1]], weight_decay=0.0)], lr=1e-2, **ref_kw)
    sched = torch.optim.lr_scheduler.LambdaLR(r, lambda t: min(1.0, (t + 1) / 3))
    for step in range(8):
        for ps in (ours, theirs):
            for p, g in zip(ps, grads(ps, step)):
                p.grad = g
        o.step()
        if kw.get('clip'):
            torch.nn.utils.clip_grad_norm_(theirs, kw['clip'])
        r.step()
        sched.step()
        for a, b in zip(ours, theirs):
            assert torch.allclose(a, b, atol=1e-14, rtol=0), step


@pytest.mark.parametrize('name,kw,ref,ref_kw', CASES, ids=ids)
def test_declared_flops_are_counted(name, kw, ref, ref_kw):
    if name == 'adamw' and kw.get('kernel', 'compiled') != 'foreach':
        pytest.skip('one kernel: its FLOPs are those of the written-out update, which it matches')
    ps = params()
    o = optimizers.make(ps, name=name, lr=1e-2, **kw)
    for p, g in zip(ps, grads(ps, 0)):
        p.grad = g
    with FlopCounterMode(display=False) as fc, Elementwise() as e:
        o.step()
    assert o.flops() == fc.get_total_flops() + e.n


@pytest.mark.parametrize('name,kw,ref,ref_kw', CASES, ids=ids)
def test_resume_continues_exactly(name, kw, ref, ref_kw):
    a, b = params(), params()
    oa = optimizers.make(a, name=name, lr=1e-2, schedule='inv_sqrt', warmup=2, **kw)
    ob = optimizers.make(b, name=name, lr=1e-2, schedule='inv_sqrt', warmup=2, **kw)
    for step in range(6):
        if step == 3:                                                      # b stops and restarts from its checkpoint
            saved = torch.load(_save(ob), weights_only=False)
            ob = optimizers.make(b, name=name, lr=1e-2, schedule='inv_sqrt', warmup=2, **kw)
            ob.load_state_dict(saved)
        for ps in (a, b):
            for p, g in zip(ps, grads(ps, step)):
                p.grad = g
        oa.step()
        ob.step()
    assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('kernel', ['compiled', 'fused'])
@pytest.mark.parametrize('kw', [dict(), dict(weight_decay=0.1, clip=0.5)])
def test_adamw_kernels_are_adamw_written_out(kernel, kw):
    a, b = params(), params()
    oa = optimizers.make(a, name='adamw', lr=1e-2, schedule='warmup_constant', warmup=3, kernel=kernel, **kw)
    ob = optimizers.make(b, name='adamw', lr=1e-2, schedule='warmup_constant', warmup=3, kernel='foreach', **kw)
    for step in range(20):
        for ps in (a, b):
            for p, g in zip(ps, grads(ps, step)):
                p.grad = g
        oa.step()
        ob.step()
    assert all(torch.allclose(x, y, atol=1e-13, rtol=0) for x, y in zip(a, b))
    assert all(torch.allclose(x, y, atol=1e-13, rtol=1e-12)
               for k in oa.state for x, y in zip(oa.state[k], ob.state[k]))


def _save(o):
    import io
    f = io.BytesIO()
    torch.save(o.state_dict(), f)
    f.seek(0)
    return f


def test_an_optimizer_without_its_update_or_cost_cannot_be_built():
    class NoCost(optimizers.Optimizer):
        def update(self, lr):
            pass
    with pytest.raises(TypeError, match='update_flops'):
        NoCost(params(), lr=1.0)
