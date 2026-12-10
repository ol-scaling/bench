"""Shared helpers. Tests run on CPU in float64 so exact algorithms can be compared to 1e-10."""
import json, os, sys
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import algorithms                                                        # noqa: E402
import settings as cli                                                    # noqa: E402  (the helper below is named settings)

torch.use_deterministic_algorithms(True)


@pytest.fixture(autouse=True)
def float64():
    """Every test starts in float64 (train.main sets the run's own precision globally, so it must not leak)."""
    torch.set_default_dtype(torch.float64)

GPT = dict(name='gpt', n_layer=2, n_head=2, n_embd=16, context=8)
RNN = dict(name='rnn', hidden=6, cell='tanh')
GRU = dict(name='rnn', hidden=5, cell='gru')
SPARSE = dict(name='sparse_rnn', hidden=6, fan_in=2)
DIAG = dict(name='diag_rnn', hidden=6)
PASSES = [dict(RNN, passes=2), dict(GRU, passes=2), dict(SPARSE, passes=3), dict(DIAG, passes=2)]   # several passes per byte


def net_id(net):
    return (net.get('cell') or net['name']) + (f"-p{net['passes']}" if 'passes' in net else '')


def settings(algo, net=None, lr=1e-2, betas=(0.9, 0.95), **kw):
    """Settings through the real parser, as one algo=<its settings> argument: the algorithm, its net, its other
    settings, and plain constant-rate AdamW (the optimiser's defaults: no decay, no clip)."""
    d = dict(name=algo, **({'net': net} if net else {}), **kw,
             optimizer=dict(name='adamw', lr=lr, betas=list(betas)))
    return cli.parse([f'algo={json.dumps(d)}'])[0]


def build(args, seed=0):
    torch.manual_seed(seed)
    a = algorithms.make(args.device, **args.algo)
    return a.model, a


def run_stream(algo, stream):
    """Feed a byte tensor through predict / learn as train.py does. Returns the logits of every scored byte (in order)
    and the targets."""
    pos, out, ys = 0, [], []
    while True:
        n = algo.next_n()
        if pos + n + 1 > len(stream):
            break
        x, y = stream[pos:pos + n], stream[pos + 1:pos + n + 1]
        out.append(algo.predict(x))
        algo.learn(y)
        ys.append(y)
        pos += n
    return torch.cat(out), torch.cat(ys)


class Elementwise(TorchDispatchMode):
    """Counts elementwise work as optimizers/base.py defines it: one per element an elementwise op writes, one per
    element a reduction reads or an index_add adds in; a foreach op counts the same over each tensor of its list. (Matrix multiplies are left to
    torch's FlopCounterMode.)"""
    REDUCTIONS = {torch.ops.aten.linalg_vector_norm.default, torch.ops.aten.sum.default, torch.ops.aten.sum.dim_IntList}

    SCATTERS = {torch.ops.aten.index_add.default, torch.ops.aten.index_add_.default}

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.__name__.startswith('_foreach_'):
            self.n += sum(t.numel() for t in args[0])
        elif torch.Tag.pointwise in func.tags:
            self.n += out.numel()
        elif func in self.REDUCTIONS:
            self.n += args[0].numel()
        elif func in self.SCATTERS:
            self.n += args[3].numel()                                      # (self, dim, index, source)
        return out


def random_bytes(n, seed=0, vocab=256):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n,), generator=g)


@pytest.fixture
def datadir(tmp_path):
    """A folder holding a small stream, the file `tiny`: the first 60 KB of enwik8 if present, else seeded random
    bytes. Returns the folder."""
    folder = tmp_path / 'data'
    folder.mkdir()
    src = os.path.join(ROOT, 'data', 'enwik8')
    if os.path.isfile(src):
        with open(src, 'rb') as f:
            (folder / 'tiny').write_bytes(f.read(60_000))
    else:
        (folder / 'tiny').write_bytes(bytes(random_bytes(60_000).tolist()))
    return str(folder)
