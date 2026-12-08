"""Shared helpers. Tests run on CPU in float64 so exact algorithms can be compared to 1e-10."""
import copy, os, sys
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import algos, prepare                                                      # noqa: E402
import model as M                                                          # noqa: E402
from train import DEFAULTS                                                 # noqa: E402

torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)

GPT = dict(arch='gpt', n_layer=2, n_head=2, n_embd=16, context=8)
RNN = dict(arch='rnn', n=6, cell='tanh')
GRU = dict(arch='rnn', n=5, cell='gru')


def cfg(model, algo, lr=1e-2, opt='adamw', **opt_kw):
    c = copy.deepcopy(DEFAULTS)
    c['model'], c['algo'] = dict(model), dict(algo)
    c['opt'] = dict(name=opt, lr=lr, schedule='constant', weight_decay=0.0, clip=0.0, **opt_kw)
    return c


def build(c, seed=0):
    torch.manual_seed(seed)
    m = M.make(c['model']).double()
    return m, algos.make(m, c)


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


def random_bytes(n, seed=0, vocab=256):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (n,), generator=g)


@pytest.fixture
def datadir(tmp_path):
    """A small dataset: the first 60 KB of enwik8 if present, else seeded random bytes. Returns the data root."""
    raw = tmp_path / 'raw.bin'
    src = os.path.join(ROOT, 'data', 'enwik8', 'enwik8.bin')
    if os.path.exists(src):
        with open(src, 'rb') as f:
            raw.write_bytes(f.read(60_000))
    else:
        raw.write_bytes(bytes(random_bytes(60_000).tolist()))
    prepare.prepare('tiny', str(raw), root=str(tmp_path / 'data'))
    return str(tmp_path / 'data')
