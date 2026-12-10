"""Nets, independent of how they learn. Each is a subclass of one kind in base.py (WindowNet or RecurrentNet), and an
algorithm asks for a kind. A new net (a sparse RNN, say) is a file here and an entry in MODELS.
"""
from .base import RecurrentNet, WindowNet
from .diag_rnn import DiagRNN
from .rnn import RNN
from .sparse_rnn import SparseRNN
from .transformer import GPT

__all__ = ['RecurrentNet', 'WindowNet', 'MODELS', 'make']
MODELS = {'gpt': GPT, 'rnn': RNN, 'sparse_rnn': SparseRNN, 'diag_rnn': DiagRNN}


def make(kind: type, *, name: str, **kw):
    """The net called name, built from its keyword arguments; it must be a `kind` (the kind the algorithm trains)."""
    if name not in MODELS:
        raise ValueError(f'net name must be one of {sorted(MODELS)}, not {name!r}')
    if not issubclass(MODELS[name], kind):
        raise ValueError(f'this algorithm trains a {kind.__name__}; {name!r} is not one')
    return MODELS[name](**kw)
