"""Optimisers, each a subclass of base.Optimizer: the shared schedule, clipping and state are there; a subclass is the
update rule and its cost. A new optimiser is a file here and an entry in OPTIMIZERS.
"""
from .adamw import AdamW
from .base import Optimizer, SCHEDULES
from .sgd import SGD

__all__ = ['Optimizer', 'SCHEDULES', 'OPTIMIZERS', 'make']
OPTIMIZERS = {'adamw': AdamW, 'sgd': SGD}


def make(params, *, name: str, **kw):
    """The optimiser called name over params, built from its keyword arguments."""
    if name not in OPTIMIZERS:
        raise ValueError(f'optimizer name must be one of {sorted(OPTIMIZERS)}, not {name!r}')
    return OPTIMIZERS[name](params, **kw)
