"""Learning algorithms: each module holds one learning rule, a subclass of base.Algorithm (the protocol train.py
calls); the nets they train are in models/. A new algorithm is a file here and an entry in ALGORITHMS.
"""
from .base import Algorithm
from .bptt import BPTT
from .eprop import EProp
from .graphed import Graphed
from .rtrl import RTRL
from .snap import SnAp2
from .uoro import UORO
from .window_backprop import WindowBackprop

__all__ = ['Algorithm', 'ALGORITHMS', 'Graphed', 'make']
ALGORITHMS = {'window_backprop': WindowBackprop, 'bptt': BPTT, 'rtrl': RTRL, 'uoro': UORO, 'eprop': EProp,
              'snap2': SnAp2}


def make(device, *, name: str, **kw):
    """The algorithm called name on device, built from its keyword arguments: the `algo:` section of a config."""
    if name not in ALGORITHMS:
        raise ValueError(f'algo name must be one of {sorted(ALGORITHMS)}, not {name!r}')
    return ALGORITHMS[name](device, **kw)
