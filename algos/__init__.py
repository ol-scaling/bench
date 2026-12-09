"""Learning algorithms: each module holds one learning rule, a subclass of base.Algorithm (the protocol train.py
calls); the nets they train are in models/. ALGOS maps the `algo: name:` of a config to its class.
"""
from .base import Algorithm
from .bptt import BPTT
from .eprop import EProp
from .graphed import Graphed
from .rtrl import RTRL
from .uoro import UORO
from .window_backprop import WindowBackprop

__all__ = ['Algorithm', 'ALGOS']
ALGOS = {'window_backprop': WindowBackprop, 'bptt': BPTT, 'rtrl': RTRL, 'uoro': UORO, 'eprop': EProp}
