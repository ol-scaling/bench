"""One-layer tanh RNN whose recurrent matrix is diagonal: each unit reads only itself and the input.

    h_t[i] = tanh(E[x_t, i] + w[i] h_{t-1}[i] + b[i]);   logits_t = h_t @ Wo + bo

The units meet only in the readout, so no credit flows between them and each weight's whole effect on the state is
its effect on its own unit: e-prop (algorithms/eprop.py), which keeps exactly that, is the exact gradient here, at a
memory of P instead of RTRL's n P.

FLOPs count the multiply-adds with weights (2 each): n per step for the recurrence, and the dense readout.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import V
from .base import RecurrentNet


class DiagRNN(RecurrentNet):
    """rec: E (V, n) input table, w (n) each unit's weight on itself, b (n). Readout: Wo (n, V), bo (V)."""

    def __init__(self, *, hidden: int, passes: int = 1):
        """passes: applications of the cell per byte."""
        super().__init__()
        if passes < 1:
            raise ValueError(f'passes ({passes}) must be at least 1')
        n = self.n = hidden
        self.passes = passes
        self.rec = nn.ParameterDict(dict(E=nn.Parameter(torch.randn(V, n) * 0.5),
                                         w=nn.Parameter(torch.rand(n) * 2 - 1),
                                         b=nn.Parameter(torch.zeros(n))))
        self.Wo = nn.Parameter(torch.randn(n, V) * 0.1 / math.sqrt(n))
        self.bo = nn.Parameter(torch.zeros(V))

    def h0(self):
        return torch.zeros(self.n, device=self.bo.device, dtype=self.bo.dtype)

    def cell_with(self, p, h, x):                                          # h (n,) or (R, n); x () or (R,)
        return torch.tanh(F.embedding(x, p['E']) + p['w'] * h + p['b'])

    def readout(self, h):
        return h @ self.Wo + self.bo

    input_table = 'E'

    def owners(self):
        rows = torch.arange(self.n)
        return dict(E=rows.expand(V, self.n), w=rows, b=rows)

    def diag_jacobian(self, prev, h, x):                                   # h (n,) or (T, n)
        return (1 - h * h) * self.rec['w']

    def direct_terms(self, prev, h, x):
        """With the gain u = 1 - h^2 (n,): dh[i]/dw[i] = u[i] prev[i], dh[i]/dE[x, i] = dh[i]/db[i] = u[i]."""
        u = 1 - h * h
        return dict(E=u, w=u * prev, b=u)

    def cell_flops(self):
        return 2 * self.n

    def readout_flops(self):
        return 2 * self.n * V
