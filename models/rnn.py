"""One-layer RNN with a tanh or GRU cell.

FLOPs count matrix multiplies only (2 per multiply-add), which is also what torch's FlopCounterMode counts.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import V
from .base import RecurrentNet

GATES = {'tanh': [''], 'gru': ['z', 'r', 'c']}


class RNN(RecurrentNet):
    """h_t = cell(h_{t-1}, x_t); logits_t = h_t @ Wo + bo predicts byte t+1.

    rec: recurrent weights, per gate g: E{g} (V, n) input table, W{g} (n, n), b{g} (n). Readout: Wo (n, V), bo (V)."""
    def __init__(self, *, hidden: int, cell: str, passes: int = 1):
        """cell: tanh or gru. passes: applications of the cell per byte."""
        super().__init__()
        if passes < 1:
            raise ValueError(f'passes ({passes}) must be at least 1')
        self.passes = passes
        if cell not in GATES:
            raise ValueError(f'cell must be one of {sorted(GATES)}, not {cell!r}')
        n = hidden
        self.n, self.cell = n, cell
        self.rec = nn.ParameterDict()
        for g in GATES[cell]:
            self.rec['E' + g] = nn.Parameter(torch.randn(V, n) * 0.5)
            self.rec['W' + g] = nn.Parameter(torch.randn(n, n) / math.sqrt(n))
            self.rec['b' + g] = nn.Parameter(torch.zeros(n))
        self.Wo = nn.Parameter(torch.randn(n, V) * 0.1 / math.sqrt(n))
        self.bo = nn.Parameter(torch.zeros(V))

    def h0(self):
        return torch.zeros(self.n, device=self.bo.device, dtype=self.bo.dtype)

    def cell_with(self, p, h, x):                                          # h (n,) or (R, n); x () or (R,)
        if self.cell == 'tanh':
            return torch.tanh(F.embedding(x, p['E']) + h @ p['W'].t() + p['b'])
        z = torch.sigmoid(F.embedding(x, p['Ez']) + h @ p['Wz'].t() + p['bz'])
        r = torch.sigmoid(F.embedding(x, p['Er']) + h @ p['Wr'].t() + p['br'])
        c = torch.tanh(F.embedding(x, p['Ec']) + (r * h) @ p['Wc'].t() + p['bc'])
        return (1 - z) * h + z * c

    def readout(self, h):
        return h @ self.Wo + self.bo

    input_table = 'E'

    def owners(self):                                                      # tanh only: one gate, one unit per weight
        self._tanh_only()
        n, rows = self.n, torch.arange(self.n)
        return dict(E=rows.expand(V, n), W=rows[:, None].expand(n, n), b=rows)

    def diag_jacobian(self, prev, h, x):                                   # h (n,) or (T, n)
        self._tanh_only()
        return (1 - h * h) * self.rec['W'].diagonal()

    def direct_terms(self, prev, h, x):
        """tanh: with the gain u = 1 - h^2 (n,), dh[i]/dW[i, j] = u[i] prev[j], dh[i]/dE[x, i] = dh[i]/db[i] = u[i]."""
        self._tanh_only()
        u = 1 - h * h
        return dict(E=u, W=u[:, None] * prev[None, :], b=u)

    def _tanh_only(self):
        if self.cell != 'tanh':
            raise NotImplementedError(f'a {self.cell} cell mixes h_{{t-1}} into several gates of a unit; e-prop is '
                                      'written for the tanh cell')

    def cell_flops(self):
        return len(GATES[self.cell]) * 2 * self.n * self.n

    def readout_flops(self):
        return 2 * self.n * V
