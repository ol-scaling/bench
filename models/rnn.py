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
    def __init__(self, *, hidden: int, cell: str):
        """cell: tanh or gru."""
        super().__init__()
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

    def step_with(self, p, h, x):                                          # h (n,) or (R, n); x () or (R,)
        if self.cell == 'tanh':
            return torch.tanh(F.embedding(x, p['E']) + h @ p['W'].t() + p['b'])
        z = torch.sigmoid(F.embedding(x, p['Ez']) + h @ p['Wz'].t() + p['bz'])
        r = torch.sigmoid(F.embedding(x, p['Er']) + h @ p['Wr'].t() + p['br'])
        c = torch.tanh(F.embedding(x, p['Ec']) + (r * h) @ p['Wc'].t() + p['bc'])
        return (1 - z) * h + z * c

    def readout(self, h):
        return h @ self.Wo + self.bo

    def step_flops(self):
        return len(GATES[self.cell]) * 2 * self.n * self.n

    def readout_flops(self):
        return 2 * self.n * V
