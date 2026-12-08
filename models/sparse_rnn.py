"""One-layer tanh RNN whose recurrent matrix is sparse, with a fixed pattern.

Unit i reads fan_in units idx[i] (distinct, drawn at random when the net is built, from the run's seed, and saved with
the weights):

    h_t[i] = tanh(E[x_t, i] + sum_j W[i, j] h_{t-1}[idx[i, j]] + b[i]);   logits_t = h_t @ Wo + bo

FLOPs count the multiply-adds with weights (2 each): n * fan_in per step for the recurrence, as torch counts the
product (an einsum over the gathered states), and the dense readout.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import V
from .base import RecurrentNet


def pattern(n, k):
    """(n, k): for each of n units, k distinct units out of n, uniformly at random. Rows are drawn with replacement and
    the few with a repeat drawn again, so the cost is about n k, not n^2 (until k nears n, where it is n^2 anyway)."""
    if 2 * k > n:
        return torch.rand(n, n).argsort(1)[:, :k]
    idx = torch.randint(0, n, (n, k))
    while True:
        s = idx.sort(1).values
        bad = (s[:, 1:] == s[:, :-1]).any(1).nonzero().flatten()
        if not len(bad):
            return idx
        idx[bad] = torch.randint(0, n, (len(bad), k))


class SparseRNN(RecurrentNet):
    """rec: E (V, n) input table, W (n, fan_in) the nonzero recurrent weights, b (n). Readout: Wo (n, V), bo (V).
    Buffer idx (n, fan_in): which units each unit reads."""

    def __init__(self, *, hidden: int, fan_in: int):
        """fan_in: recurrent inputs per unit, 1 .. hidden (hidden: a dense matrix, its columns permuted per row)."""
        super().__init__()
        if not 1 <= fan_in <= hidden:
            raise ValueError(f'fan_in ({fan_in}) must be between 1 and hidden ({hidden})')
        n = self.n = hidden
        self.fan_in = fan_in
        self.register_buffer('idx', pattern(n, fan_in))
        self.rec = nn.ParameterDict(dict(E=nn.Parameter(torch.randn(V, n) * 0.5),
                                         W=nn.Parameter(torch.randn(n, fan_in) / math.sqrt(fan_in)),
                                         b=nn.Parameter(torch.zeros(n))))
        self.Wo = nn.Parameter(torch.randn(n, V) * 0.1 / math.sqrt(n))
        self.bo = nn.Parameter(torch.zeros(V))

    def h0(self):
        return torch.zeros(self.n, device=self.bo.device, dtype=self.bo.dtype)

    def step_with(self, p, h, x):                                          # h (n,) or (R, n); x () or (R,)
        recurrent = torch.einsum('nk,...nk->...n', p['W'], h[..., self.idx])
        return torch.tanh(F.embedding(x, p['E']) + recurrent + p['b'])

    def readout(self, h):
        return h @ self.Wo + self.bo

    def dense(self):
        """The recurrent matrix as a dense (n, n) tensor (for checking)."""
        out = torch.zeros(self.n, self.n, dtype=self.rec['W'].dtype, device=self.rec['W'].device)
        rows = torch.arange(self.n, device=out.device)[:, None].expand_as(self.idx)
        return out.index_put((rows, self.idx), self.rec['W'])

    def step_flops(self):
        return 2 * self.n * self.fan_in

    def readout_flops(self):
        return 2 * self.n * V
