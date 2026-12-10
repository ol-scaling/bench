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
    """(n, k): for each of n units, k distinct units out of n, uniformly at random. While repeats are rare (k^2 < n,
    the birthday bound) rows are drawn with replacement and the few with a repeat drawn again, at a cost of about n k;
    past it almost every row would repeat and the loop would never end (seen at k = 1024, n = 4096, 2026-12-08), so
    rows are random permutations instead, in chunks so the memory stays at chunk * n rather than n^2."""
    if k * k >= n:
        rows = max(1, min(n, 2 ** 26 // n))
        return torch.cat([torch.rand(min(rows, n - i), n).argsort(1)[:, :k] for i in range(0, n, rows)])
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

    def __init__(self, *, hidden: int, fan_in: int, passes: int = 1):
        """fan_in: recurrent inputs per unit, 1 .. hidden (hidden: a dense matrix, its columns permuted per row).
        passes: applications of the cell per byte."""
        super().__init__()
        if passes < 1:
            raise ValueError(f'passes ({passes}) must be at least 1')
        self.passes = passes
        if not 1 <= fan_in <= hidden:
            raise ValueError(f'fan_in ({fan_in}) must be between 1 and hidden ({hidden})')
        n = self.n = hidden
        self.fan_in = fan_in
        self.register_buffer('idx', pattern(n, fan_in))
        self.register_buffer('self_col', torch.zeros(n, dtype=torch.long), persistent=False)
        self.register_buffer('self_mask', torch.zeros(n), persistent=False)
        self._derive()
        self.rec = nn.ParameterDict(dict(E=nn.Parameter(torch.randn(V, n) * 0.5),
                                         W=nn.Parameter(torch.randn(n, fan_in) / math.sqrt(fan_in)),
                                         b=nn.Parameter(torch.zeros(n))))
        self.Wo = nn.Parameter(torch.randn(n, V) * 0.1 / math.sqrt(n))
        self.bo = nn.Parameter(torch.zeros(V))

    def h0(self):
        return torch.zeros(self.n, device=self.bo.device, dtype=self.bo.dtype)

    def cell_with(self, p, h, x):                                          # h (n,) or (R, n); x () or (R,)
        recurrent = torch.einsum('nk,...nk->...n', p['W'], h[..., self.idx])
        return torch.tanh(F.embedding(x, p['E']) + recurrent + p['b'])

    def readout(self, h):
        return h @ self.Wo + self.bo

    def dense(self):
        """The recurrent matrix as a dense (n, n) tensor (for checking)."""
        out = torch.zeros(self.n, self.n, dtype=self.rec['W'].dtype, device=self.rec['W'].device)
        rows = torch.arange(self.n, device=out.device)[:, None].expand_as(self.idx)
        return out.index_put((rows, self.idx), self.rec['W'])

    def _derive(self):
        """From the pattern: where each unit reads itself (self_col, (n,): the column, 0 if nowhere; self_mask, (n,):
        1 where it does). Recomputed after a load, since the pattern comes with the weights."""
        own = self.idx == torch.arange(self.n, device=self.idx.device)[:, None]    # (n, fan_in)
        self.self_col.copy_(own.float().argmax(1))
        self.self_mask.copy_(own.any(1).float())

    def _load_from_state_dict(self, *args, **kw):
        super()._load_from_state_dict(*args, **kw)
        self._derive()

    input_table = 'E'

    def owners(self):
        n, k, rows = self.n, self.fan_in, torch.arange(self.n)
        return dict(E=rows.expand(V, n), W=rows[:, None].expand(n, k), b=rows)

    def self_weight(self):
        """W[i, i] of the recurrent matrix, (n,): 0 for the units that do not read themselves."""
        w = self.rec['W']
        return w.gather(1, self.self_col[:, None]).squeeze(1) * self.self_mask.to(w.dtype)

    def diag_jacobian(self, prev, h, x):                                   # h (n,) or (T, n)
        return (1 - h * h) * self.self_weight()

    def direct_terms(self, prev, h, x):
        """tanh: with the gain u = 1 - h^2 (n,), dh[i]/dW[i, j] = u[i] prev[idx[i, j]], dh[i]/dE[x, i] = dh[i]/db[i] = u[i]."""
        u = 1 - h * h
        return dict(E=u, W=u[:, None] * prev[self.idx], b=u)

    def jacobian(self, h):
        """dh_t[i]/dh_{t-1}[idx[i, j]], (n, fan_in), given h_t = h: the nonzero entries of the step's Jacobian."""
        return (1 - h * h)[:, None] * self.rec['W']

    def cell_flops(self):
        return 2 * self.n * self.fan_in

    def readout_flops(self):
        return 2 * self.n * V
