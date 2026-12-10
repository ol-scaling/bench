"""A sparse recurrent net (models/sparse_rnn.py), trained by SnAp-2: the sparse n-step approximation of RTRL
(Menick et al., 2020) with n = 2.

RTRL carries S = dh/dtheta (n_hidden, P), which fills in completely even when the net is sparse. SnAp-n keeps S[i, p]
only where weight p can reach unit i within n steps, and drops the rest after every step:

    S_t = mask * (J_h S_{t-1} + J_theta),      d loss_t / d theta = (d loss_t / d h_t) S_t

n = 1 keeps each weight's effect on the one unit it feeds, which is e-prop (algorithms/eprop.py). n = 2 also keeps its
effect on the units that read that unit: with fan-in k, a unit is read by k others on average, so S holds about
(1 + k) P numbers instead of n_hidden P, and credit crosses one connection instead of none. Biased, like e-prop, by what
is dropped; exact when every unit reads every unit (then nothing is dropped), and for the first two steps of a stream.

Layout. A weight's kept units depend only on the unit j it feeds (its owner), so S is stored by slot: a slot is a pair
(unit i, owner j) with i = j or i reading j, and a slot's row holds dh[i]/d(every weight j owns): j's column of the
input table (256), its row of W (fan_in) and its bias, in that order. Slots 0 .. n_hidden - 1 are the pairs (j, j). A
step moves S along the edges: slot (i, j) receives J_h[i, m] times slot (m, j) for every unit m that i reads and that
is itself a slot of j. The slots and edges are fixed by the net's pattern and built once.
"""
import torch
from data import V
from models.sparse_rnn import SparseRNN
from .rtrl import Forward


class SnAp2(Forward):
    def __init__(self, device: str, **settings):
        """settings: as rtrl.Forward. The net must be a sparse_rnn with one pass per byte."""
        super().__init__(device, **settings)
        m = self.model
        if not isinstance(m, SparseRNN) or m.passes != 1:
            raise NotImplementedError('SnAp-2 is written for sparse_rnn with passes = 1')
        n, k, idx = m.n, m.fan_in, m.idx
        rows = torch.arange(n, device=idx.device)
        other = idx != rows[:, None]                                       # (n, fan_in): reads of another unit
        self.unit = torch.cat([rows, rows[:, None].expand(n, k)[other]])   # (R,) slot -> its unit i
        self.owner = torch.cat([rows, idx[other]])                         # (R,) slot -> its owner j
        key = self.unit * n + self.owner                                   # distinct: a row of idx has no repeats
        order = key.argsort()
        want = idx[self.unit] * n + self.owner[:, None]                    # (R, fan_in): the slot (idx[i, c], j), if any
        at = torch.searchsorted(key[order], want).clamp(max=len(key) - 1)
        found = key[order][at] == want
        self.dst, self.col = found.nonzero(as_tuple=True)                  # (edges,) receiving slot, column of J_h's row
        self.src = order[at[found]]                                        # (edges,) sending slot
        self.row = self.unit[self.dst]                                     # (edges,) row of J_h: the receiving unit
        self.S = torch.zeros(len(key), V + k + 1, dtype=self.h.dtype, device=self.h.device)   # (R, 256 + fan_in + 1)

    def learn(self, y):
        g = self._readout_backward(y)                                      # (T, n_hidden)
        with torch.no_grad():
            grad = self.trace(g)
        self._step_with_recurrent_grad(grad)

    def trace(self, g):
        """Advance S over the T steps just predicted and return the gradient (P,) of their losses."""
        m = self.model
        n, k = m.n, m.fan_in
        by_owner = torch.zeros(n, V + k + 1, dtype=g.dtype, device=g.device)
        for t in range(len(g)):
            d = m.direct_terms(self.prev[t], self.H[t], self.x[t])
            J = m.jacobian(self.H[t])[self.row, self.col]                  # (edges,)
            S = torch.zeros_like(self.S).index_add_(0, self.dst, J[:, None] * self.S[self.src])
            S[:n, self.x[t]] += d['E']                                     # the direct terms land on the slots (j, j)
            S[:n, V:V + k] += d['W']
            S[:n, V + k] += d['b']
            self.S = S
            by_owner.index_add_(0, self.owner, g[t][self.unit][:, None] * S)
        parts = dict(E=by_owner[:, :V].t(), W=by_owner[:, V:V + k], b=by_owner[:, V + k])
        return torch.cat([parts[name].flatten() for name in self.names])   # in theta's order, whatever it is

    def cost(self):
        m = self.model
        nh, k = m.n, m.fan_in
        R, edges, C = len(self.unit), len(self.dst), V + k + 1
        per_byte = m.step_flops() + 4 * m.readout_flops()
        # matrix multiplies: the cell forward in predict; the readout forward in predict and in learn, and its backward.
        # trace(), elementwise, per byte: S along the edges (a multiply and an add per number moved), the gradient
        # from every slot (the same), the gain twice and the direct terms and J_h (6 nh + 3 nh k).
        trace = 2 * edges * C + 2 * R * C + 6 * nh + 3 * nh * k
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=self.n * (per_byte + trace) + self.optimizer.flops(),
                    pred_memory=nh,
                    learn_memory=R * C + self.optimizer.state_numbers())

    def state(self):
        return [self.h, self.S]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), h=self.h, S=self.S)

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.h, self.S = d['h'], d['S']
