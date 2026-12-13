"""A recurrent net with a sparse recurrent matrix, trained by SnAp-2: the sparse n-step approximation of RTRL
(Menick et al., 2020) with n = 2. A fork of rnn-eprop: the same net, another rule.

The net is one layer of `hidden` tanh units. Unit i reads the byte and `fan_in` units, fixed and drawn at random when
the net is built:

    h_t[i] = tanh(E[byte_t, i] + sum_c W[i, c] h_{t-1}[idx[i, c]] + b[i]);     the next byte's scores = h_t Wo + bo

RTRL carries S = dh/dtheta, a number for every unit and every weight, which fills in completely even when the net is
sparse. SnAp-n keeps S[i, p] only where weight p can reach unit i within n steps, and drops the rest after every byte:

    S_t = kept(J_t S_{t-1} + D_t),          the gradient of the loss at t  =  g_t S_t

with J_t = dh_t/dh_{t-1}, D_t the weights' direct effect on h_t, and g_t the gradient of the loss with respect to
h_t, exact, through the scores. n = 1 keeps each weight's effect on the one unit it feeds, which is e-prop
(rnn-eprop). n = 2, here, also keeps its effect on the units that read that unit: a unit is read by fan_in others
on average, so S holds about 1 + fan_in numbers a weight in place of one, and credit crosses one connection in place
of none. It is biased, like e-prop, by what is dropped; it is exact when every unit reads every unit.

Layout. The units a weight's effect is kept on depend only on the unit j it feeds (its owner). So S is stored by
slot: a slot is a pair (unit i, owner j) with i = j or i reading j, and its row holds dh[i]/d(each weight j owns):
j's column of the table E (256), its row of W (fan_in) and its bias, in that order. Slots 0 .. hidden - 1 are the
pairs (j, j). A byte moves S along edges: slot (i, j) receives J[i, m] times slot (m, j) for every unit m that i
reads and that is itself a slot of j. Slots and edges are fixed by the pattern and built once.

The weights change once every `every` bytes, by one step of AdamW on the gradients of those bytes' losses, added up.
Nothing here uses autograd: the gradients are written out.
"""
import math
from typing import Any
import torch
from torch import Tensor, nn

VALUES: int = 256                                                          # what a byte may be
START: int = 0                                                             # stands before the first byte of the stream


def pattern(n: int, k: int) -> Tensor:
    """(n, k): for each of n units, k different units out of n, at random. While repeats are rare (k^2 < n) rows are
    drawn with repeats allowed and the few that have one are drawn again; past that nearly every row would have one,
    so rows are the first k of random orderings, made a chunk of rows at a time to bound the memory."""
    if k * k >= n:
        rows = max(1, min(n, 2 ** 26 // n))
        return torch.cat([torch.rand(min(rows, n - i), n).argsort(1)[:, :k] for i in range(0, n, rows)])
    idx = torch.randint(0, n, (n, k))
    while True:
        ordered = idx.sort(1).values
        bad = (ordered[:, 1:] == ordered[:, :-1]).any(1).nonzero().flatten()
        if not len(bad):
            return idx
        idx[bad] = torch.randint(0, n, (len(bad), k))


class Algorithm:
    """hidden: the units. fan_in: the units each one reads, from 1 to hidden. every: bytes per change of the weights.
    lr, beta1, beta2: AdamW's. warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's
    largest norm."""
    def __init__(self, device: str, *, hidden: int = 1024, fan_in: int = 8, every: int = 1, lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, warmup: int = 0, clip: float = 1.0) -> None:
        if not 1 <= fan_in <= hidden:
            raise ValueError(f'fan_in ({fan_in}) must be from 1 to hidden ({hidden})')
        if every < 1:
            raise ValueError(f'every must be 1 or more, not {every}')
        n, k = hidden, fan_in
        self.hidden, self.fan_in, self.every, self.lr, self.warmup, self.clip = n, k, every, lr, warmup, clip
        self.idx: Tensor = pattern(n, k).to(device)                        # (n, k): the units each unit reads
        self.E = nn.Parameter((torch.randn(VALUES, n) * 0.5).to(device), requires_grad=False)
        self.W = nn.Parameter((torch.randn(n, k) / math.sqrt(k)).to(device), requires_grad=False)
        self.b = nn.Parameter(torch.zeros(n, device=device), requires_grad=False)
        self.Wo = nn.Parameter((torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device), requires_grad=False)
        self.bo = nn.Parameter(torch.zeros(VALUES, device=device), requires_grad=False)
        self.weights: list[nn.Parameter] = [self.E, self.W, self.b, self.Wo, self.bo]
        self.optimizer = torch.optim.AdamW(self.weights, lr=lr, betas=(beta1, beta2), weight_decay=0.0)
        self.updates: int = 0
        self.lay_out()
        self.S: Tensor = torch.zeros(len(self.unit), VALUES + k + 1, device=device)    # a row a slot
        self.h: Tensor = torch.zeros(n, device=device)                     # the state
        self.scores: Tensor = torch.zeros(VALUES, device=device)           # given from it
        # the gradients of the bytes since the weights last changed, added up: by owner (as a slot's row), and Wo, bo
        self.owned: Tensor = torch.zeros(n, VALUES + k + 1, device=device)
        self.out: Tensor = torch.zeros(n, VALUES, device=device)
        self.out_bias: Tensor = torch.zeros(VALUES, device=device)
        self.held: int = 0                                                 # how many bytes those are
        self.step(torch.tensor(START, device=device))

    def lay_out(self) -> None:
        """The slots and the edges, from the pattern (see the top of the file)."""
        n, k, idx = self.hidden, self.fan_in, self.idx
        rows = torch.arange(n, device=idx.device)
        other = idx != rows[:, None]                                       # (n, k): reads of another unit
        self.unit: Tensor = torch.cat([rows, rows[:, None].expand(n, k)[other]])   # (slots,) a slot's unit i
        self.owner: Tensor = torch.cat([rows, idx[other]])                 # (slots,) its owner j
        key = self.unit * n + self.owner                                   # distinct: a row of idx has no repeats
        order = key.argsort()
        want = idx[self.unit] * n + self.owner[:, None]                    # (slots, k): the slot (idx[i, c], j), if any
        at = torch.searchsorted(key[order], want).clamp(max=len(key) - 1)
        found = key[order][at] == want
        self.to, self.column = found.nonzero(as_tuple=True)                # (edges,) receiving slot; column of J's row
        self.source: Tensor = order[at[found]]                             # (edges,) sending slot
        self.row: Tensor = self.unit[self.to]                              # (edges,) row of J: the receiving unit
        # Both sums over S are products with a sparse matrix, whose places are fixed and whose values change at
        # every byte. Along the edges: a row a receiving slot (the edges are in that order already). Into the
        # gradient: a row an owner, so the slots are put in the order of their owners.
        self.edge_rows: Tensor = self.starts(self.to, len(key))
        self.owned_slots: Tensor = self.owner.argsort(stable=True)         # (slots,) the slots, by owner
        self.owned_rows: Tensor = self.starts(self.owner[self.owned_slots], n)
        self.owned_units: Tensor = self.unit[self.owned_slots]             # (slots,) the unit of each of those

    @staticmethod
    def starts(rows: Tensor, n: int) -> Tensor:
        """(n + 1,): where each of n rows starts among entries given in the order of their rows (the CSR layout)."""
        counts = torch.bincount(rows, minlength=n)
        return torch.cat([counts.new_zeros(1), counts.cumsum(0)])

    def step(self, byte: Tensor) -> None:
        """Move the state on by a byte, and S with it."""
        n, k = self.hidden, self.fan_in
        read = self.h[self.idx]                                            # (n, k): what each unit reads
        self.h = torch.tanh(self.E[byte] + (self.W * read).sum(1) + self.b)
        u = 1 - self.h * self.h
        J = (u[:, None] * self.W)[self.row, self.column]                   # (edges,)
        slots = len(self.unit)
        S = torch.sparse_csr_tensor(self.edge_rows, self.source, J, size=(slots, slots)) @ self.S
        S[:n, byte] += u                                                   # the direct effects land on the slots (j, j)
        S[:n, VALUES:VALUES + k] += u[:, None] * read
        S[:n, VALUES + k] += u
        self.S = S

    def predict(self) -> Tensor:
        self.scores = self.h @ self.Wo + self.bo
        return self.scores

    def learn(self, byte: Tensor) -> None:
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong[byte] -= 1
        wrong /= self.every
        g = self.Wo @ wrong                                                # (n,): the gradient in the state
        self.out.addr_(self.h, wrong)
        self.out_bias += wrong
        size = (self.hidden, len(self.unit))
        self.owned += torch.sparse_csr_tensor(self.owned_rows, self.owned_slots, g[self.owned_units],
                                              size=size) @ self.S
        self.held += 1
        if self.held == self.every:
            self.update()
        self.step(byte)

    def update(self) -> None:
        """One step of AdamW on the losses of the bytes held (their mean)."""
        k = self.fan_in
        self.E.grad, self.W.grad = self.owned[:, :VALUES].t().contiguous(), self.owned[:, VALUES:VALUES + k].clone()
        self.b.grad, self.Wo.grad, self.bo.grad = self.owned[:, VALUES + k].clone(), self.out, self.out_bias
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (min(1.0, (self.updates + 1) / self.warmup) if self.warmup else 1.0)
        nn.utils.clip_grad_norm_(self.weights, self.clip)
        self.optimizer.step()
        self.updates += 1
        self.owned, self.out = torch.zeros_like(self.owned), torch.zeros_like(self.out)
        self.out_bias, self.held = torch.zeros_like(self.out_bias), 0

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, with n units each reading k, and S of `slots` rows of 256 + k + 1 numbers joined by
        `edges`. The state moved on: 3 n k. The scores, and the gradient through them into the state and into Wo:
        three products of n x 256, at 2 a multiplication and addition. S along the edges, and the gradient from
        every slot: a multiplication and an addition for each number moved, and the gradient added to those held.
        The direct effects and J: 3 n k. And once in `every` bytes a step of AdamW, clipping included, at about 8
        operations a weight."""
        n, k = self.hidden, self.fan_in
        width, weights = VALUES + k + 1, sum(p.numel() for p in self.weights)
        trace = 2 * len(self.to) * width + 2 * len(self.unit) * width + n * width + 3 * n * k
        return dict(flops_per_byte=3 * n * k + 6 * n * VALUES + trace + 8 * weights / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=[p.data for p in self.weights], optimizer=self.optimizer.state_dict(),
                    updates=self.updates, idx=self.idx, S=self.S, h=self.h, scores=self.scores, owned=self.owned,
                    out=self.out, out_bias=self.out_bias, held=self.held)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.h.device
        for p, saved in zip(self.weights, state['weights']):
            p.data.copy_(saved)
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.held = state['updates'], state['held']
        for name in ('idx', 'S', 'h', 'scores', 'owned', 'out', 'out_bias'):
            setattr(self, name, state[name].to(device))
        self.lay_out()
