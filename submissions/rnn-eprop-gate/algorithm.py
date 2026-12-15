"""E-prop on a gated cell: the sparse recurrent net of `rnn-eprop`, each unit given a gate that says how much of
its state it keeps.

A unit reads the byte and `fan_in` units, as in the parent, but twice: once for a new value z, once for a gate f,

    z_t[i] = tanh(E[byte_t, i] + sum_j W[i, j] h_{t-1}[idx[i, j]] + b[i])
    f_t[i] = sigmoid(G[byte_t, i] + sum_j V[i, j] h_{t-1}[idx[i, j]] + c[i])
    h_t[i] = f_t[i] h_{t-1}[i] + (1 - f_t[i]) z_t[i];                         the next byte's scores = h_t Wo + bo

This is the smallest gated cell (a GRU with its two gates tied and no reset gate). The state stays between -1 and
1, since it is a mean of values that are.

Why it should suit e-prop: e-prop credits a weight only through the unit it feeds, as far back as that unit's own
state lasts. In the parent a unit's state carries over only if it happens to read itself, by (1 - h^2) W[i, i]. Here
every unit carries its state over by f, which the net learns: the trace

    e <- a_t[i] e + d_t,          the gradient of the loss at t  ~  g_t[i] e

has a_t[i] = f_t[i], plus, where the unit reads itself, what that weight adds. The direct effect d_t of a weight is
what it multiplies, times  uz = (1 - f)(1 - z^2)  for a weight of z, and  uf = (h_{t-1} - z) f (1 - f)  for a weight
of f. So there are two traces where the parent has one, and twice the work a byte at the same units and fan-in.

The two tables E and G are handled as the parent's table is: once per change of the weights, not once a byte (see
`rnn-eprop`'s algorithm.py for the two formulas, which hold with this a and with uz or uf for u).
"""
import math
from typing import Any
import torch
from torch import Tensor, nn

VALUES: int = 256                                                          # what a byte may be
START: int = 0                                                             # stands before the first byte of the stream


def pattern(n: int, k: int) -> Tensor:
    """(n, k): for each of n units, k different units out of n, at random (as in `rnn-eprop`)."""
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
    """hidden: the units. fan_in: the units each one reads, from 1 to hidden. gate_bias: where the gates' bias
    starts (0: a unit keeps half its state; 2: 0.88 of it). every: bytes per change of the weights. lr, beta1,
    beta2: AdamW's. warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's largest norm."""
    def __init__(self, device: str, *, hidden: int = 1024, fan_in: int = 32, gate_bias: float = 0.0,
                 every: int = 16, lr: float = 1e-4, beta1: float = 0.9, beta2: float = 0.999, warmup: int = 0,
                 clip: float = 1.0) -> None:
        if not 1 <= fan_in <= hidden:
            raise ValueError(f'fan_in ({fan_in}) must be from 1 to hidden ({hidden})')
        if every < 1:
            raise ValueError(f'every must be 1 or more, not {every}')
        n, k, T = hidden, fan_in, every
        self.hidden, self.fan_in, self.every, self.lr, self.warmup, self.clip = n, k, T, lr, warmup, clip
        self.idx: Tensor = pattern(n, k).to(device)                        # (n, k): the units each unit reads
        own = self.idx == torch.arange(n, device=device)[:, None]          # where a unit reads itself
        self.own_column: Tensor = own.float().argmax(1)[:, None]           # (n, 1): the column, 0 if nowhere
        self.reads_itself: Tensor = own.any(1).float()                     # (n,): 1 where it does
        self.E = nn.Parameter((torch.randn(VALUES, n) * 0.5).to(device), requires_grad=False)
        self.W = nn.Parameter((torch.randn(n, k) / math.sqrt(k)).to(device), requires_grad=False)
        self.b = nn.Parameter(torch.zeros(n, device=device), requires_grad=False)
        self.G = nn.Parameter(torch.zeros(VALUES, n, device=device), requires_grad=False)      # the gates' table,
        self.V = nn.Parameter(torch.zeros(n, k, device=device), requires_grad=False)           # weights
        self.c = nn.Parameter(torch.full((n,), float(gate_bias), device=device), requires_grad=False)  # and bias
        self.Wo = nn.Parameter((torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device), requires_grad=False)
        self.bo = nn.Parameter(torch.zeros(VALUES, device=device), requires_grad=False)
        self.weights: list[nn.Parameter] = [self.E, self.W, self.b, self.G, self.V, self.c, self.Wo, self.bo]
        self.optimizer = torch.optim.AdamW(self.weights, lr=lr, betas=(beta1, beta2), weight_decay=0.0)
        self.updates: int = 0
        self.traces: list[Tensor] = [torch.zeros_like(p) for p in self.weights[:6]]
        self.h: Tensor = torch.zeros(n, device=device)                     # the state
        # The bytes since the weights last changed, one place each: the state before the byte before it was read,
        # that byte, the new value and the gate it gave, the state after, the scores given from that state, and the
        # byte that then came.
        self.before: Tensor = torch.zeros(T, n, device=device)
        self.read: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.value: Tensor = torch.zeros(T, n, device=device)
        self.gate: Tensor = torch.zeros(T, n, device=device)
        self.after: Tensor = torch.zeros(T, n, device=device)
        self.scores: Tensor = torch.zeros(T, VALUES, device=device)
        self.came: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.at: int = 0                                                   # the place being filled
        self.step(torch.tensor(START, device=device))

    def step(self, byte: Tensor) -> None:
        """Move the state on by a byte, into place `at`."""
        self.before[self.at] = self.h
        x = self.h[self.idx]
        z = torch.tanh(self.E[byte] + (self.W * x).sum(1) + self.b)
        f = torch.sigmoid(self.G[byte] + (self.V * x).sum(1) + self.c)
        self.h = f * self.h + (1 - f) * z
        self.read[self.at], self.value[self.at], self.gate[self.at], self.after[self.at] = byte, z, f, self.h

    def predict(self) -> Tensor:
        self.scores[self.at] = self.h @ self.Wo + self.bo
        return self.scores[self.at]

    def learn(self, byte: Tensor) -> None:
        self.came[self.at] = byte
        self.at += 1
        if self.at == self.every:
            self.update()
            self.at = 0
        self.step(byte)

    def table(self, table: nn.Parameter, trace: Tensor, u: Tensor, g: Tensor, a: Tensor) -> None:
        """A table's gradient and its trace moved on, over all the bytes held at once. u: (T, n), the direct
        effect of the row a byte read."""
        T = self.every
        D = a.cumprod(0)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
        B = [g[-1]]
        for t in range(T - 2, -1, -1):
            B.append(torch.addcmul(g[t], a[t + 1], B[-1]))
        B.reverse()
        table.grad = (trace * (D * g).sum(0)).index_add_(0, self.read, u * torch.stack(B))
        trace.mul_(D[-1]).index_add_(0, self.read, u * S)

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` bytes held (their mean), and the traces moved on over
        them."""
        T, (eE, eW, eb, eG, eV, ec) = self.every, self.traces
        before, z, f = self.before, self.value, self.gate
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong[torch.arange(T, device=wrong.device), self.came] -= 1
        wrong /= T
        g = wrong @ self.Wo.t()                                            # (T, n): the gradient in each state
        self.Wo.grad, self.bo.grad = self.after.t() @ wrong, wrong.sum(0)
        uz = (1 - f) * (1 - z * z)                                         # (T, n): a weight of z, what it moves
        uf = (before - z) * f * (1 - f)                                    # and a weight of f
        own_W = self.W.gather(1, self.own_column).squeeze(1) * self.reads_itself
        own_V = self.V.gather(1, self.own_column).squeeze(1) * self.reads_itself
        a = f + uz * own_W + uf * own_V                                    # a state into its own next state
        self.table(self.E, eE, uz, g, a)
        self.table(self.G, eG, uf, g, a)
        for p in (self.W, self.b, self.V, self.c):
            p.grad = torch.zeros_like(p)
        for t in range(T):
            x = before[t][self.idx]
            eW.mul_(a[t][:, None]).addcmul_(uz[t][:, None], x)
            self.W.grad.addcmul_(eW, g[t][:, None])
            eV.mul_(a[t][:, None]).addcmul_(uf[t][:, None], x)
            self.V.grad.addcmul_(eV, g[t][:, None])
            eb.mul_(a[t]).add_(uz[t])
            self.b.grad.addcmul_(eb, g[t])
            ec.mul_(a[t]).add_(uf[t])
            self.c.grad.addcmul_(ec, g[t])
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (min(1.0, (self.updates + 1) / self.warmup) if self.warmup else 1.0)
        nn.utils.clip_grad_norm_(self.weights, self.clip)
        self.optimizer.step()
        self.updates += 1

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, with n units each reading k: the parent's count with the recurrent part done
        twice. The state moved on: 5 n k (what each unit reads picked out once, multiplied and added up twice). The
        scores, and the gradient through them into the state and into Wo: three products of n x 256, at 2 a
        multiplication and addition. The traces of W and V and their gradients: 8 n k. And once in `every` bytes:
        about 5 passes over each of the two tables, and a step of AdamW, clipping included, at about 8 operations a
        weight."""
        n, k = self.hidden, self.fan_in
        weights = sum(p.numel() for p in self.weights)
        return dict(flops_per_byte=13 * n * k + 6 * n * VALUES + (10 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=[p.data for p in self.weights], optimizer=self.optimizer.state_dict(),
                    updates=self.updates, traces=self.traces, idx=self.idx, h=self.h, before=self.before,
                    read=self.read, value=self.value, gate=self.gate, after=self.after, scores=self.scores,
                    came=self.came, at=self.at)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.h.device
        for p, saved in zip(self.weights, state['weights']):
            p.data.copy_(saved)
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.at = state['updates'], state['at']
        self.traces = [t.to(device) for t in state['traces']]
        for name in ('idx', 'h', 'before', 'read', 'value', 'gate', 'after', 'scores', 'came'):
            setattr(self, name, state[name].to(device))
