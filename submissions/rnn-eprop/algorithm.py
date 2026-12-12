"""A recurrent net with a sparse recurrent matrix, trained by e-prop: eligibility propagation (Bellec et al., 2020).

The net is one layer of `hidden` tanh units. Unit i reads the byte and `fan_in` units, fixed and drawn at random when
the net is built (with fan_in = hidden it reads them all: a dense net):

    h_t[i] = tanh(E[byte_t, i] + sum_j W[i, j] h_{t-1}[idx[i, j]] + b[i]);     the next byte's scores = h_t Wo + bo

The exact gradient of a loss with respect to a weight goes through every path from the weight to the loss, through
all the units, back to the first byte (RTRL carries all of it, at hidden x weights numbers). E-prop keeps, for each
weight, only the path through the one unit it feeds. Each weight has a trace e, one number, and

    e <- a_t[i] e + d_t,          the gradient of the loss at t  ~  g_t[i] e,           i the unit the weight feeds

with a_t[i] = (1 - h_t[i]^2) W[i, i], how much unit i's state carries over into its own next state (0 if it does
not read itself); d_t the weight's direct effect on h_t[i], which is (1 - h_t[i]^2) times what the weight
multiplies; and g_t the gradient of the loss with respect to h_t, exact, through the scores. So the memory is one
number a weight, and the gradient reaches back as far as a unit's own state lasts. It is biased: what a unit did to
the rest of the net is never credited to it.

The weights change once every `every` bytes, by one step of AdamW on the gradients of those bytes' losses, added up;
the traces carry on across changes. Nothing here uses autograd: the gradients are written out.

The table E holds most of the weights, and a byte reads one row of it. Its trace is therefore not moved on at every
byte, which would take three passes over the table a byte, but once per change of the weights: over the bytes
1 .. T since the last, with D_t = a_1 ... a_t and S_t = a_{t+1} ... a_T (per unit),

    e_E after = e_E before x D_T, plus in each byte's row  u_t S_t          (u_t = 1 - h_t^2, the row's direct effect)
    gradient  = e_E before x sum_t D_t g_t, plus in each byte's row  u_t B_t,     B_t = g_t + a_{t+1} B_{t+1}

which is the recursion above unrolled, the same up to rounding: two passes over the table per change, and T rows.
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
    def __init__(self, device: str, *, hidden: int = 1024, fan_in: int = 64, every: int = 16, lr: float = 1e-4,
                 beta1: float = 0.9, beta2: float = 0.999, warmup: int = 0, clip: float = 1.0) -> None:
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
        self.Wo = nn.Parameter((torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device), requires_grad=False)
        self.bo = nn.Parameter(torch.zeros(VALUES, device=device), requires_grad=False)
        self.weights: list[nn.Parameter] = [self.E, self.W, self.b, self.Wo, self.bo]
        self.optimizer = torch.optim.AdamW(self.weights, lr=lr, betas=(beta1, beta2), weight_decay=0.0)
        self.updates: int = 0
        self.traces: list[Tensor] = [torch.zeros_like(self.E), torch.zeros_like(self.W), torch.zeros_like(self.b)]
        self.h: Tensor = torch.zeros(n, device=device)                     # the state
        # The bytes since the weights last changed, one place each: the state before the byte before it was read,
        # that byte, the state after, the scores given from that state, and the byte that then came.
        self.before: Tensor = torch.zeros(T, n, device=device)
        self.read: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.after: Tensor = torch.zeros(T, n, device=device)
        self.scores: Tensor = torch.zeros(T, VALUES, device=device)
        self.came: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.at: int = 0                                                   # the place being filled
        self.step(torch.tensor(START, device=device))

    def step(self, byte: Tensor) -> None:
        """Move the state on by a byte, into place `at`."""
        self.before[self.at] = self.h
        self.h = torch.tanh(self.E[byte] + (self.W * self.h[self.idx]).sum(1) + self.b)
        self.read[self.at], self.after[self.at] = byte, self.h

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

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` bytes held (their mean), and the traces moved on over
        them."""
        T, (eE, eW, eb) = self.every, self.traces
        before, after = self.before, self.after
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong[torch.arange(T, device=wrong.device), self.came] -= 1
        wrong /= T
        g = wrong @ self.Wo.t()                                            # (T, n): the gradient in each state
        self.Wo.grad, self.bo.grad = after.t() @ wrong, wrong.sum(0)
        u = 1 - after * after                                              # (T, n)
        a = u * self.W.gather(1, self.own_column).squeeze(1) * self.reads_itself
        # the table: once for all T bytes (see the top of the file)
        D = a.cumprod(0)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
        B = [g[-1]]
        for t in range(T - 2, -1, -1):
            B.append(torch.addcmul(g[t], a[t + 1], B[-1]))
        B.reverse()
        self.E.grad = (eE * (D * g).sum(0)).index_add_(0, self.read, u * torch.stack(B))
        eE.mul_(D[-1]).index_add_(0, self.read, u * S)
        # the others: byte by byte
        self.W.grad, self.b.grad = torch.zeros_like(self.W), torch.zeros_like(self.b)
        for t in range(T):
            eW.mul_(a[t][:, None]).addcmul_(u[t][:, None], before[t][self.idx])
            self.W.grad.addcmul_(eW, g[t][:, None])
            eb.mul_(a[t]).add_(u[t])
            self.b.grad.addcmul_(eb, g[t])
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (min(1.0, (self.updates + 1) / self.warmup) if self.warmup else 1.0)
        nn.utils.clip_grad_norm_(self.weights, self.clip)
        self.optimizer.step()
        self.updates += 1

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, with n units each reading k. The state moved on: 3 n k (what each unit reads
        picked out, multiplied, added up). The scores, and the gradient through them into the state and into Wo:
        three products of n x 256, at 2 a multiplication and addition. The traces of W and its gradient: 4 n k. And
        once in `every` bytes: about 5 passes over the table, and a step of AdamW, clipping included, at about 8
        operations a weight."""
        n, k = self.hidden, self.fan_in
        weights = sum(p.numel() for p in self.weights)
        return dict(flops_per_byte=7 * n * k + 6 * n * VALUES + (5 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=[p.data for p in self.weights], optimizer=self.optimizer.state_dict(),
                    updates=self.updates, traces=self.traces, idx=self.idx, h=self.h, before=self.before,
                    read=self.read, after=self.after, scores=self.scores, came=self.came, at=self.at)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.h.device
        for p, saved in zip(self.weights, state['weights']):
            p.data.copy_(saved)
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.at = state['updates'], state['at']
        self.traces = [t.to(device) for t in state['traces']]
        for name in ('idx', 'h', 'before', 'read', 'after', 'scores', 'came'):
            setattr(self, name, state[name].to(device))
