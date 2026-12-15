"""E-prop on a gated cell, with its work recorded: `rnn-eprop-gate` issued to a GPU as `rnn-eprop-fast` issues
`rnn-eprop`.

The net and the rule are `rnn-eprop-gate`'s (see its algorithm.py). A unit reads the byte and `fan_in` units twice,
for a new value z and for a gate f,

    z_t[i] = tanh(E[byte_t, i] + sum_j W[i, j] h_{t-1}[idx[i, j]] + b[i])
    f_t[i] = sigmoid(G[byte_t, i] + sum_j V[i, j] h_{t-1}[idx[i, j]] + c[i])
    h_t[i] = f_t[i] h_{t-1}[i] + (1 - f_t[i]) z_t[i];                         the next byte's scores = h_t Wo + bo

and each weight has a trace  e <- a_t[i] e + d_t  through the one unit it feeds, with a_t[i] = f_t[i] (plus what a
weight to itself adds), and d_t what the weight multiplies times  uz = (1 - f)(1 - z^2)  for a weight of z,
uf = (h_{t-1} - z) f (1 - f)  for a weight of f.

On a GPU the parent is held back by Python and not by arithmetic: a byte is about twenty small operations, each
issued on its own, the GPU waiting in between. Here the operations of one byte (the state moved on, kept, and the
next scores) are recorded once as a CUDA graph and played back with one call a byte, and so are those of a change
of the weights, AdamW written out among them. A recording holds the memory it was made on, so the state, the
weights and the byte are fixed tensors written in place, and a checkpoint is copied into them. There is a recording
for each of the `every` places a byte's state is kept in: a write to a place given as a tensor is one the harness's
setting for exact repeats makes slow, where a write to a fixed place is a plain copy.
"""
import math
from typing import Any
import torch
from torch import Tensor

VALUES: int = 256                                                          # what a byte may be
EPS: float = 1e-8                                                          # AdamW's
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
    beta2: AdamW's. warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's largest norm.
    graph: on a GPU, record the work of one byte and play it back."""
    def __init__(self, device: str, *, hidden: int = 1024, fan_in: int = 32, gate_bias: float = 0.0,
                 every: int = 16, lr: float = 1e-4, beta1: float = 0.9, beta2: float = 0.999, warmup: int = 0,
                 clip: float = 1.0, graph: bool = True) -> None:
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
        self.E: Tensor = (torch.randn(VALUES, n) * 0.5).to(device)
        self.W: Tensor = (torch.randn(n, k) / math.sqrt(k)).to(device)
        self.b: Tensor = torch.zeros(n, device=device)
        self.G: Tensor = torch.zeros(VALUES, n, device=device)             # the gates' table,
        self.V: Tensor = torch.zeros(n, k, device=device)                  # weights
        self.c: Tensor = torch.full((n,), float(gate_bias), device=device)  # and bias
        self.Wo: Tensor = (torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device)
        self.bo: Tensor = torch.zeros(VALUES, device=device)
        self.weights: list[Tensor] = [self.E, self.W, self.b, self.G, self.V, self.c, self.Wo, self.bo]
        # AdamW's, written out (adamw) so that a change of the weights can be recorded: the two averages a weight,
        # and two numbers that differ from change to change, kept as tensors for the recording to read.
        self.beta1, self.beta2 = beta1, beta2
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr, warmed up, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(VALUES, device=device)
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
        # What one byte's work reads and writes, at fixed places in memory: the byte and the scores.
        self.byte: Tensor = torch.full((1,), START, dtype=torch.long, device=device)
        self.logits: Tensor = torch.zeros(VALUES, device=device)
        self.recorded: list[Any] = []                                      # one byte's work, for each place
        self.recorded_change: Any = None                                   # a change of the weights
        if graph and torch.device(device).type == 'cuda':
            # Each is run first (its setting up is not recorded) and then recorded. With a step of size 0 the
            # weights stay as they are; what the trial runs did to the rest is put back to 0.
            for place in range(T):
                for _ in range(3):
                    self.one(place)
                self.recorded.append(torch.cuda.CUDAGraph())
                with torch.cuda.graph(self.recorded[place]):
                    self.one(place)
            for _ in range(3):
                self.change()
            self.recorded_change = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.recorded_change):
                self.change()
            for held in (self.h, self.before, self.value, self.gate, self.after, self.scores, *self.traces,
                         *self.first, *self.second):
                held.zero_()
        self.step(torch.tensor(START, device=device))

    def one(self, place: int) -> None:
        """Move the state on by the byte in `byte`, into `place`, and score the next byte from it."""
        self.before[place].copy_(self.h)
        x = self.h[self.idx]
        z = torch.tanh(self.E.index_select(0, self.byte)[0] + (self.W * x).sum(1) + self.b)
        f = torch.sigmoid(self.G.index_select(0, self.byte)[0] + (self.V * x).sum(1) + self.c)
        self.h.copy_(f * self.h + (1 - f) * z)
        self.read[place].copy_(self.byte[0])
        self.value[place].copy_(z)
        self.gate[place].copy_(f)
        self.after[place].copy_(self.h)
        self.logits.copy_(self.h @ self.Wo + self.bo)
        self.scores[place].copy_(self.logits)

    def step(self, byte: Tensor) -> None:
        """Move the state on by a byte, into place `at`; the scores for the byte after it are then in `logits`.
        They are made here and not in predict: the weights do not change between the two."""
        self.byte.copy_(byte)                                              # not fill_, which waits for the GPU
        if self.recorded:
            self.recorded[self.at].replay()
        else:
            self.one(self.at)

    def predict(self) -> Tensor:
        return self.logits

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
        self.updates += 1
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        self.size.fill_(self.lr * warm / (1 - self.beta1 ** self.updates))
        self.debias.fill_(math.sqrt(1 - self.beta2 ** self.updates))
        if self.recorded_change is None:
            self.change()
        else:
            self.recorded_change.replay()

    def table(self, trace: Tensor, u: Tensor, g: Tensor, D: Tensor, S: Tensor, B: Tensor) -> Tensor:
        """A table's gradient, and its trace moved on, over all the bytes held at once. u: (T, n), the direct
        effect of the row a byte read."""
        grad = (trace * (D * g).sum(0)).index_add_(0, self.read, u * B)
        trace.mul_(D[-1]).index_add_(0, self.read, u * S)
        return grad

    def change(self) -> None:
        """The work of update: the gradients of the bytes held, the traces moved on, the weights changed."""
        T, (eE, eW, eb, eG, eV, ec) = self.every, self.traces
        before, z, f = self.before, self.value, self.gate
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T
        g = wrong @ self.Wo.t()                                            # (T, n): the gradient in each state
        grad_Wo, grad_bo = self.after.t() @ wrong, wrong.sum(0)
        uz = (1 - f) * (1 - z * z)                                         # (T, n): a weight of z, what it moves
        uf = (before - z) * f * (1 - f)                                    # and a weight of f
        own_W = self.W.gather(1, self.own_column).squeeze(1) * self.reads_itself
        own_V = self.V.gather(1, self.own_column).squeeze(1) * self.reads_itself
        a = f + uz * own_W + uf * own_V                                    # a state into its own next state
        # the tables: once for all T bytes (see the top of rnn-eprop's file)
        D = a.cumprod(0)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
        back = [g[-1]]
        for t in range(T - 2, -1, -1):
            back.append(torch.addcmul(g[t], a[t + 1], back[-1]))
        back.reverse()
        B = torch.stack(back)
        grad_E = self.table(eE, uz, g, D, S, B)
        grad_G = self.table(eG, uf, g, D, S, B)
        # the others: byte by byte
        grad_W, grad_b = torch.zeros_like(self.W), torch.zeros_like(self.b)
        grad_V, grad_c = torch.zeros_like(self.V), torch.zeros_like(self.c)
        for t in range(T):
            x = before[t][self.idx]
            eW.mul_(a[t][:, None]).addcmul_(uz[t][:, None], x)
            grad_W.addcmul_(eW, g[t][:, None])
            eV.mul_(a[t][:, None]).addcmul_(uf[t][:, None], x)
            grad_V.addcmul_(eV, g[t][:, None])
            eb.mul_(a[t]).add_(uz[t])
            grad_b.addcmul_(eb, g[t])
            ec.mul_(a[t]).add_(uf[t])
            grad_c.addcmul_(ec, g[t])
        self.adamw([grad_E, grad_W, grad_b, grad_G, grad_V, grad_c, grad_Wo, grad_bo])

    def adamw(self, grads: list[Tensor]) -> None:
        """A step of AdamW (no weight decay), as PyTorch's, on the gradients clipped as a whole to the norm `clip`."""
        norm = torch.stack([torch.linalg.vector_norm(gr) for gr in grads]).norm()
        scale = torch.clamp(self.clip / (norm + 1e-6), max=1.0)
        for p, gr, m, v in zip(self.weights, grads, self.first, self.second):
            gr = gr * scale
            m.lerp_(gr, 1 - self.beta1)
            v.mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
            p.sub_(self.size * (m / (v.sqrt() / self.debias).add_(EPS)))

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, as `rnn-eprop-gate`: the state moved on, 5 n k; the scores and the gradient
        through them, three products of n x 256; the traces of W and V and their gradients, 8 n k; and once in
        `every` bytes about 5 passes over each of the two tables and a step of AdamW at about 8 operations a
        weight."""
        n, k = self.hidden, self.fan_in
        weights = sum(p.numel() for p in self.weights)
        return dict(flops_per_byte=13 * n * k + 6 * n * VALUES + (10 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second,
                    updates=self.updates, traces=self.traces, idx=self.idx, h=self.h, before=self.before,
                    read=self.read, value=self.value, gate=self.gate, after=self.after, scores=self.scores,
                    came=self.came, at=self.at)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'traces'):
            for held, saved in zip(getattr(self, name), state[name]):
                held.copy_(saved)
        self.updates, self.at = state['updates'], state['at']
        for name in ('idx', 'h', 'before', 'read', 'value', 'gate', 'after', 'scores', 'came'):   # in place
            getattr(self, name).copy_(state[name])
        self.logits.copy_(self.scores[self.at])
