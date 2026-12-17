"""`rnn-eprop-stack-decay` with no traces: a weight is credited only with what it did at the byte being scored.

The net and the falling rate are the parent's (see its algorithm.py): layers of gated units, the gradient of a byte's
loss passed down through the layers at that byte. The parent also carries, for each weight, a trace of what the
weight did to its unit's state at earlier bytes. Here there is none: the state a unit had before the byte is taken as
given, which is backprop through one step. `rnn-eprop-stack-trace` with `keep: 0` computes the same gradient but
still pays for the traces; this file does not make them, and the saving (about a sixth of the FLOPs, see cost) can
be spent on a unit reading more.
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
    """hidden: the units of a layer. layers: how many. fan_in: the units of its own layer each unit reads.
    fan_below: the units of the layer under it each unit above layer 0 reads. read_all: the scores are read from
    every layer (else from the top one). gate_bias: where the gates' bias starts. every: bytes per change of the
    weights. lr, beta1, beta2: AdamW's. decay: the bytes after which lr has fallen to lr / sqrt(2) (0: it does not
    fall). warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's largest norm. graph: on a
    GPU, record the work of one byte and play it back."""
    def __init__(self, device: str, *, hidden: int = 1024, layers: int = 2, fan_in: int = 32, fan_below: int = 32,
                 read_all: bool = False, gate_bias: float = 0.0, every: int = 16, lr: float = 3e-4,
                 beta1: float = 0.9, beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0,
                 graph: bool = True) -> None:
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if every < 1 or layers < 1:
            raise ValueError(f'every ({every}) and layers ({layers}) must be 1 or more')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        n, k, T, L = hidden, fan_in, every, layers
        self.hidden, self.layers, self.fan_in, self.fan_below, self.every = n, L, k, fan_below, T
        self.lr, self.decay, self.warmup, self.clip = lr, float(decay), warmup, clip
        self.outs: list[int] = list(range(L)) if read_all else [L - 1]     # the layers the scores are read from
        # A layer above 0 reads from the layer under it (now) and itself (a byte ago), laid end to end: a place
        # under n is a unit below, a place from n on is a unit of its own.
        self.idx: list[Tensor] = []                                        # (n, K): the places each unit reads
        self.W: list[Tensor] = []
        self.b: list[Tensor] = []
        self.V: list[Tensor] = []                                          # the gates' weights
        self.c: list[Tensor] = []                                          # and bias
        self.Wo: list[Tensor] = []                                         # one for each layer in `outs`
        for layer in range(L):
            if layer == 0:
                idx = pattern(n, k).to(device)
                self.E: Tensor = (torch.randn(VALUES, n) * 0.5).to(device)
                self.G: Tensor = torch.zeros(VALUES, n, device=device)     # the gates' table
            else:
                idx = torch.cat([pattern(n, fan_below), pattern(n, k) + n], 1).to(device)
            K = idx.shape[1]
            self.idx.append(idx)
            self.W.append((torch.randn(n, K) / math.sqrt(K)).to(device))
            self.b.append(torch.zeros(n, device=device))
            self.V.append(torch.zeros(n, K, device=device))
            self.c.append(torch.full((n,), float(gate_bias), device=device))
            if layer in self.outs:
                self.Wo.append((torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device))
        self.bo: Tensor = torch.zeros(VALUES, device=device)
        # The weights in one order (the parent's): layer 0 with its tables, then the rest, then the scores'.
        self.weights: list[Tensor] = [self.E, self.W[0], self.b[0], self.G, self.V[0], self.c[0]]
        for layer in range(1, L):
            self.weights += [self.W[layer], self.b[layer], self.V[layer], self.c[layer]]
        self.weights += [*self.Wo, self.bo]
        # AdamW's, written out (adamw) so that a change of the weights can be recorded.
        self.beta1, self.beta2 = beta1, beta2
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr as it stands, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(VALUES, device=device)
        self.updates: int = 0
        self.h: list[Tensor] = [torch.zeros(n, device=device) for _ in range(L)]     # the state, a layer each
        # The bytes since the weights last changed, one place each. For each layer: its state before the byte was
        # read, the new value and the gate the byte gave, its state after. And the byte, the scores given after
        # it, and the byte that then came.
        self.before: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.value: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.gate: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.after: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.read: Tensor = torch.zeros(T, dtype=torch.long, device=device)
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
            for held in (*self.h, *self.before, *self.value, *self.gate, *self.after, self.scores,
                         *self.first, *self.second):
                held.zero_()
        self.step(torch.tensor(START, device=device))

    def one(self, place: int) -> None:
        """Move every layer's state on by the byte in `byte`, into `place`, and score the next byte."""
        for layer in range(self.layers):
            h = self.h[layer]
            self.before[layer][place].copy_(h)
            if layer == 0:
                x = h[self.idx[0]]
                z = torch.tanh(self.E.index_select(0, self.byte)[0] + (self.W[0] * x).sum(1) + self.b[0])
                f = torch.sigmoid(self.G.index_select(0, self.byte)[0] + (self.V[0] * x).sum(1) + self.c[0])
            else:
                x = torch.cat([self.h[layer - 1], h])[self.idx[layer]]     # the layer under it has moved on already
                z = torch.tanh((self.W[layer] * x).sum(1) + self.b[layer])
                f = torch.sigmoid((self.V[layer] * x).sum(1) + self.c[layer])
            h.copy_(f * h + (1 - f) * z)
            self.value[layer][place].copy_(z)
            self.gate[layer][place].copy_(f)
            self.after[layer][place].copy_(h)
        self.read[place].copy_(self.byte[0])
        out = self.h[self.outs[0]] @ self.Wo[0]
        for Wo, layer in zip(self.Wo[1:], self.outs[1:]):
            out = out + self.h[layer] @ Wo
        self.logits.copy_(out + self.bo)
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

    def rate(self) -> float:
        """The learning rate as it stands: lr, warmed up, and fallen by the bytes read so far."""
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        fallen = 1.0 / math.sqrt(1.0 + self.updates * self.every / self.decay) if self.decay else 1.0
        return self.lr * warm * fallen

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` bytes held (their mean)."""
        self.updates += 1
        self.size.fill_(self.rate() / (1 - self.beta1 ** self.updates))
        self.debias.fill_(math.sqrt(1 - self.beta2 ** self.updates))
        if self.recorded_change is None:
            self.change()
        else:
            self.recorded_change.replay()

    def change(self) -> None:
        """The work of update: the gradients of the bytes held, each byte's through its own step only, and the
        weights changed."""
        T, L, n, kb = self.every, self.layers, self.hidden, self.fan_below
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T
        # g[l]: (T, n), the gradient of each byte's loss in layer l's state at that byte. From the scores first,
        # then from the top down what each layer passes to the one under it.
        g: list[Tensor] = [torch.zeros(T, n, device=wrong.device) for _ in range(L)]
        grad_Wo: list[Tensor] = []
        for Wo, layer in zip(self.Wo, self.outs):
            g[layer] = wrong @ Wo.t()
            grad_Wo.append(self.after[layer].t() @ wrong)
        uz: list[Tensor] = [(1 - f) * (1 - z * z) for z, f in zip(self.value, self.gate)]      # a weight of z,
        uf: list[Tensor] = [(h - z) * f * (1 - f) for h, z, f in zip(self.before, self.value, self.gate)]  # of f
        for layer in range(L - 1, 0, -1):
            through = uz[layer][:, :, None] * self.W[layer][:, :kb] + uf[layer][:, :, None] * self.V[layer][:, :kb]
            down = (g[layer][:, :, None] * through).reshape(T, -1)         # (T, n kb): to each unit read below
            g[layer - 1] = g[layer - 1].index_add(1, self.idx[layer][:, :kb].reshape(-1), down)
        grads: list[Tensor] = []
        for layer in range(L):
            dz, df = uz[layer] * g[layer], uf[layer] * g[layer]            # (T, n): the loss in what made z and f
            if layer == 0:
                x = self.before[0][:, self.idx[0]]                         # (T, n, K): what each unit read
            else:
                x = torch.cat([self.after[layer - 1], self.before[layer]], 1)[:, self.idx[layer]]
            rest = [(dz[:, :, None] * x).sum(0), dz.sum(0), (df[:, :, None] * x).sum(0), df.sum(0)]
            if layer == 0:
                grad_E = torch.zeros_like(self.E).index_add_(0, self.read, dz)
                grad_G = torch.zeros_like(self.G).index_add_(0, self.read, df)
                grads += [grad_E, rest[0], rest[1], grad_G, rest[2], rest[3]]
            else:
                grads += rest
        self.adamw([*grads, *grad_Wo, wrong.sum(0)])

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
        """Per byte of the stream, counted as the harness counts (1 for each element picked out, multiplied or
        summed): for each layer, with K the places a unit reads, the state moved on (what is read picked out, two
        products, two sums: 5 n K) and the gradients of W and V (picked out again, two products, two sums: 5 n K),
        11 n K with the rest of a unit's work; for each layer the scores are read from, three products of n x 256;
        for each layer above 0, the gradient passed down, 4 n fan_below; and once in `every` bytes a pass over each
        of the two tables and a step of AdamW at about 8 operations a weight. The parent's figure is 13 n K: the
        traces are less of the work than they look."""
        n, L = self.hidden, self.layers
        reads = sum(idx.shape[1] for idx in self.idx)
        weights = sum(p.numel() for p in self.weights)
        each = 11 * n * reads + 6 * n * VALUES * len(self.outs) + 4 * n * self.fan_below * (L - 1)
        return dict(flops_per_byte=each + (2 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second, idx=self.idx,
                    h=self.h, before=self.before, value=self.value, gate=self.gate, after=self.after,
                    read=self.read, scores=self.scores, came=self.came, updates=self.updates, at=self.at)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'idx', 'h', 'before', 'value', 'gate', 'after'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at = state['updates'], state['at']
        self.logits.copy_(self.scores[self.at])
