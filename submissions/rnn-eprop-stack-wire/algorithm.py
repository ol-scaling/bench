"""`rnn-eprop-stack-skip` with the units of a layer on a ring, and a share of what a unit reads taken from near it.

The net and the rule are the parent's (see `rnn-eprop-stack`, `-decay` and `-skip`): layers of gated units, a
trace for each weight through time within its layer, the gradient of the current byte's loss passed down through
the layers at the current byte, a learning rate that falls as lr / sqrt(1 + bytes / decay), and the parent's two
switches (`skip`, `norm`). What is new is which units a unit reads. In the parent they are drawn at random, from
its own layer and from the layer below, and never changed. Here the units of each layer stand on a ring, unit i
at place i, the layers one above the other, and

    round(local * fan_in) of the units a unit reads in its own layer are its nearest neighbours on the ring
    (1, -1, 2, -2, ... places away), the rest are drawn at random from the others;

    round(local_below * fan_below) of the units it reads below are the ones under it (the unit at its own
    place and those nearest to that), the rest at random from the others.

With a share of 0 the wiring is the parent's, with the same draws; with 1 it is a lattice; between the two it is
a small-world graph (Watts and Strogatz 1998: near neighbours and a few shortcuts). Each unit reads as many units
as before, so the cost a byte is the parent's. Nothing else changes: the wiring is fixed at the start, and the
rule does not know of it.
"""
import math
from typing import Any
import torch
from torch import Tensor

VALUES: int = 256                                                          # what a byte may be
EPS: float = 1e-8                                                          # AdamW's
NORM_EPS: float = 1e-5                                                     # the norm's, added to the variance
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


def near(n: int, count: int, centre: bool) -> Tensor:
    """(n, count): for each of n units on a ring, the `count` places nearest its own. centre: its own place is
    one of them (the unit under it, in the layer below); else not (its own layer: 1, -1, 2, -2, ... away)."""
    if centre:
        offsets = torch.arange(count) - count // 2
    else:
        steps = torch.arange(count)
        offsets = (steps // 2 + 1) * (1 - 2 * (steps % 2))
    return (torch.arange(n)[:, None] + offsets) % n


def wiring(n: int, k: int, local: float, centre: bool) -> Tensor:
    """(n, k): for each of n units, k different units out of n: round(local k) of them the nearest on the ring
    (see `near`), the rest at random from the others. local 0: `pattern`, with the same draws."""
    count = round(local * k)
    if count == 0:
        return pattern(n, k)
    if count > n - 1 + centre:
        raise ValueError(f'{count} near units asked of a ring of {n}')
    close = near(n, count, centre)
    if count == k:
        return close
    rows = max(1, min(n, 2 ** 26 // n))
    far: list[Tensor] = []
    for i in range(0, n, rows):
        draw = torch.rand(min(rows, n - i), n)
        draw.scatter_(1, close[i:i + rows], 2.0)                           # the near ones are not drawn again
        far.append(draw.argsort(1)[:, :k - count])
    return torch.cat([close, torch.cat(far)], 1)


class Algorithm:
    """hidden: the units of a layer. layers: how many. fan_in: the units of its own layer each unit reads.
    fan_below: the units of the layer under it each unit above layer 0 reads. local: the share of fan_in that is
    the unit's nearest neighbours on the ring. local_below: the share of fan_below that is the units under it.
    skip: a layer hands up its state plus what the layer under it handed up. norm: and that normed over the
    layer. read_all: the scores are read from every layer (else from the top one). gate_bias: where the gates'
    bias starts. every: bytes per change of the weights. lr, beta1, beta2: AdamW's. decay: the bytes after which
    lr has fallen to lr / sqrt(2) (0: it does not fall). warmup: the changes over which lr rises from 0 (0:
    none). clip: the gradient's largest norm. graph: on a GPU, record the work of one byte and play it back."""
    def __init__(self, device: str, *, hidden: int = 1024, layers: int = 4, fan_in: int = 32, fan_below: int = 32,
                 local: float = 0.0, local_below: float = 0.0, skip: bool = False, norm: bool = False,
                 read_all: bool = False, gate_bias: float = 0.0, every: int = 16, lr: float = 3e-4,
                 beta1: float = 0.9, beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0,
                 graph: bool = True) -> None:
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if not 0.0 <= local <= 1.0 or not 0.0 <= local_below <= 1.0:
            raise ValueError(f'local ({local}) and local_below ({local_below}) must be from 0 to 1')
        if every < 1 or layers < 1:
            raise ValueError(f'every ({every}) and layers ({layers}) must be 1 or more')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        n, k, T, L = hidden, fan_in, every, layers
        self.hidden, self.layers, self.fan_in, self.fan_below, self.every = n, L, k, fan_below, T
        self.skip, self.norm = skip, norm
        self.lr, self.decay, self.warmup, self.clip = lr, float(decay), warmup, clip
        self.outs: list[int] = list(range(L)) if read_all else [L - 1]     # the layers the scores are read from
        units = torch.arange(n, device=device)[:, None]
        # A layer above 0 reads from what the layer under it hands up (now) and its own state (a byte ago), laid
        # end to end: a place under n is a unit below, a place from n on is a unit of its own.
        self.idx: list[Tensor] = []                                        # (n, K): the places each unit reads
        self.own_column: list[Tensor] = []                                 # (n, 1): where it reads itself, 0 if nowhere
        self.reads_itself: list[Tensor] = []                               # (n,): 1 where it does
        self.W: list[Tensor] = []
        self.b: list[Tensor] = []
        self.V: list[Tensor] = []                                          # the gates' weights
        self.c: list[Tensor] = []                                          # and bias
        self.Wo: list[Tensor] = []                                         # one for each layer in `outs`
        for layer in range(L):
            if layer == 0:
                idx = wiring(n, k, local, False).to(device)
                own = idx == units
                self.E: Tensor = (torch.randn(VALUES, n) * 0.5).to(device)
                self.G: Tensor = torch.zeros(VALUES, n, device=device)     # the gates' table
            else:
                below = wiring(n, fan_below, local_below, True)
                idx = torch.cat([below, wiring(n, k, local, False) + n], 1).to(device)
                own = idx == units + n
            K = idx.shape[1]
            self.idx.append(idx)
            self.own_column.append(own.float().argmax(1)[:, None])
            self.reads_itself.append(own.any(1).float())
            self.W.append((torch.randn(n, K) / math.sqrt(K)).to(device))
            self.b.append(torch.zeros(n, device=device))
            self.V.append(torch.zeros(n, K, device=device))
            self.c.append(torch.full((n,), float(gate_bias), device=device))
            if layer in self.outs:
                self.Wo.append((torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device))
        self.bo: Tensor = torch.zeros(VALUES, device=device)
        # The weights in one order, and the traces of all but the scores': layer 0 with its tables, then the rest.
        self.weights: list[Tensor] = [self.E, self.W[0], self.b[0], self.G, self.V[0], self.c[0]]
        for layer in range(1, L):
            self.weights += [self.W[layer], self.b[layer], self.V[layer], self.c[layer]]
        traced = len(self.weights)
        self.weights += [*self.Wo, self.bo]
        self.traces: list[Tensor] = [torch.zeros_like(p) for p in self.weights[:traced]]
        # AdamW's, written out (adamw) so that a change of the weights can be recorded.
        self.beta1, self.beta2 = beta1, beta2
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr as it stands, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(VALUES, device=device)
        self.updates: int = 0
        self.h: list[Tensor] = [torch.zeros(n, device=device) for _ in range(L)]     # the state, a layer each
        self.y: list[Tensor] = [torch.zeros(n, device=device) for _ in range(L)]     # what it hands up
        # The bytes since the weights last changed, one place each. For each layer: its state before the byte was
        # read, the new value and the gate the byte gave, what it handed up after, and the standard deviation
        # its norm divided by. And the byte, the scores given after it, and the byte that then came.
        self.before: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.value: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.gate: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.after: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.spread: list[Tensor] = [torch.ones(T, 1, device=device) for _ in range(L)]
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
            for held in (*self.h, *self.y, *self.before, *self.value, *self.gate, *self.after, self.scores,
                         *self.traces, *self.first, *self.second):
                held.zero_()
            for held in self.spread:
                held.fill_(1.0)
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
                x = torch.cat([self.y[layer - 1], h])[self.idx[layer]]     # the layer under it has moved on already
                z = torch.tanh((self.W[layer] * x).sum(1) + self.b[layer])
                f = torch.sigmoid((self.V[layer] * x).sum(1) + self.c[layer])
            h.copy_(f * h + (1 - f) * z)
            self.value[layer][place].copy_(z)
            self.gate[layer][place].copy_(f)
            up = h + self.y[layer - 1] if self.skip and layer else h
            if self.norm:
                up = up - up.mean()
                spread = (up.square().mean() + NORM_EPS).sqrt()
                self.spread[layer][place].copy_(spread)
                up = up / spread
            self.y[layer].copy_(up)
            self.after[layer][place].copy_(up)
        self.read[place].copy_(self.byte[0])
        out = self.y[self.outs[0]] @ self.Wo[0]
        for Wo, layer in zip(self.Wo[1:], self.outs[1:]):
            out = out + self.y[layer] @ Wo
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
        """One step of AdamW on the losses of the `every` bytes held (their mean), and the traces moved on over
        them."""
        self.updates += 1
        self.size.fill_(self.rate() / (1 - self.beta1 ** self.updates))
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
        T, L, n, kb = self.every, self.layers, self.hidden, self.fan_below
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T
        # up[l]: (T, n), the gradient of each byte's loss in what layer l handed up at that byte: from the scores
        # first, then from the layer above. g[l]: the same in layer l's state at that byte.
        up: list[Tensor] = [torch.zeros(T, n, device=wrong.device) for _ in range(L)]
        g: list[Tensor] = list(up)
        grad_Wo: list[Tensor] = []
        for Wo, layer in zip(self.Wo, self.outs):
            up[layer] = wrong @ Wo.t()
            grad_Wo.append(self.after[layer].t() @ wrong)
        uz: list[Tensor] = [(1 - f) * (1 - z * z) for z, f in zip(self.value, self.gate)]      # a weight of z,
        uf: list[Tensor] = [(h - z) * f * (1 - f) for h, z, f in zip(self.before, self.value, self.gate)]  # of f
        for layer in range(L - 1, -1, -1):
            summed = up[layer]                                             # in h + y below: back through the norm
            if self.norm:
                y = self.after[layer]
                summed = (summed - summed.mean(1, keepdim=True) - y * (summed * y).mean(1, keepdim=True))
                summed = summed / self.spread[layer]
            g[layer] = summed
            if layer:
                through = (uz[layer][:, :, None] * self.W[layer][:, :kb]
                           + uf[layer][:, :, None] * self.V[layer][:, :kb])
                down = (summed[:, :, None] * through).reshape(T, -1)       # (T, n kb): to each unit read below
                below = up[layer - 1].index_add(1, self.idx[layer][:, :kb].reshape(-1), down)
                up[layer - 1] = below + summed if self.skip else below
        grads: list[Tensor] = []
        traces = iter(self.traces)
        for layer in range(L):
            W, V, idx, gl = self.W[layer], self.V[layer], self.idx[layer], g[layer]
            own_W = W.gather(1, self.own_column[layer]).squeeze(1) * self.reads_itself[layer]
            own_V = V.gather(1, self.own_column[layer]).squeeze(1) * self.reads_itself[layer]
            a = self.gate[layer] + uz[layer] * own_W + uf[layer] * own_V   # a state into its own next state
            if layer == 0:
                # the tables: once for all T bytes (see the top of rnn-eprop's file)
                eE, eW, eb, eG, eV, ec = (next(traces) for _ in range(6))
                D = a.cumprod(0)
                S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
                back = [gl[-1]]
                for t in range(T - 2, -1, -1):
                    back.append(torch.addcmul(gl[t], a[t + 1], back[-1]))
                back.reverse()
                B = torch.stack(back)
                grad_E = self.table(eE, uz[0], gl, D, S, B)
                grad_G = self.table(eG, uf[0], gl, D, S, B)
            else:
                eW, eb, eV, ec = (next(traces) for _ in range(4))
            # the others: byte by byte
            grad_W, grad_b = torch.zeros_like(W), torch.zeros_like(self.b[layer])
            grad_V, grad_c = torch.zeros_like(V), torch.zeros_like(self.c[layer])
            for t in range(T):
                if layer == 0:
                    x = self.before[0][t][idx]
                else:
                    x = torch.cat([self.after[layer - 1][t], self.before[layer][t]])[idx]
                eW.mul_(a[t][:, None]).addcmul_(uz[layer][t][:, None], x)
                grad_W.addcmul_(eW, gl[t][:, None])
                eV.mul_(a[t][:, None]).addcmul_(uf[layer][t][:, None], x)
                grad_V.addcmul_(eV, gl[t][:, None])
                eb.mul_(a[t]).add_(uz[layer][t])
                grad_b.addcmul_(eb, gl[t])
                ec.mul_(a[t]).add_(uf[layer][t])
                grad_c.addcmul_(ec, gl[t])
            rest = [grad_W, grad_b, grad_V, grad_c]
            grads += [grad_E, rest[0], rest[1], grad_G, rest[2], rest[3]] if layer == 0 else rest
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
        """Per byte of the stream, as the parent (the wiring changes which units are read, not how many): for
        each layer, with K the places a unit reads, the state moved on and the traces of W and V with their
        gradients, 13 n K; for each layer the scores are read from, three products of n x 256; for each layer
        above 0, the gradient passed down, 4 n fan_below; and once in `every` bytes about 5 passes over each of
        the two tables and a step of AdamW at about 8 operations a weight. The sum and the norm, there and back,
        are about 12 n a layer."""
        n, L = self.hidden, self.layers
        reads = sum(idx.shape[1] for idx in self.idx)
        weights = sum(p.numel() for p in self.weights)
        each = 13 * n * reads + 6 * n * VALUES * len(self.outs) + 4 * n * self.fan_below * (L - 1)
        each += 12 * n * L * (self.skip or self.norm)
        return dict(flops_per_byte=each + (10 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second, traces=self.traces, idx=self.idx,
                    h=self.h, y=self.y, before=self.before, value=self.value, gate=self.gate, after=self.after,
                    spread=self.spread, read=self.read, scores=self.scores, came=self.came, updates=self.updates,
                    at=self.at)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'traces', 'idx', 'h', 'y', 'before', 'value', 'gate', 'after',
                     'spread'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at = state['updates'], state['at']
        self.logits.copy_(self.scores[self.at])
