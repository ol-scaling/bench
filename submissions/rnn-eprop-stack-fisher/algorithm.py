"""`rnn-eprop-stack-decay` with the optimizer's second moment taken from the model, not from the stream.

The net, the rule and the falling rate are the parent's (see its algorithm.py). AdamW divides the gradient by the
root of a running mean of its square. That mean, with the byte that came, is the "empirical" Fisher. The Fisher
that natural gradient and the extended Kalman filter use is the same mean with the next byte drawn from the
model's own prediction (Ollivier, arXiv 1703.00209). Two dials, each of which leaves the parent as it is, to the
bit, when off:

    sampled: for each byte held, a byte is drawn from the scores the model gave, and the gradient of ITS loss
             is what the second moment is made of. It costs a second pass down the layers; the traces are shared.
    root:    off, the step is  lr * m / (v + damp)  instead of  lr * m / (sqrt(v) + eps): a diagonal natural
             gradient, which with lr falling is a diagonal Kalman filter with fading memory.

The draws depend on nothing but a number fixed at the start and the count of updates, so a run repeats exactly.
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
    fall). warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's largest norm. sampled:
    the second moment is of the gradient for bytes drawn from the model. root: divide by the root of the second
    moment (AdamW); if not, by the second moment plus `damp`. graph: on a GPU, record the work of one byte and play
    it back."""
    def __init__(self, device: str, *, hidden: int = 1024, layers: int = 2, fan_in: int = 32, fan_below: int = 32,
                 read_all: bool = False, gate_bias: float = 0.0, every: int = 16, lr: float = 3e-4,
                 beta1: float = 0.9, beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0,
                 sampled: bool = False, root: bool = True, damp: float = 1e-8, graph: bool = True) -> None:
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if every < 1 or layers < 1:
            raise ValueError(f'every ({every}) and layers ({layers}) must be 1 or more')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        if damp <= 0:
            raise ValueError(f'damp must be above 0, not {damp}')
        n, k, T, L = hidden, fan_in, every, layers
        self.hidden, self.layers, self.fan_in, self.fan_below, self.every = n, L, k, fan_below, T
        self.lr, self.decay, self.warmup, self.clip = lr, float(decay), warmup, clip
        self.sampled, self.root, self.damp = sampled, root, damp
        self.outs: list[int] = list(range(L)) if read_all else [L - 1]     # the layers the scores are read from
        units = torch.arange(n, device=device)[:, None]
        # A layer above 0 reads from the layer under it (now) and itself (a byte ago), laid end to end: a place
        # under n is a unit below, a place from n on is a unit of its own.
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
                idx = pattern(n, k).to(device)
                own = idx == units
                self.E: Tensor = (torch.randn(VALUES, n) * 0.5).to(device)
                self.G: Tensor = torch.zeros(VALUES, n, device=device)     # the gates' table
            else:
                idx = torch.cat([pattern(n, fan_below), pattern(n, k) + n], 1).to(device)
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
        self.drawn: Tensor = torch.zeros(T, dtype=torch.long, device=device)         # the bytes drawn from the model
        self.at: int = 0                                                   # the place being filled
        # The draws: a number fixed here, and with it and the count of updates a generator on the CPU. Taken
        # from torch's generator only if draws are made, so that without them the parent's numbers are untouched.
        self.base: int = int(torch.randint(0, 2 ** 31, ())) if sampled else 0
        self.dice: torch.Generator = torch.Generator()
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
            for held in (*self.h, *self.before, *self.value, *self.gate, *self.after, self.scores, *self.traces,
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

    def draw(self) -> None:
        """For each byte held, a byte drawn from the scores the model gave for it, into `drawn`."""
        self.dice.manual_seed(self.base + self.updates)
        chance = torch.rand(self.every, generator=self.dice, dtype=torch.float64).to(self.scores.device)
        upto = torch.softmax(self.scores.double(), -1).cumsum(-1)          # (T, 256): the chance of a byte up to each
        self.drawn.copy_((upto < chance[:, None]).sum(-1).clamp_(max=VALUES - 1))

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` bytes held (their mean), and the traces moved on over
        them."""
        self.updates += 1
        self.size.fill_(self.rate() / (1 - self.beta1 ** self.updates))
        self.debias.fill_(math.sqrt(1 - self.beta2 ** self.updates))
        if self.sampled:
            self.draw()
        if self.recorded_change is None:
            self.change()
        else:
            self.recorded_change.replay()

    def table_grad(self, trace: Tensor, u: Tensor, g: Tensor, D: Tensor, B: Tensor) -> Tensor:
        """A table's gradient over all the bytes held at once. u: (T, n), the direct effect of the row a byte
        read."""
        return (trace * (D * g).sum(0)).index_add_(0, self.read, u * B)

    def back(self, gl: Tensor, a: Tensor) -> Tensor:
        """(T, n): for each byte held, the gradient in the state at that byte of its loss and of all later ones."""
        back = [gl[-1]]
        for t in range(self.every - 2, -1, -1):
            back.append(torch.addcmul(gl[t], a[t + 1], back[-1]))
        back.reverse()
        return torch.stack(back)

    def down(self, wrong: Tensor, through: list[Tensor]) -> list[Tensor]:
        """g[l]: (T, n), the gradient of each byte's loss in layer l's state at that byte. From the scores first,
        then from the top down what each layer passes to the one under it."""
        T, L, n, kb = self.every, self.layers, self.hidden, self.fan_below
        g: list[Tensor] = [torch.zeros(T, n, device=wrong.device) for _ in range(L)]
        for Wo, layer in zip(self.Wo, self.outs):
            g[layer] = wrong @ Wo.t()
        for layer in range(L - 1, 0, -1):
            passed = (g[layer][:, :, None] * through[layer - 1]).reshape(T, -1)      # (T, n kb): to the units below
            g[layer - 1] = g[layer - 1].index_add(1, self.idx[layer][:, :kb].reshape(-1), passed)
        return g

    def change(self) -> None:
        """The work of update: the gradients of the bytes held, the traces moved on, the weights changed. With
        `sampled`, every gradient is made a second time, for the bytes drawn (the names that end in 2)."""
        T, L, kb = self.every, self.layers, self.fan_below
        chances = torch.softmax(self.scores, -1)
        wrong = chances - (self.came[:, None] == self.values).float()      # the gradient of the loss in the scores
        wrong /= T
        uz: list[Tensor] = [(1 - f) * (1 - z * z) for z, f in zip(self.value, self.gate)]      # a weight of z,
        uf: list[Tensor] = [(h - z) * f * (1 - f) for h, z, f in zip(self.before, self.value, self.gate)]  # of f
        through: list[Tensor] = [uz[layer][:, :, None] * self.W[layer][:, :kb]
                                 + uf[layer][:, :, None] * self.V[layer][:, :kb] for layer in range(1, L)]
        g = self.down(wrong, through)
        grad_Wo: list[Tensor] = [self.after[layer].t() @ wrong for layer in self.outs]
        if self.sampled:
            wrong2 = chances - (self.drawn[:, None] == self.values).float()
            wrong2 /= T
            g2 = self.down(wrong2, through)
            grad_Wo2: list[Tensor] = [self.after[layer].t() @ wrong2 for layer in self.outs]
        grads: list[Tensor] = []
        grads2: list[Tensor] = []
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
                B = self.back(gl, a)
                grad_E = self.table_grad(eE, uz[0], gl, D, B)
                grad_G = self.table_grad(eG, uf[0], gl, D, B)
                if self.sampled:
                    B2 = self.back(g2[0], a)
                    grad_E2 = self.table_grad(eE, uz[0], g2[0], D, B2)
                    grad_G2 = self.table_grad(eG, uf[0], g2[0], D, B2)
                eE.mul_(D[-1]).index_add_(0, self.read, uz[0] * S)         # the tables' traces moved on
                eG.mul_(D[-1]).index_add_(0, self.read, uf[0] * S)
            else:
                eW, eb, eV, ec = (next(traces) for _ in range(4))
            # the others: byte by byte
            grad_W, grad_b = torch.zeros_like(W), torch.zeros_like(self.b[layer])
            grad_V, grad_c = torch.zeros_like(V), torch.zeros_like(self.c[layer])
            if self.sampled:
                grad_W2, grad_b2 = torch.zeros_like(W), torch.zeros_like(self.b[layer])
                grad_V2, grad_c2 = torch.zeros_like(V), torch.zeros_like(self.c[layer])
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
                if self.sampled:
                    grad_W2.addcmul_(eW, g2[layer][t][:, None])
                    grad_V2.addcmul_(eV, g2[layer][t][:, None])
                    grad_b2.addcmul_(eb, g2[layer][t])
                    grad_c2.addcmul_(ec, g2[layer][t])
            rest = [grad_W, grad_b, grad_V, grad_c]
            grads += [grad_E, rest[0], rest[1], grad_G, rest[2], rest[3]] if layer == 0 else rest
            if self.sampled:
                rest2 = [grad_W2, grad_b2, grad_V2, grad_c2]
                grads2 += [grad_E2, rest2[0], rest2[1], grad_G2, rest2[2], rest2[3]] if layer == 0 else rest2
        if self.sampled:
            self.adamw([*grads, *grad_Wo, wrong.sum(0)], [*grads2, *grad_Wo2, wrong2.sum(0)])
        else:
            self.adamw([*grads, *grad_Wo, wrong.sum(0)], None)

    def adamw(self, grads: list[Tensor], grads2: list[Tensor] | None) -> None:
        """A step of AdamW (no weight decay), as PyTorch's, on the gradients clipped as a whole to the norm `clip`.
        grads2: if given, the second moment is of these (scaled as the gradients are, to stay in their units).
        Without `root` the step is the first moment over the second moment plus `damp`."""
        norm = torch.stack([torch.linalg.vector_norm(gr) for gr in grads]).norm()
        scale = torch.clamp(self.clip / (norm + 1e-6), max=1.0)
        for i, (p, gr, m, v) in enumerate(zip(self.weights, grads, self.first, self.second)):
            gr = gr * scale
            m.lerp_(gr, 1 - self.beta1)
            of = gr if grads2 is None else grads2[i] * scale
            v.mul_(self.beta2).addcmul_(of, of, value=1 - self.beta2)
            if self.root:
                p.sub_(self.size * (m / (v.sqrt() / self.debias).add_(EPS)))
            else:
                p.sub_(self.size * (m / (v / (self.debias * self.debias)).add_(self.damp)))

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, as the parent: for each layer, with K the places a unit reads, the state moved
        on and the traces of W and V with their gradients, 13 n K; for each layer the scores are read from, three
        products of n x 256; for each layer above 0, the gradient passed down, 4 n fan_below; and once in `every`
        bytes about 5 passes over each of the two tables and a step of AdamW at about 8 operations a weight.
        With `sampled`, the second gradients: 4 n K a layer, two more products of n x 256 for each layer read,
        2 n fan_below for each layer above 0, and 3 more passes over each table."""
        n, L = self.hidden, self.layers
        reads = sum(idx.shape[1] for idx in self.idx)
        weights = sum(p.numel() for p in self.weights)
        each = 13 * n * reads + 6 * n * VALUES * len(self.outs) + 4 * n * self.fan_below * (L - 1)
        once = 10 * VALUES * n + 8 * weights
        if self.sampled:
            each += 4 * n * reads + 4 * n * VALUES * len(self.outs) + 2 * n * self.fan_below * (L - 1)
            once += 6 * VALUES * n
        return dict(flops_per_byte=each + once / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second, traces=self.traces, idx=self.idx,
                    h=self.h, before=self.before, value=self.value, gate=self.gate, after=self.after,
                    read=self.read, scores=self.scores, came=self.came, updates=self.updates, at=self.at,
                    base=self.base)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'traces', 'idx', 'h', 'before', 'value', 'gate', 'after'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at, self.base = state['updates'], state['at'], state['base']
        self.logits.copy_(self.scores[self.at])
