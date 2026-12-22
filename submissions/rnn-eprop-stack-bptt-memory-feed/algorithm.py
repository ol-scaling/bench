"""`rnn-eprop-stack-bptt-memory` with what the memory gave read back into the net, not only into the scores.

The net, the rule (truncated backpropagation through time) and the memory are the parent's (see its algorithm.py):
beside the top layer a matrix M, written by frozen random weights and read by learned ones. With h the top
layer's state at a byte:

    k = K h / |K h|,  v = F h,  M = keep * M + w k v'          K, F, keep frozen; w = sqrt(1 - keep^2)
    q = Q h,  r = q' M                                         Q learned
    scores = h Wo + r Wr + bo                                  Wr learned, 0 at the start

In the parent r reaches the scores and nothing else, so the net cannot compute with what it recalls. Here the top
layer also reads r of the byte before, through a learned matrix R (0 at the start):

    z = tanh(W x + b + R r)        for the top layer; its gate is as before

The gradient is the parent's, with one more path: from what goes into the top layer's tanh at a byte, through R,
into r of the byte before, and from there through that byte's query, key and value into its h. The memory as it
stood before a byte is still a constant, and so is the r that the first byte of a window reads. With `feed:
false` this is the parent.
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


def places(rows: int, n: int, k: int) -> Tensor:
    """(rows, k): for each row, k different units out of n, at random."""
    return torch.stack([torch.randperm(n)[:k] for _ in range(rows)])


class Algorithm:
    """hidden: the units of a layer. layers: how many. fan_in: the units of its own layer each unit reads.
    fan_below: the units of the layer under it each unit above layer 0 reads. gate_bias: where the gates' bias
    starts. every: bytes per change of the weights, and how far back the gradient reaches. lr, beta1, beta2:
    AdamW's. decay: the bytes after which lr has fallen to lr / sqrt(2) (0: it does not fall). warmup: the changes
    over which lr rises from 0 (0: none). clip: the gradient's largest norm. memory: the rows of the memory.
    width: its columns. fan_key, fan_value, fan_query: the units of the top layer a key's row, a value's column
    and a query's row read. slow, slowest: what a row keeps of itself from a byte to the next, the least and the
    most. feed: the top layer reads what the memory gave at the byte before. graph: on a GPU, record the work of
    one byte and play it back."""
    def __init__(self, device: str, *, hidden: int = 1024, layers: int = 2, fan_in: int = 32, fan_below: int = 32,
                 gate_bias: float = 0.0, every: int = 16, lr: float = 3e-4, beta1: float = 0.9,
                 beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0, memory: int = 256,
                 width: int = 64, fan_key: int = 32, fan_value: int = 32, fan_query: int = 64, slow: float = 0.9,
                 slowest: float = 0.999, feed: bool = True, graph: bool = True) -> None:
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if every < 1 or layers < 1:
            raise ValueError(f'every ({every}) and layers ({layers}) must be 1 or more')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        if memory < 1 or width < 1 or not 0 < slow <= slowest <= 1:
            raise ValueError(f'memory ({memory}), width ({width}), slow ({slow}) and slowest ({slowest}) do not fit')
        if not 1 <= max(fan_key, fan_value, fan_query) <= hidden:
            raise ValueError(f'fan_key, fan_value and fan_query must be from 1 to hidden ({hidden})')
        n, k, T, L, S, D = hidden, fan_in, every, layers, memory, width
        self.hidden, self.layers, self.fan_in, self.fan_below, self.every = n, L, k, fan_below, T
        self.lr, self.decay, self.warmup, self.clip = lr, float(decay), warmup, clip
        self.slots, self.width, self.feed = S, D, feed
        # A layer above 0 reads from the layer under it (now) and itself (a byte ago), laid end to end: a place
        # under n is a unit below, a place from n on is a unit of its own.
        self.idx: list[Tensor] = []                                        # (n, K): the places each unit reads
        self.W: list[Tensor] = []
        self.b: list[Tensor] = []
        self.V: list[Tensor] = []                                          # the gates' weights
        self.c: list[Tensor] = []                                          # and bias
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
        self.Wo: Tensor = (torch.randn(n, VALUES) * 0.1 / math.sqrt(n)).to(device)
        self.bo: Tensor = torch.zeros(VALUES, device=device)
        # The weights in one order: layer 0 with its tables, then the rest, then the memory's, then the scores'.
        self.weights: list[Tensor] = [self.E, self.W[0], self.b[0], self.G, self.V[0], self.c[0]]
        for layer in range(1, L):
            self.weights += [self.W[layer], self.b[layer], self.V[layer], self.c[layer]]
        self.key_idx: Tensor = places(S, n, fan_key).to(device)            # (S, fan_key)
        self.value_idx: Tensor = places(D, n, fan_value).to(device)        # (D, fan_value)
        self.query_idx: Tensor = places(S, n, fan_query).to(device)        # (S, fan_query)
        self.K: Tensor = (torch.randn(S, fan_key) / math.sqrt(fan_key)).to(device)
        self.F: Tensor = (torch.randn(D, fan_value) / math.sqrt(fan_value)).to(device)
        # what a row keeps: spread as the radius of a point drawn evenly from a ring (as LRU's)
        ring = torch.sqrt(torch.rand(S) * (slowest ** 2 - slow ** 2) + slow ** 2)
        self.keep: Tensor = ring[:, None].to(device)                       # (S, 1)
        self.write: Tensor = torch.sqrt(1 - self.keep ** 2)                # so that a slow row holds no more
        self.Q: Tensor = (torch.randn(S, fan_query) / math.sqrt(fan_query * S)).to(device)
        self.Wr: Tensor = torch.zeros(D, VALUES, device=device)
        self.R: Tensor = torch.zeros(n, D, device=device)                  # what was read, into the top layer
        self.weights += [self.Q, self.Wr, self.R, self.Wo, self.bo]
        # the memory's wiring and what writes it
        self.frozen: list[Tensor] = [self.key_idx, self.value_idx, self.query_idx, self.K, self.F, self.keep,
                                     self.write]
        self.M: Tensor = torch.zeros(S, D, device=device)                  # the memory
        self.last: Tensor = torch.zeros(D, device=device)                  # what it gave at the byte before
        # and for each byte held: the memory after its write, its key and the key's length, value, query, what
        # was read, and what the top layer read (the byte before's)
        self.held_M: Tensor = torch.zeros(T, S, D, device=device)
        self.key: Tensor = torch.zeros(T, S, device=device)
        self.length: Tensor = torch.zeros(T, 1, device=device)
        self.val: Tensor = torch.zeros(T, D, device=device)
        self.query: Tensor = torch.zeros(T, S, device=device)
        self.got: Tensor = torch.zeros(T, D, device=device)
        self.fed: Tensor = torch.zeros(T, D, device=device)
        self.remembered: list[Tensor] = [self.M, self.last, self.held_M, self.key, self.length, self.val,
                                         self.query, self.got, self.fed]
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
            for held in (*self.h, *self.before, *self.value, *self.gate, *self.after, self.scores, *self.first,
                         *self.second, *self.remembered):
                held.zero_()
        self.step(torch.tensor(START, device=device))

    def one(self, place: int) -> None:
        """Move every layer's state on by the byte in `byte`, into `place`, and score the next byte."""
        for layer in range(self.layers):
            h = self.h[layer]
            self.before[layer][place].copy_(h)
            if layer == 0:
                x = h[self.idx[0]]
                into = self.E.index_select(0, self.byte)[0] + (self.W[0] * x).sum(1) + self.b[0]
                f = torch.sigmoid(self.G.index_select(0, self.byte)[0] + (self.V[0] * x).sum(1) + self.c[0])
            else:
                x = torch.cat([self.h[layer - 1], h])[self.idx[layer]]     # the layer under it has moved on already
                into = (self.W[layer] * x).sum(1) + self.b[layer]
                f = torch.sigmoid((self.V[layer] * x).sum(1) + self.c[layer])
            if self.feed and layer == self.layers - 1:
                into = into + self.R @ self.last
            z = torch.tanh(into)
            h.copy_(f * h + (1 - f) * z)
            self.value[layer][place].copy_(z)
            self.gate[layer][place].copy_(f)
            self.after[layer][place].copy_(h)
        self.read[place].copy_(self.byte[0])
        self.fed[place].copy_(self.last)
        top = self.h[-1]
        raw = (self.K * top[self.key_idx]).sum(1)
        length = torch.linalg.vector_norm(raw) + EPS
        key = raw / length
        val = (self.F * top[self.value_idx]).sum(1)
        self.M.mul_(self.keep).addcmul_(self.write * key[:, None], val[None, :])
        query = (self.Q * top[self.query_idx]).sum(1)
        got = query @ self.M
        self.held_M[place].copy_(self.M)
        self.key[place].copy_(key)
        self.length[place].copy_(length)
        self.val[place].copy_(val)
        self.query[place].copy_(query)
        self.got[place].copy_(got)
        self.last.copy_(got)
        self.logits.copy_(top @ self.Wo + got @ self.Wr + self.bo)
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

    def through_memory(self, t: int, d_got: Tensor, grad_Q: Tensor) -> Tensor:
        """From the gradient in what the memory gave at byte t, (D,): the gradient in the top layer's state at
        that byte, (n,), with Q's added to grad_Q. The memory as it stood before the byte is a constant; the
        byte's own query, key and value are not."""
        top, query, key, n = self.after[-1][t], self.query[t], self.key[t], self.hidden
        d_query = self.held_M[t] @ d_got                                   # (S,)
        grad_Q.addcmul_(d_query[:, None], top[self.query_idx])
        # got = query' (kept memory) + (query . write key) val'
        asked = query * self.write[:, 0]
        d_val = (asked * key).sum() * d_got
        d_key = asked * (d_got * self.val[t]).sum()
        d_raw = (d_key - key * (d_key * key).sum()) / self.length[t]
        into = torch.zeros(n, device=d_got.device)
        into.index_add_(0, self.query_idx.reshape(-1), (d_query[:, None] * self.Q).reshape(-1))
        into.index_add_(0, self.key_idx.reshape(-1), (d_raw[:, None] * self.K).reshape(-1))
        into.index_add_(0, self.value_idx.reshape(-1), (d_val[:, None] * self.F).reshape(-1))
        return into

    def gradients(self) -> list[Tensor]:
        """The gradient of the mean loss of the bytes held in every weight, in the order of `weights`: back
        through the bytes from the last to the first, and at each byte down the layers from the top."""
        T, L, n = self.every, self.layers, self.hidden
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T
        top = wrong @ self.Wo.t()                                          # (T, n): in the top layer's state
        d_got = wrong @ self.Wr.t()                                        # (T, D): in what the memory gave
        grad_W = [torch.zeros_like(W) for W in self.W]
        grad_b = [torch.zeros_like(b) for b in self.b]
        grad_V = [torch.zeros_like(V) for V in self.V]
        grad_c = [torch.zeros_like(c) for c in self.c]
        grad_Q, grad_R = torch.zeros_like(self.Q), torch.zeros_like(self.R)
        # carry[l]: the gradient in layer l's state before the byte being worked on, from the bytes after it
        carry: list[Tensor] = [torch.zeros(n, device=wrong.device) for _ in range(L)]
        later = torch.zeros(self.width, device=wrong.device)               # from the byte after, through R
        dz0: list[Tensor] = []                                             # layer 0's, byte by byte, for the tables
        df0: list[Tensor] = []
        for t in range(T - 1, -1, -1):
            d = top[t] + self.through_memory(t, d_got[t] + later, grad_Q) + carry[L - 1]
            for layer in range(L - 1, -1, -1):
                z, f, idx = self.value[layer][t], self.gate[layer][t], self.idx[layer]
                dz = d * (1 - f) * (1 - z * z)                             # in what goes into the tanh
                df = d * (self.before[layer][t] - z) * f * (1 - f)         # and into the gate
                if layer == 0:
                    x = self.before[0][t][idx]
                else:
                    x = torch.cat([self.after[layer - 1][t], self.before[layer][t]])[idx]
                if self.feed and layer == L - 1:
                    grad_R.addcmul_(dz[:, None], self.fed[t][None, :])
                    later = dz @ self.R
                grad_W[layer].addcmul_(dz[:, None], x)
                grad_V[layer].addcmul_(df[:, None], x)
                grad_b[layer].add_(dz)
                grad_c[layer].add_(df)
                back = (dz[:, None] * self.W[layer] + df[:, None] * self.V[layer]).reshape(-1)   # to what was read
                if layer == 0:
                    carry[0] = (d * f).index_add(0, idx.reshape(-1), back)
                    dz0.append(dz)
                    df0.append(df)
                else:
                    both = torch.zeros(2 * n, device=d.device).index_add(0, idx.reshape(-1), back)
                    carry[layer] = d * f + both[n:]
                    d = both[:n] + carry[layer - 1]                        # the layer under it, at this byte
        dz0.reverse()
        df0.reverse()
        grad_E = torch.zeros_like(self.E).index_add_(0, self.read, torch.stack(dz0))
        grad_G = torch.zeros_like(self.G).index_add_(0, self.read, torch.stack(df0))
        grads: list[Tensor] = [grad_E, grad_W[0], grad_b[0], grad_G, grad_V[0], grad_c[0]]
        for layer in range(1, L):
            grads += [grad_W[layer], grad_b[layer], grad_V[layer], grad_c[layer]]
        return [*grads, grad_Q, self.got.t() @ wrong, grad_R, self.after[-1].t() @ wrong, wrong.sum(0)]

    def change(self) -> None:
        """The work of update: the gradients of the bytes held, the weights changed."""
        self.adamw(self.gradients())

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
        """Per byte of the stream. The net's: for each layer, with K the places a unit reads, the state moved
        on, the gradients of W and V and what is passed back to the places read, 12 n K; three products of n x
        256 for the scores; and once in `every` bytes the two tables and a step of AdamW at about 8 operations a
        weight. The memory's, with S rows and D columns: the key and the value made and their gradients passed
        back, 4 (S fan_key + D fan_value); the query, its gradient and what it passes back, 6 S fan_query; the
        memory faded, written, read and read again for the query's gradient, 7 S D; three products of D x 256.
        And with `feed`, three products of n x D: into the top layer, R's gradient, and back through R."""
        n, S, D = self.hidden, self.slots, self.width
        reads = sum(idx.shape[1] for idx in self.idx)
        weights = sum(p.numel() for p in self.weights) - (0 if self.feed else self.R.numel())
        each = 12 * n * reads + 6 * n * VALUES
        each += 4 * (self.K.numel() + self.F.numel()) + 6 * self.Q.numel() + 7 * S * D + 6 * D * VALUES
        if self.feed:
            each += 6 * n * D
        return dict(flops_per_byte=each + (4 * VALUES * n + 8 * weights) / self.every)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second, idx=self.idx, h=self.h,
                    before=self.before, value=self.value, gate=self.gate, after=self.after, read=self.read,
                    scores=self.scores, came=self.came, updates=self.updates, at=self.at, frozen=self.frozen,
                    remembered=self.remembered)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'idx', 'h', 'before', 'value', 'gate', 'after', 'frozen',
                     'remembered'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at = state['updates'], state['at']
        self.logits.copy_(self.scores[self.at])
