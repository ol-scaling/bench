"""`rnn-eprop-stack-decay` on tokens it makes itself: the stack of gated layers, with `rnn-eprop-vocab-fast`'s tokens.

The net, the rule and the falling rate are `rnn-eprop-stack-decay`'s (see its algorithm.py): layers of gated units,
a trace for each weight through time within its layer, the gradient of the current token's loss passed down through
the layers at the current token. The tokens are `rnn-eprop-vocab-fast`'s (see that file): made from the stream by
merging the pairs that come most often, a new token starting as a copy of its halves.

What changes where the two meet:

The two tables (a row a token, for the value and for the gate of layer 0) have `vocabulary` rows, not 256. A trace
is kept for the last `keep` rows read only, and only those rows and the rows just read are changed, each with its
own AdamW moments; equal rows get the sum of their gradients and one step.

The scores go through `rank` numbers (the top layer's state times P, times Q), since a product of units by tokens
would be most of the work.

The rate falls with the bytes read, taken as tokens times `rate`.
"""
import heapq
import math
from typing import Any, Optional
import torch
from torch import Tensor

BYTES: int = 256                                                           # the tokens that are single bytes
EPS: float = 1e-8                                                          # AdamW's
START: int = 0                                                             # stands before the first token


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
    """vocabulary: the most tokens (256: bytes only, none made). hidden: the units of a layer. layers: how many.
    fan_in: the units of its own layer each unit reads. fan_below: the units of the layer under it each unit above
    layer 0 reads. rank: the numbers the scores go through. gate_bias: where the gates' bias starts. every: tokens
    per change of the weights. keep: the rows of the tables whose traces are kept. grow, merges, longest: every
    `grow` tokens, `merges` new tokens, of `longest` bytes at most. rate: the bytes a token is taken to have, for
    cost() and for the fall of lr. lr, beta1, beta2: AdamW's. decay: the bytes after which lr has fallen to
    lr / sqrt(2) (0: it does not fall). warmup: the changes over which lr rises from 0 (0: none). clip: the
    gradient's largest norm. graph: on a GPU, record the work of one token and play it back."""
    def __init__(self, device: str, *, vocabulary: int = 4096, hidden: int = 1024, layers: int = 4, fan_in: int = 64,
                 fan_below: int = 64, rank: int = 256, gate_bias: float = 0.0, every: int = 16, keep: int = 512,
                 grow: int = 256, merges: int = 4, longest: int = 16, rate: float = 2.5, lr: float = 3e-4,
                 beta1: float = 0.9, beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0,
                 graph: bool = True) -> None:
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be {BYTES} or more, not {vocabulary}')
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if every < 1 or layers < 1 or keep < 1:
            raise ValueError(f'every ({every}), layers ({layers}) and keep ({keep}) must be 1 or more')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        n, k, T, L, V = hidden, fan_in, every, layers, vocabulary
        self.vocabulary, self.hidden, self.layers, self.fan_in, self.fan_below = V, n, L, k, fan_below
        self.rank, self.every, self.keep = rank, T, keep
        self.grow, self.merges, self.longest, self.rate_bytes = grow, merges, longest, rate
        self.lr, self.decay, self.warmup, self.clip = lr, float(decay), warmup, clip
        units = torch.arange(n, device=device)[:, None]
        # A layer above 0 reads from the layer under it (now) and itself (a token ago), laid end to end: a place
        # under n is a unit below, a place from n on is a unit of its own.
        self.idx: list[Tensor] = []                                        # (n, K): the places each unit reads
        self.own_column: list[Tensor] = []                                 # (n, 1): where it reads itself, 0 if nowhere
        self.reads_itself: list[Tensor] = []                               # (n,): 1 where it does
        self.W: list[Tensor] = []
        self.b: list[Tensor] = []
        self.V: list[Tensor] = []                                          # the gates' weights
        self.c: list[Tensor] = []                                          # and bias
        for layer in range(L):
            if layer == 0:
                idx = pattern(n, k).to(device)
                own = idx == units
                self.E: Tensor = (torch.randn(V, n) * 0.5).to(device)
                self.G: Tensor = torch.zeros(V, n, device=device)          # the gates' table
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
        self.P: Tensor = (torch.randn(n, rank) / math.sqrt(n)).to(device)
        self.Q: Tensor = (torch.randn(rank, V) * 0.1 / math.sqrt(rank)).to(device)
        self.bo: Tensor = torch.zeros(V, device=device)
        # The weights in one order: layer 0 with its tables (places 0 and 3), then the rest, then the scores'.
        self.weights: list[Tensor] = [self.E, self.W[0], self.b[0], self.G, self.V[0], self.c[0]]
        for layer in range(1, L):
            self.weights += [self.W[layer], self.b[layer], self.V[layer], self.c[layer]]
        self.weights += [self.P, self.Q, self.bo]
        # The traces of all but the tables' and the scores': W, b, V, c of each layer.
        self.traces: list[Tensor] = [torch.zeros_like(p) for layer in range(L)
                                     for p in (self.W[layer], self.b[layer], self.V[layer], self.c[layer])]
        self.kept_rows: Tensor = torch.zeros(keep, dtype=torch.long, device=device)    # the last rows read,
        self.kept_E: Tensor = torch.zeros(keep, n, device=device)                      # and their traces
        self.kept_G: Tensor = torch.zeros(keep, n, device=device)
        self.sums: Tensor = torch.zeros(V, n, device=device)               # where equal rows' gradients are added up
        # AdamW's, written out (adamw) so that a change of the weights can be recorded.
        self.beta1, self.beta2 = beta1, beta2
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr as it stands, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(V, device=device)
        self.updates: int = 0
        self.h: list[Tensor] = [torch.zeros(n, device=device) for _ in range(L)]     # the state, a layer each
        # The tokens since the weights last changed, one place each. For each layer: its state before the token
        # was read, the new value and the gate the token gave, its state after. And the token, the scores given
        # after it, and the token that then came.
        self.before: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.value: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.gate: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.after: list[Tensor] = [torch.zeros(T, n, device=device) for _ in range(L)]
        self.read: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.scores: Tensor = torch.zeros(T, V, device=device)
        self.came: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.at: int = 0                                                   # the place being filled
        # What one token's work reads and writes, at fixed places in memory: the token and the scores.
        self.token: Tensor = torch.full((1,), START, dtype=torch.long, device=device)
        self.logits: Tensor = torch.zeros(V, device=device)
        # The tokens: what each stands for, which there are, and how often one has followed another of late.
        self.pieces: list[bytes] = [bytes([b]) for b in range(BYTES)]
        self.known: set[bytes] = set(self.pieces)
        self.stands: Tensor = torch.zeros(V, dtype=torch.bool, device=device)
        self.stands[:BYTES] = True
        self.pairs: dict[tuple[int, int], float] = {}
        self.last: int = START
        self.seen: int = 0
        self.recorded: list[Any] = []                                      # one token's work, for each place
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
                         self.kept_rows, self.kept_E, self.kept_G, self.sums, *self.first, *self.second):
                held.zero_()
        self.step(torch.tensor(START, device=device))

    def one(self, place: int) -> None:
        """Move every layer's state on by the token in `token`, into `place`, and score the next token."""
        for layer in range(self.layers):
            h = self.h[layer]
            self.before[layer][place].copy_(h)
            if layer == 0:
                x = h[self.idx[0]]
                z = torch.tanh(self.E.index_select(0, self.token)[0] + (self.W[0] * x).sum(1) + self.b[0])
                f = torch.sigmoid(self.G.index_select(0, self.token)[0] + (self.V[0] * x).sum(1) + self.c[0])
            else:
                x = torch.cat([self.h[layer - 1], h])[self.idx[layer]]     # the layer under it has moved on already
                z = torch.tanh((self.W[layer] * x).sum(1) + self.b[layer])
                f = torch.sigmoid((self.V[layer] * x).sum(1) + self.c[layer])
            h.copy_(f * h + (1 - f) * z)
            self.value[layer][place].copy_(z)
            self.gate[layer][place].copy_(f)
            self.after[layer][place].copy_(h)
        self.read[place].copy_(self.token[0])
        self.logits.copy_((self.h[-1] @ self.P) @ self.Q + self.bo)
        self.scores[place].copy_(self.logits)

    def step(self, token: Tensor) -> None:
        """Move the state on by a token, into place `at`; the scores for the token after it are then in `logits`.
        They are made here and not in predict: the weights do not change between the two."""
        self.token.copy_(token)                                            # not fill_, which waits for the GPU
        if self.recorded:
            self.recorded[self.at].replay()
        else:
            self.one(self.at)

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, token: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        self.came[self.at] = token
        self.at += 1
        if self.at == self.every:
            self.update()
            self.at = 0
        self.step(token)
        value = int(token)
        pair = (self.last, value)
        self.pairs[pair] = self.pairs.get(pair, 0.0) + 1.0
        self.last, self.seen = value, self.seen + 1
        if self.seen % self.grow == 0 and len(self.pieces) < self.vocabulary:
            return self.make()
        return None

    def make(self) -> list[tuple[int, Optional[bytes]]]:
        """New tokens of the pairs that came most often, and the counts faded. A new token is read as its second
        half was (the tables' rows) and expected where its first half was (the scores')."""
        made: list[tuple[int, Optional[bytes]]] = []
        for first, second in heapq.nlargest(4 * self.merges, self.pairs, key=self.pairs.__getitem__):
            whole = self.pieces[first] + self.pieces[second]
            if len(made) == self.merges or len(self.pieces) == self.vocabulary:
                break
            if len(whole) > self.longest or whole in self.known:
                continue
            new = len(self.pieces)
            self.pieces.append(whole)
            self.known.add(whole)
            self.stands[new] = True
            self.E[new], self.G[new] = self.E[second], self.G[second]
            self.Q[:, new], self.bo[new] = self.Q[:, first], self.bo[first]
            self.logits[new] = self.logits[first]                          # the scores already made: as its first half
            self.scores[self.at, new] = self.logits[first]
            del self.pairs[(first, second)]
            made.append((new, whole))
        self.pairs = {pair: 0.9 * count for pair, count in self.pairs.items() if 0.9 * count >= 0.5}
        return made

    def rate(self) -> float:
        """The learning rate as it stands: lr, warmed up, and fallen by the bytes read so far (tokens times
        `rate`)."""
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        read = self.updates * self.every * self.rate_bytes
        fallen = 1.0 / math.sqrt(1.0 + read / self.decay) if self.decay else 1.0
        return self.lr * warm * fallen

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` tokens held (their mean), and the traces moved on over
        them."""
        self.updates += 1
        self.size.fill_(self.rate() / (1 - self.beta1 ** self.updates))
        self.debias.fill_(math.sqrt(1 - self.beta2 ** self.updates))
        if self.recorded_change is None:
            self.change()
        else:
            self.recorded_change.replay()

    def summed(self, rows: Tensor, each: Tensor) -> Tensor:
        """(R, n): for each of `rows`, the sum of `each` over the places with the same row."""
        self.sums.index_copy_(0, rows, torch.zeros_like(each))
        self.sums.index_add_(0, rows, each)
        return self.sums.index_select(0, rows)

    def change(self) -> None:
        """The work of update: the gradients of the tokens held, the traces moved on, the weights changed."""
        T, L, n, kb = self.every, self.layers, self.hidden, self.fan_below
        wrong = torch.softmax(self.scores.masked_fill(~self.stands, -math.inf), -1)
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T                                                         # the gradient of the loss in the scores
        back = wrong @ self.Q.t()                                          # (T, rank)
        grad_P, grad_Q = self.after[-1].t() @ back, (self.after[-1] @ self.P).t() @ wrong
        # g[l]: (T, n), the gradient of each token's loss in layer l's state at that token. From the scores first,
        # then from the top down what each layer passes to the one under it.
        g: list[Tensor] = [torch.zeros(T, n, device=wrong.device) for _ in range(L)]
        g[L - 1] = back @ self.P.t()
        uz: list[Tensor] = [(1 - f) * (1 - z * z) for z, f in zip(self.value, self.gate)]      # a weight of z,
        uf: list[Tensor] = [(h - z) * f * (1 - f) for h, z, f in zip(self.before, self.value, self.gate)]  # of f
        for layer in range(L - 1, 0, -1):
            through = uz[layer][:, :, None] * self.W[layer][:, :kb] + uf[layer][:, :, None] * self.V[layer][:, :kb]
            down = (g[layer][:, :, None] * through).reshape(T, -1)         # (T, n kb): to each unit read below
            g[layer - 1] = g[layer - 1].index_add(1, self.idx[layer][:, :kb].reshape(-1), down)
        grads: list[Tensor] = []
        traces = iter(self.traces)
        rows = torch.cat([self.kept_rows, self.read])                      # the tables' rows: kept, then just read
        for layer in range(L):
            W, V, idx, gl = self.W[layer], self.V[layer], self.idx[layer], g[layer]
            own_W = W.gather(1, self.own_column[layer]).squeeze(1) * self.reads_itself[layer]
            own_V = V.gather(1, self.own_column[layer]).squeeze(1) * self.reads_itself[layer]
            a = self.gate[layer] + uz[layer] * own_W + uf[layer] * own_V   # a state into its own next state
            eW, eb, eV, ec = (next(traces) for _ in range(4))
            if layer == 0:
                # the tables: once for all T tokens (see the top of rnn-eprop's file), a gradient for each row
                D = a.cumprod(0)
                S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
                back0 = [gl[-1]]
                for t in range(T - 2, -1, -1):
                    back0.append(torch.addcmul(gl[t], a[t + 1], back0[-1]))
                back0.reverse()
                B = torch.stack(back0)
                past = (D * gl).sum(0)
                grad_E = self.summed(rows, torch.cat([self.kept_E * past, uz[0] * B]))
                grad_G = self.summed(rows, torch.cat([self.kept_G * past, uf[0] * B]))
                self.kept_E.copy_(torch.cat([self.kept_E * D[-1], uz[0] * S])[-self.keep:])
                self.kept_G.copy_(torch.cat([self.kept_G * D[-1], uf[0] * S])[-self.keep:])
                self.kept_rows.copy_(rows[-self.keep:])
            # the others: token by token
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
        once = ((rows[:, None] == rows[None, :]).float().tril(-1).sum(1) == 0).float()     # 1 at a row's first place
        self.adamw([*grads, grad_P, grad_Q, wrong.sum(0)], rows, once)

    def adamw(self, grads: list[Tensor], rows: Tensor, once: Tensor) -> None:
        """A step of AdamW (no weight decay) on the gradients clipped as a whole to the norm `clip`; of the two
        tables (places 0 and 3), on `rows` only, whose gradients come a row each (equal rows equal), counted in the
        norm where `once` is 1."""
        squares = [((gr * gr).sum(1) * once).sum() if i in (0, 3) else (gr * gr).sum() for i, gr in enumerate(grads)]
        scale = torch.clamp(self.clip / (torch.stack(squares).sum().sqrt() + 1e-6), max=1.0)
        for i, (p, gr, m, v) in enumerate(zip(self.weights, grads, self.first, self.second)):
            gr = gr * scale
            if i in (0, 3):
                m_rows = m.index_select(0, rows).lerp_(gr, 1 - self.beta1)
                v_rows = v.index_select(0, rows).mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
                moved = p.index_select(0, rows) - self.size * (m_rows / (v_rows.sqrt() / self.debias).add_(EPS))
                m.index_copy_(0, rows, m_rows)
                v.index_copy_(0, rows, v_rows)
                p.index_copy_(0, rows, moved)
            else:
                m.lerp_(gr, 1 - self.beta1)
                v.mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
                p.sub_(self.size * (m / (v.sqrt() / self.debias).add_(EPS)))

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, taking a token to be `rate` bytes. Per token, as the parent: for each layer,
        with K the places a unit reads, the state moved on and the traces of W and V with their gradients, 13 n K;
        for each layer above 0, the gradient passed down, 4 n fan_below; the scores and the gradient through them,
        three products of n x rank and three of rank x V at 2 a multiplication and addition. And once in `every`
        tokens: the two tables' rows (`keep` and `every` of them), about 30 passes each, and a step of AdamW on
        the rest at about 8 operations a weight. Counting pairs and making tokens, in Python, is not counted."""
        n, L, r, V = self.hidden, self.layers, self.rank, self.vocabulary
        reads = sum(idx.shape[1] for idx in self.idx)
        rest = sum(p.numel() for i, p in enumerate(self.weights) if i not in (0, 3))
        each = 13 * n * reads + 4 * n * self.fan_below * (L - 1) + 6 * (n * r + r * V)
        once = 2 * 30 * n * (self.keep + self.every) + 8 * rest
        return dict(flops_per_byte=(each + once / self.every) / self.rate_bytes)

    def state_dict(self) -> dict[str, Any]:
        """Everything a run is carried on from. The tokens' bytes are kept as text, a byte the character of the same
        number; the counts of pairs as a list, in the order they were first seen, which decides between equals."""
        return dict(weights=self.weights, first=self.first, second=self.second, traces=self.traces, idx=self.idx,
                    h=self.h, before=self.before, value=self.value, gate=self.gate, after=self.after,
                    read=self.read, scores=self.scores, came=self.came, kept_rows=self.kept_rows,
                    kept_E=self.kept_E, kept_G=self.kept_G, stands=self.stands, updates=self.updates, at=self.at,
                    pieces=[piece.decode('latin-1') for piece in self.pieces[BYTES:]],
                    pairs=[[first, second, count] for (first, second), count in self.pairs.items()],
                    last=self.last, seen=self.seen)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'traces', 'idx', 'h', 'before', 'value', 'gate', 'after'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came', 'kept_rows', 'kept_E', 'kept_G', 'stands'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at, self.last, self.seen = state['updates'], state['at'], state['last'], state['seen']
        self.logits.copy_(self.scores[self.at])
        self.pieces = [bytes([b]) for b in range(BYTES)] + [piece.encode('latin-1') for piece in state['pieces']]
        self.known = set(self.pieces)
        self.pairs = {(int(first), int(second)): float(count) for first, second, count in state['pairs']}
