"""`rnn-eprop-stack-vocab-bptt` with forward calibration: one learned scale on the scores, stepped on every token.

The net, its tokens, the falling rate, AdamW and the rule (truncated backpropagation through time) are the
parent's (see its algorithm.py), and the weights learn exactly as there, from the scores as the net gives them.
What is new is `rnn-eprop-stack-bptt-cal`'s, here on tokens: between the net and the bet stands

    shown = softplus(a) * scores        softplus(a) is 1 at the start

and when the next token has come, a takes one step of Adam on that token's loss under `shown` (over the tokens
that stand for something), before anything else is done with the token. The gradient of that step ends at the
scores. After Bornschein, Li and Hutter (arXiv 2210.07931). With `cal_lr: 0` this is the parent.
"""
import heapq
import math
from typing import Any, Optional
import torch
from torch import Tensor

BYTES: int = 256                                                           # the tokens that are single bytes
EPS: float = 1e-8                                                          # AdamW's
START: int = 0                                                             # stands before the first token
ONE: float = math.log(math.e - 1)                                          # softplus(ONE) is 1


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
    per change of the weights, and how far back the gradient reaches. grow, merges, longest: every `grow` tokens,
    `merges` new tokens, of `longest` bytes at most. rate: the bytes a token is taken to have, for cost() and for
    the fall of lr. lr, beta1, beta2: AdamW's. decay: the bytes after which lr has fallen to lr / sqrt(2) (0: it
    does not fall). warmup: the changes over which lr rises from 0 (0: none). clip: the gradient's largest norm.
    cal_lr: the step of the scale on the scores (0: no scale). graph: on a GPU, record the work of one token and
    play it back."""
    def __init__(self, device: str, *, vocabulary: int = 4096, hidden: int = 1024, layers: int = 4, fan_in: int = 64,
                 fan_below: int = 64, rank: int = 256, gate_bias: float = 0.0, every: int = 16, grow: int = 256,
                 merges: int = 4, longest: int = 16, rate: float = 2.5, lr: float = 3e-4, beta1: float = 0.9,
                 beta2: float = 0.999, decay: float = 0.0, warmup: int = 0, clip: float = 1.0,
                 cal_lr: float = 1e-2, graph: bool = True) -> None:
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be {BYTES} or more, not {vocabulary}')
        if not 1 <= fan_in <= hidden or not 1 <= fan_below <= hidden:
            raise ValueError(f'fan_in ({fan_in}) and fan_below ({fan_below}) must be from 1 to hidden ({hidden})')
        if every < 1 or layers < 1:
            raise ValueError(f'every ({every}) and layers ({layers}) must be 1 or more')
        if decay < 0 or cal_lr < 0:
            raise ValueError(f'decay ({decay}) and cal_lr ({cal_lr}) must be 0 or more')
        n, k, T, L, V = hidden, fan_in, every, layers, vocabulary
        self.vocabulary, self.hidden, self.layers, self.fan_in, self.fan_below = V, n, L, k, fan_below
        self.rank, self.every = rank, T
        self.grow, self.merges, self.longest, self.rate_bytes = grow, merges, longest, rate
        self.lr, self.decay, self.warmup, self.clip, self.cal_lr = lr, float(decay), warmup, clip, cal_lr
        # A layer above 0 reads from the layer under it (now) and itself (a token ago), laid end to end: a place
        # under n is a unit below, a place from n on is a unit of its own.
        self.idx: list[Tensor] = []                                        # (n, K): the places each unit reads
        self.W: list[Tensor] = []
        self.b: list[Tensor] = []
        self.V: list[Tensor] = []                                          # the gates' weights
        self.c: list[Tensor] = []                                          # and bias
        for layer in range(L):
            if layer == 0:
                idx = pattern(n, k).to(device)
                self.E: Tensor = (torch.randn(V, n) * 0.5).to(device)
                self.G: Tensor = torch.zeros(V, n, device=device)          # the gates' table
            else:
                idx = torch.cat([pattern(n, fan_below), pattern(n, k) + n], 1).to(device)
            K = idx.shape[1]
            self.idx.append(idx)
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
        self.sums: Tensor = torch.zeros(V, n, device=device)               # where equal rows' gradients are added up
        # AdamW's, written out (adamw) so that a change of the weights can be recorded.
        self.beta1, self.beta2 = beta1, beta2
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr as it stands, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(V, device=device)
        self.updates: int = 0
        # The scale on the scores is softplus(cal[0]); cal[1] and cal[2] are Adam's two means of its gradient,
        # cal[3] the steps it has taken.
        self.cal: Tensor = torch.tensor([ONE, 0.0, 0.0, 0.0], device=device)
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
        # What one token's work reads and writes, at fixed places in memory: the token, the scores as the net
        # gives them, and the scores the bet is made with.
        self.token: Tensor = torch.full((1,), START, dtype=torch.long, device=device)
        self.logits: Tensor = torch.zeros(V, device=device)
        self.shown: Tensor = torch.zeros(V, device=device)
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
            # weights stay as they are; what the trial runs did to the rest is put back to where it began.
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
            for held in (*self.h, *self.before, *self.value, *self.gate, *self.after, self.scores, self.sums,
                         *self.first, *self.second, self.logits, self.shown, self.cal):
                held.zero_()
            self.cal[0] = ONE
        self.step(torch.tensor(START, device=device))

    def calibrate(self) -> None:
        """One step of Adam for the scale, on the loss of the token in `token` under the scores last shown, over
        the tokens that stand for something. The gradient ends at the scores."""
        wrong = torch.softmax(self.shown.masked_fill(~self.stands, -math.inf), -1)
        wrong[self.token] -= 1.0
        grad = (wrong * self.logits).sum() * torch.sigmoid(self.cal[0])    # d loss / d cal[0]
        self.cal[3] += 1.0
        self.cal[1].lerp_(grad, 0.1)
        self.cal[2].lerp_(grad * grad, 0.001)
        first = self.cal[1] / (1 - torch.pow(0.9, self.cal[3]))
        second = self.cal[2] / (1 - torch.pow(0.999, self.cal[3]))
        self.cal[0] -= self.cal_lr * first / (second.sqrt() + EPS)

    def one(self, place: int) -> None:
        """With the token in `token`: step the scale on it, move every layer's state on by it, into `place`, and
        score the next token."""
        if self.cal_lr:
            self.calibrate()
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
        if self.cal_lr:
            self.shown.copy_(torch.nn.functional.softplus(self.cal[0]) * self.logits)
        else:
            self.shown.copy_(self.logits)

    def step(self, token: Tensor) -> None:
        """Move the state on by a token, into place `at`; the scores for the token after it are then in `shown`.
        They are made here and not in predict: the weights do not change between the two."""
        self.token.copy_(token)                                            # not fill_, which waits for the GPU
        if self.recorded:
            self.recorded[self.at].replay()
        else:
            self.one(self.at)

    def predict(self) -> Tensor:
        return self.shown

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
            self.shown[new] = self.shown[first]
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
        """One step of AdamW on the losses of the `every` tokens held (their mean)."""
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

    def gradients(self) -> list[Tensor]:
        """The gradient of the mean loss of the tokens held (under the scores as the net gave them) in every
        weight, in the order of `weights`: back through the tokens from the last to the first, and at each token
        down the layers from the top. Of the two tables, a row for each token read (equal rows equal: the sum)."""
        T, L, n = self.every, self.layers, self.hidden
        wrong = torch.softmax(self.scores.masked_fill(~self.stands, -math.inf), -1)
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T                                                         # the gradient of the loss in the scores
        back = wrong @ self.Q.t()                                          # (T, rank)
        grad_P, grad_Q = self.after[-1].t() @ back, (self.after[-1] @ self.P).t() @ wrong
        top = back @ self.P.t()                                            # (T, n): in the top layer's state
        grad_W = [torch.zeros_like(W) for W in self.W]
        grad_b = [torch.zeros_like(b) for b in self.b]
        grad_V = [torch.zeros_like(V) for V in self.V]
        grad_c = [torch.zeros_like(c) for c in self.c]
        # carry[l]: the gradient in layer l's state before the token being worked on, from the tokens after it
        carry: list[Tensor] = [torch.zeros(n, device=wrong.device) for _ in range(L)]
        dz0: list[Tensor] = []                                             # layer 0's, token by token, for the tables
        df0: list[Tensor] = []
        for t in range(T - 1, -1, -1):
            d = top[t] + carry[L - 1]
            for layer in range(L - 1, -1, -1):
                z, f, idx = self.value[layer][t], self.gate[layer][t], self.idx[layer]
                dz = d * (1 - f) * (1 - z * z)                             # in what goes into the tanh
                df = d * (self.before[layer][t] - z) * f * (1 - f)         # and into the gate
                if layer == 0:
                    x = self.before[0][t][idx]
                else:
                    x = torch.cat([self.after[layer - 1][t], self.before[layer][t]])[idx]
                grad_W[layer].addcmul_(dz[:, None], x)
                grad_V[layer].addcmul_(df[:, None], x)
                grad_b[layer].add_(dz)
                grad_c[layer].add_(df)
                passed = (dz[:, None] * self.W[layer] + df[:, None] * self.V[layer]).reshape(-1)   # to what was read
                if layer == 0:
                    carry[0] = (d * f).index_add(0, idx.reshape(-1), passed)
                    dz0.append(dz)
                    df0.append(df)
                else:
                    both = torch.zeros(2 * n, device=d.device).index_add(0, idx.reshape(-1), passed)
                    carry[layer] = d * f + both[n:]
                    d = both[:n] + carry[layer - 1]                        # the layer under it, at this token
        dz0.reverse()
        df0.reverse()
        grad_E = self.summed(self.read, torch.stack(dz0))
        grad_G = self.summed(self.read, torch.stack(df0))
        grads: list[Tensor] = [grad_E, grad_W[0], grad_b[0], grad_G, grad_V[0], grad_c[0]]
        for layer in range(1, L):
            grads += [grad_W[layer], grad_b[layer], grad_V[layer], grad_c[layer]]
        return [*grads, grad_P, grad_Q, wrong.sum(0)]

    def change(self) -> None:
        """The work of update: the gradients of the tokens held, the weights changed."""
        rows = self.read
        once = ((rows[:, None] == rows[None, :]).float().tril(-1).sum(1) == 0).float()     # 1 at a row's first place
        self.adamw(self.gradients(), rows, once)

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
        """Per byte of the stream, taking a token to be `rate` bytes, as the parent. Per token: for each layer,
        with K the places a unit reads, 12 n K; the scores and the gradient through them, three products of
        n x rank and three of rank x V, and some passes over the V scores; the scale adds a softmax and two passes
        over them. And once in `every` tokens: the two tables' rows read, about 30 passes each, and a step of AdamW
        on the rest at about 8 operations a weight. Counting pairs and making tokens, in Python, is not counted."""
        n, r, V = self.hidden, self.rank, self.vocabulary
        reads = sum(idx.shape[1] for idx in self.idx)
        rest = sum(p.numel() for i, p in enumerate(self.weights) if i not in (0, 3))
        each = 12 * n * reads + 6 * (n * r + r * V) + 8 * V + (6 * V if self.cal_lr else 0)
        once = 2 * 30 * n * self.every + 8 * rest
        return dict(flops_per_byte=(each + once / self.every) / self.rate_bytes)

    def state_dict(self) -> dict[str, Any]:
        """Everything a run is carried on from. The tokens' bytes are kept as text, a byte the character of the same
        number; the counts of pairs as a list, in the order they were first seen, which decides between equals."""
        return dict(weights=self.weights, first=self.first, second=self.second, idx=self.idx, h=self.h,
                    before=self.before, value=self.value, gate=self.gate, after=self.after, read=self.read,
                    scores=self.scores, came=self.came, stands=self.stands, updates=self.updates, at=self.at,
                    cal=self.cal, shown=self.shown,
                    pieces=[piece.decode('latin-1') for piece in self.pieces[BYTES:]],
                    pairs=[[first, second, count] for (first, second), count in self.pairs.items()],
                    last=self.last, seen=self.seen)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second', 'idx', 'h', 'before', 'value', 'gate', 'after'):
            for held, saved in zip(getattr(self, name), state[name]):      # in place: the recordings hold them
                held.copy_(saved)
        for name in ('read', 'scores', 'came', 'stands', 'cal', 'shown'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at, self.last, self.seen = state['updates'], state['at'], state['last'], state['seen']
        self.logits.copy_(self.scores[self.at])
        self.pieces = [bytes([b]) for b in range(BYTES)] + [piece.encode('latin-1') for piece in state['pieces']]
        self.known = set(self.pieces)
        self.pairs = {(int(first), int(second)): float(count) for first, second, count in state['pairs']}
