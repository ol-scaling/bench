"""rnn-eprop-vocab with its work recorded for the GPU, as rnn-eprop-fast is rnn-eprop recorded.

The net, the tokens and the rule are rnn-eprop-vocab's (see that file): one layer of tanh units stepping once a
token, tokens made from the stream by merging the pairs that come most often, scores through `rank` numbers, e-prop
with the traces of the last `keep` rows of the table.

A token's work there is a dozen small operations issued from Python one by one, the GPU a fifth used. Here, on a
GPU, the operations of one token (the state moved on, kept, and the next scores) are recorded once as a CUDA graph
for each of the `every` places a state is kept in, and played back with one call a token; so is a change of the
weights. A recording holds the memory it was made on, so everything it reads or writes is a fixed tensor written
in place.

Two things are done differently for that, with the same result up to rounding:

The rows of the table. The parent gathers the rows read (some twice) into the different rows there are, a list
whose length varies. Here every place keeps its row: each gets the sum of the gradients of the places with the same
row, so equal rows get equal steps, written once for each; the norm for clipping counts each row once.

A new token's score. The scores are made when the state moves on, before a new token may be made. A new token is
expected where its first half was (the same column of Q, the same bias), so its score is its first half's, and is
set so.

What is not recorded: counting pairs and making tokens, in Python, which need the token as a number and so wait
for the GPU once a token.
"""
import heapq
import math
from typing import Any, Optional
import torch
from torch import Tensor

BYTES: int = 256                                                           # the tokens that are single bytes
START: int = 0                                                             # stands before the first token
EPS: float = 1e-8                                                          # AdamW's


def pattern(n: int, k: int) -> Tensor:
    """(n, k): for each of n units, k different units out of n, at random (as in rnn-eprop)."""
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
    """vocabulary: the most tokens (256: bytes only, none made). hidden: the units. fan_in: the units each reads.
    rank: the numbers the scores go through. every: tokens per change of the weights. keep: the rows of the table
    whose traces are kept. grow, merges, longest: every `grow` tokens, `merges` new tokens, of `longest` bytes at
    most. rate: the bytes a token is taken to have, for cost(). lr, beta1, beta2: AdamW's. warmup: the changes
    over which lr rises from 0 (0: none). clip: the gradient's largest norm. graph: on a GPU, record the work."""
    def __init__(self, device: str, *, vocabulary: int = 4096, hidden: int = 4096, fan_in: int = 128,
                 rank: int = 256, every: int = 16, keep: int = 32, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 2.5, lr: float = 5e-5, beta1: float = 0.9, beta2: float = 0.999,
                 warmup: int = 0, clip: float = 1.0, graph: bool = True) -> None:
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be {BYTES} or more, not {vocabulary}')
        if every < 1:
            raise ValueError(f'every must be 1 or more, not {every}')
        n, k, V, T = hidden, fan_in, vocabulary, every
        self.vocabulary, self.hidden, self.fan_in, self.rank, self.every, self.keep = V, n, k, rank, T, keep
        self.grow, self.merges, self.longest, self.rate = grow, merges, longest, rate
        self.lr, self.beta1, self.beta2, self.warmup, self.clip = lr, beta1, beta2, warmup, clip
        self.idx: Tensor = pattern(n, k).to(device)                        # (n, k): the units each unit reads
        own = self.idx == torch.arange(n, device=device)[:, None]          # where a unit reads itself
        self.own_column: Tensor = own.float().argmax(1)[:, None]           # (n, 1): the column, 0 if nowhere
        self.reads_itself: Tensor = own.any(1).float()                     # (n,): 1 where it does
        self.E: Tensor = (torch.randn(V, n) * 0.5).to(device)
        self.W: Tensor = (torch.randn(n, k) / math.sqrt(k)).to(device)
        self.b: Tensor = torch.zeros(n, device=device)
        self.P: Tensor = (torch.randn(n, rank) / math.sqrt(n)).to(device)
        self.Q: Tensor = (torch.randn(rank, V) * 0.1 / math.sqrt(rank)).to(device)
        self.bo: Tensor = torch.zeros(V, device=device)
        self.weights: list[Tensor] = [self.E, self.W, self.b, self.P, self.Q, self.bo]
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.size: Tensor = torch.zeros((), device=device)                 # the step: lr, warmed up, over 1 - beta1^t
        self.debias: Tensor = torch.ones((), device=device)                # sqrt(1 - beta2^t)
        self.values: Tensor = torch.arange(V, device=device)
        self.updates: int = 0
        self.eW: Tensor = torch.zeros_like(self.W)                         # the traces of W and b
        self.eb: Tensor = torch.zeros_like(self.b)
        self.kept_rows: Tensor = torch.zeros(keep, dtype=torch.long, device=device)    # the last rows read,
        self.kept: Tensor = torch.zeros(keep, n, device=device)                        # and their traces
        self.h: Tensor = torch.zeros(n, device=device)                     # the state
        # The tokens since the weights last changed, one place each: the state before the token before it was
        # read, that token, the state after, the scores given from that state, and the token that then came.
        self.before: Tensor = torch.zeros(T, n, device=device)
        self.read: Tensor = torch.zeros(T, dtype=torch.long, device=device)
        self.after: Tensor = torch.zeros(T, n, device=device)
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
            for held in (self.h, self.before, self.after, self.scores, self.eW, self.eb, self.kept, self.kept_rows,
                         *self.first, *self.second):
                held.zero_()
        self.step(torch.tensor(START, device=device))

    def one(self, place: int) -> None:
        """Move the state on by the token in `token`, into `place`, and score the next token from it."""
        self.before[place].copy_(self.h)
        self.h.copy_(torch.tanh(self.E.index_select(0, self.token)[0] + (self.W * self.h[self.idx]).sum(1) + self.b))
        self.read[place].copy_(self.token[0])
        self.after[place].copy_(self.h)
        self.logits.copy_((self.h @ self.P) @ self.Q + self.bo)
        self.scores[place].copy_(self.logits)

    def step(self, token: Tensor) -> None:
        """Move the state on by a token, into place `at`; the scores for the token after it are then in `logits`.
        They are made here and not in predict: the weights do not change between the two."""
        self.token.copy_(token)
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
        """New tokens of the pairs that came most often, and the counts faded."""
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
            self.E[new], self.Q[:, new], self.bo[new] = self.E[second], self.Q[:, first], self.bo[first]
            self.logits[new] = self.logits[first]                          # the scores already made: as its first half
            self.scores[self.at, new] = self.logits[first]
            del self.pairs[(first, second)]
            made.append((new, whole))
        self.pairs = {pair: 0.9 * count for pair, count in self.pairs.items() if 0.9 * count >= 0.5}
        return made

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` tokens held (their mean), and the traces moved on over
        them."""
        self.updates += 1
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        self.size.fill_(self.lr * warm / (1 - self.beta1 ** self.updates))
        self.debias.fill_(math.sqrt(1 - self.beta2 ** self.updates))
        if self.recorded_change is None:
            self.change()
        else:
            self.recorded_change.replay()

    def change(self) -> None:
        """The work of update: the gradients of the tokens held, the traces moved on, the weights changed."""
        T, before, after = self.every, self.before, self.after
        wrong = torch.softmax(self.scores.masked_fill(~self.stands, -math.inf), -1)
        wrong -= (self.came[:, None] == self.values).float()
        wrong /= T                                                         # the gradient of the loss in the scores
        back = wrong @ self.Q.t()                                          # (T, rank)
        g = back @ self.P.t()                                              # (T, n): the gradient in each state
        grad_P, grad_Q, grad_bo = after.t() @ back, (after @ self.P).t() @ wrong, wrong.sum(0)
        u = 1 - after * after                                              # (T, n)
        a = u * self.W.gather(1, self.own_column).squeeze(1) * self.reads_itself
        D = a.cumprod(0)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
        B = [g[-1]]
        for t in range(T - 2, -1, -1):
            B.append(torch.addcmul(g[t], a[t + 1], B[-1]))
        B.reverse()
        grad_W, grad_b = torch.zeros_like(self.W), torch.zeros_like(self.b)
        for t in range(T):
            self.eW.mul_(a[t][:, None]).addcmul_(u[t][:, None], before[t][self.idx])
            grad_W.addcmul_(self.eW, g[t][:, None])
            self.eb.mul_(a[t]).add_(u[t])
            grad_b.addcmul_(self.eb, g[t])
        # the table: the rows kept from before and the rows read, a gradient each; equal rows get their sum
        rows = torch.cat([self.kept_rows, self.read])
        each = torch.cat([self.kept * (D * g).sum(0), u * torch.stack(B)])
        self.kept.copy_(torch.cat([self.kept * D[-1], u * S])[-self.keep:])
        self.kept_rows.copy_(rows[-self.keep:])
        same = (rows[:, None] == rows[None, :]).float()
        grad_E = same @ each
        once = (same.tril(-1).sum(1) == 0).float()                         # 1 at a row's first place, for the norm
        self.adamw([grad_E, grad_W, grad_b, grad_P, grad_Q, grad_bo], rows, once)

    def adamw(self, grads: list[Tensor], rows: Tensor, once: Tensor) -> None:
        """A step of AdamW (no weight decay) on the gradients clipped as a whole to the norm `clip`; of the table,
        on `rows` only, whose gradients come a row each (equal rows equal), counted in the norm where `once` is 1."""
        squares = [((grads[0] * grads[0]).sum(1) * once).sum()] + [(gr * gr).sum() for gr in grads[1:]]
        scale = torch.clamp(self.clip / (torch.stack(squares).sum().sqrt() + 1e-6), max=1.0)
        for i, (p, gr, m, v) in enumerate(zip(self.weights, grads, self.first, self.second)):
            gr = gr * scale
            if i == 0:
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
        """Per byte of the stream, taking a token to be `rate` bytes; counted as in rnn-eprop-vocab. Per token,
        with n units each reading k, V tokens and the scores through r numbers: the state moved on, the traces of
        W and their gradient, 7 n k; the traces of the rows kept, 4 n each; the scores, and the gradient through
        them into the state and into P and Q, three products of n x r and three of r x V, at 2 a multiplication
        and addition. And once in `every` tokens a step of AdamW, clipping included, at about 8 operations a
        weight, of the table only the rows kept. Counting pairs and making tokens, in Python, is not counted."""
        n, k, r, V = self.hidden, self.fan_in, self.rank, self.vocabulary
        changed = n * k + n + n * r + r * V + V + self.keep * n
        token = 7 * n * k + 4 * n * self.keep + 6 * (n * r + r * V) + 8 * changed / self.every
        return dict(flops_per_byte=token / self.rate)

    def state_dict(self) -> dict[str, Any]:
        """Everything a run is carried on from. The tokens' bytes are kept as text, a byte the character of the same
        number; the counts of pairs as a list, in the order they were first seen, which decides between equals."""
        return dict(weights=self.weights, first=self.first, second=self.second, updates=self.updates, idx=self.idx,
                    eW=self.eW, eb=self.eb, kept_rows=self.kept_rows, kept=self.kept, h=self.h, before=self.before,
                    read=self.read, after=self.after, scores=self.scores, came=self.came, at=self.at,
                    pieces=[piece.decode('latin-1') for piece in self.pieces[BYTES:]], stands=self.stands,
                    pairs=[[first, second, count] for (first, second), count in self.pairs.items()],
                    last=self.last, seen=self.seen)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'first', 'second'):
            for held, saved in zip(getattr(self, name), state[name]):
                held.copy_(saved)
        for name in ('idx', 'eW', 'eb', 'kept_rows', 'kept', 'h', 'before', 'read', 'after', 'scores', 'came',
                     'stands'):                                            # in place: the recording's memory
            getattr(self, name).copy_(state[name])
        own = self.idx == torch.arange(self.hidden, device=self.h.device)[:, None]
        self.own_column.copy_(own.float().argmax(1)[:, None])
        self.reads_itself.copy_(own.any(1).float())
        self.updates, self.at, self.last, self.seen = state['updates'], state['at'], state['last'], state['seen']
        self.logits.copy_(self.scores[self.at])
        self.pieces = [bytes([b]) for b in range(BYTES)] + [piece.encode('latin-1') for piece in state['pieces']]
        self.known = set(self.pieces)
        self.pairs = {(int(first), int(second)): float(count) for first, second, count in state['pairs']}
