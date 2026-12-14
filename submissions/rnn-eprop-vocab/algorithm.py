"""rnn-eprop in tokens of its own making: the net steps once a token, and the tokens are learned from the stream.

The net is rnn-eprop's, one layer of tanh units each reading a row of a table and `fan_in` units fixed at random,

    h'[i] = tanh(E[token, i] + sum_j W[i, j] h[idx[i, j]] + b[i]),        the next token's scores = (h P) Q + bo

but its rows are tokens, and it predicts the next token and is given tokens (harness/api.py). A token stands for
several bytes, so the net steps, and its weights are gone over, that many times less often for the same stream.

The tokens. At first there are the 256 bytes. The algorithm counts which token follows which, and every `grow`
tokens it makes new tokens of the `merges` pairs that came most often (pair merging, as in BPE), until it has
`vocabulary` of them; the counts fade, so they are of the stream's recent past. A new token starts from what the net
knows of its two halves: it is read as the second half was (its row of E), and it is expected where the first half
was (its column of Q and its bias). The harness, not this file, finds which token comes next.

The scores. A net of n units scoring V tokens directly needs n x V weights, more work than the net itself once V
is in the thousands. So the scores go through `rank` numbers: P is n x rank, Q is rank x V.

E-prop is the parent's (see rnn-eprop for the rule), with the gradient of the loss in the state exact through P and
Q. A table of thousands of rows has no trace for every row: the traces of the last `keep`
rows read are kept (older ones have mostly died away), and AdamW changes those rows of E only.

The weights change once every `every` tokens, by one step of AdamW on those tokens' losses. Nothing uses autograd.
Nothing is recorded for the GPU yet.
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
    over which lr rises from 0 (0: none). clip: the gradient's largest norm."""
    def __init__(self, device: str, *, vocabulary: int = 4096, hidden: int = 4096, fan_in: int = 128,
                 rank: int = 256, every: int = 16, keep: int = 32, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 2.5, lr: float = 5e-5, beta1: float = 0.9, beta2: float = 0.999,
                 warmup: int = 0, clip: float = 1.0) -> None:
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be {BYTES} or more, not {vocabulary}')
        if every < 1:
            raise ValueError(f'every must be 1 or more, not {every}')
        n, k, V = hidden, fan_in, vocabulary
        self.vocabulary, self.hidden, self.fan_in, self.rank, self.every, self.keep = V, n, k, rank, every, keep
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
        self.updates: int = 0
        self.eW: Tensor = torch.zeros_like(self.W)                         # the traces of W and b
        self.eb: Tensor = torch.zeros_like(self.b)
        self.kept_rows: Tensor = torch.zeros(keep, dtype=torch.long, device=device)    # the last rows read,
        self.kept: Tensor = torch.zeros(keep, n, device=device)                        # and their traces
        self.h: Tensor = torch.zeros(n, device=device)                     # the state
        # Since the weights last changed: the states (the first is the one held then), for each step the state
        # before and the token read, and for each prediction its scores, which state gave them, and what came.
        self.states: list[Tensor] = [self.h]
        self.befores: list[Tensor] = []
        self.rows: list[int] = []
        self.scores: list[Tensor] = []
        self.used: list[int] = []
        self.came: list[int] = []
        # The tokens: what each stands for, which there are, and how often one has followed another of late.
        self.pieces: list[bytes] = [bytes([b]) for b in range(BYTES)]
        self.known: set[bytes] = set(self.pieces)
        self.stands: Tensor = torch.zeros(V, dtype=torch.bool, device=device)
        self.stands[:BYTES] = True
        self.pairs: dict[tuple[int, int], float] = {}
        self.last: int = START
        self.seen: int = 0
        self.step(START)

    def step(self, token: int) -> None:
        """Move the state on by a token."""
        self.befores.append(self.h)
        self.h = torch.tanh(self.E[token] + (self.W * self.h[self.idx]).sum(1) + self.b)
        self.rows.append(token)
        self.states.append(self.h)

    def predict(self) -> Tensor:
        logits = (self.h @ self.P) @ self.Q + self.bo
        self.scores.append(logits)
        self.used.append(len(self.rows))
        return logits

    def learn(self, token: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        value = int(token)
        self.came.append(value)
        if len(self.came) == self.every:
            self.update()
        self.step(value)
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
            del self.pairs[(first, second)]
            made.append((new, whole))
        self.pairs = {pair: 0.9 * count for pair, count in self.pairs.items() if 0.9 * count >= 0.5}
        return made

    def update(self) -> None:
        """One step of AdamW on the losses of the `every` tokens held (their mean), and the traces moved on over
        the steps since the last."""
        device, steps, T = self.h.device, len(self.rows), self.every
        wrong = torch.softmax(torch.stack(self.scores).masked_fill(~self.stands, -math.inf), -1)
        wrong[torch.arange(T, device=device), torch.tensor(self.came, device=device)] -= 1
        wrong /= T                                                         # the gradient of the loss in the scores
        states = torch.stack(self.states)                                  # (steps + 1, n)
        summed = torch.zeros(steps + 1, self.vocabulary, device=device)
        summed.index_add_(0, torch.tensor(self.used, device=device), wrong)            # by the state that gave them
        through = states @ self.P                                          # (steps + 1, rank)
        back = summed @ self.Q.t()
        g = back @ self.P.t()                                              # (steps + 1, n): the gradient in each state
        grad_P, grad_Q, grad_bo = states.t() @ back, through.t() @ summed, wrong.sum(0)
        grad_W, grad_b = self.eW * g[0][:, None], self.eb * g[0]           # the state held from before: traces as is
        carried = g[0].clone()                                             # sum of D_s g_s, for the rows kept
        after, before = states[1:], torch.stack(self.befores)
        u = 1 - after * after                                              # (steps, n)
        a = u * self.W.gather(1, self.own_column).squeeze(1) * self.reads_itself
        D = a.cumprod(0)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])
        B = [g[-1]]
        for s in range(steps - 1, 0, -1):
            B.append(torch.addcmul(g[s], a[s], B[-1]))
        B.reverse()
        carried += (D * g[1:]).sum(0)
        for s in range(steps):
            self.eW.mul_(a[s][:, None]).addcmul_(u[s][:, None], before[s][self.idx])
            grad_W.addcmul_(self.eW, g[s + 1][:, None])
            self.eb.mul_(a[s]).add_(u[s])
            grad_b.addcmul_(self.eb, g[s + 1])
        rows = torch.cat([self.kept_rows, torch.tensor(self.rows, device=device)])
        values = torch.cat([self.kept * carried, u * torch.stack(B)])
        self.kept_rows = rows[-self.keep:]
        self.kept = torch.cat([self.kept * D[-1], u * S])[-self.keep:]
        which, place = torch.unique(rows, return_inverse=True)             # a row read twice: its gradients added
        grad_E = torch.zeros(len(which), self.hidden, device=device).index_add_(0, place, values)
        self.adamw([grad_E, grad_W, grad_b, grad_P, grad_Q, grad_bo], which)
        self.states, self.befores, self.rows = [self.h], [], []
        self.scores, self.used, self.came = [], [], []

    def adamw(self, grads: list[Tensor], which: Tensor) -> None:
        """A step of AdamW (no weight decay) on the gradients clipped as a whole to the norm `clip`; of the table,
        on the rows `which` only."""
        norm = torch.stack([torch.linalg.vector_norm(gr) for gr in grads]).norm()
        scale = torch.clamp(self.clip / (norm + 1e-6), max=1.0)
        self.updates += 1
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        size = self.lr * warm / (1 - self.beta1 ** self.updates)
        debias = math.sqrt(1 - self.beta2 ** self.updates)
        for i, (p, gr, m, v) in enumerate(zip(self.weights, grads, self.first, self.second)):
            gr = gr * scale
            if i == 0:
                m_rows = m[which].lerp_(gr, 1 - self.beta1)
                v_rows = v[which].mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
                m[which], v[which] = m_rows, v_rows
                p[which] -= size * (m_rows / (v_rows.sqrt() / debias).add_(EPS))
            else:
                m.lerp_(gr, 1 - self.beta1)
                v.mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
                p.sub_(size * (m / (v.sqrt() / debias).add_(EPS)))

    def cost(self) -> dict[str, float]:
        """Per byte of the stream, taking a token to be `rate` bytes. Per token, with n units each reading k, V
        tokens and the scores through r numbers: the state moved on, the traces of W and their gradient, 7 n k;
        the traces of the rows kept, 4 n each; the scores, and the gradient through them into the state and into P
        and Q, three products of n x r and three of r x V, at 2 a multiplication and addition. And once in `every`
        tokens a step of AdamW, clipping included, at about 8 operations a weight, of the table only the rows
        kept. Counting pairs and making tokens, in Python, is not counted."""
        n, k, r, V = self.hidden, self.fan_in, self.rank, self.vocabulary
        changed = n * k + n + n * r + r * V + V + self.keep * n
        token = 7 * n * k + 4 * n * self.keep + 6 * (n * r + r * V) + 8 * changed / self.every
        return dict(flops_per_byte=token / self.rate)

    def state_dict(self) -> dict[str, Any]:
        """Everything a run is carried on from. The tokens' bytes are kept as text, a byte the character of the same
        number; the counts of pairs as a list, in the order they were first seen, which decides between equals."""
        return dict(weights=self.weights, first=self.first, second=self.second, updates=self.updates, idx=self.idx,
                    eW=self.eW, eb=self.eb, kept_rows=self.kept_rows, kept=self.kept, h=self.h,
                    states=self.states, befores=self.befores, rows=self.rows, scores=self.scores, used=self.used,
                    came=self.came, pieces=[piece.decode('latin-1') for piece in self.pieces[BYTES:]],
                    stands=self.stands, pairs=[[first, second, count] for (first, second), count in self.pairs.items()],
                    last=self.last, seen=self.seen)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.h.device
        for name in ('weights', 'first', 'second'):
            for held, saved in zip(getattr(self, name), state[name]):
                held.copy_(saved)
        for name in ('idx', 'eW', 'eb', 'kept_rows', 'kept', 'h', 'stands'):
            setattr(self, name, state[name].to(device))
        own = self.idx == torch.arange(self.hidden, device=device)[:, None]
        self.own_column, self.reads_itself = own.float().argmax(1)[:, None], own.any(1).float()
        for name in ('states', 'befores', 'scores'):
            setattr(self, name, [held.to(device) for held in state[name]])
        self.updates, self.last, self.seen = state['updates'], state['last'], state['seen']
        self.rows, self.used, self.came = list(state['rows']), list(state['used']), list(state['came'])
        self.pieces = [bytes([b]) for b in range(BYTES)] + [piece.encode('latin-1') for piece in state['pieces']]
        self.known = set(self.pieces)
        self.pairs = {(int(first), int(second)): float(count) for first, second, count in state['pairs']}
