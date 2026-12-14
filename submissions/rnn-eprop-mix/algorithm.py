"""Several of rnn-eprop's nets, each learning alone at its own learning rate, and one prediction mixed from theirs:
a fork of rnn-eprop.

Each member is the parent's net and rule, unchanged: a sparse tanh recurrent net trained by e-prop, with its own
weights, its own wiring and its own AdamW. Members never see one another. They are held stacked, a member a slice of
every tensor, so that one step of arithmetic moves them all.

The prediction is a weighted average of the members' probabilities. A member's weight is how well it has predicted
so far: after each byte it is multiplied by the probability the member gave that byte, and the weights are made to
add up to 1 again (Bayes' rule over "which member is right"). Mixed so, the whole stream costs at most log2(members)
bits more than its best member would alone. Then a share of every weight is spread evenly over the members
(fixed share: Herbster and Warmuth, 1998), so that a member that fell behind long ago can come back when it becomes
the best: the bound then holds against the best sequence of members, at a price for each change of member.

    p(x)  = sum_k w[k] p_k(x)
    w[k] <- w[k] p_k(byte) / sum_j w[j] p_j(byte),      then      w[k] <- (1 - share) w[k] + share / members

share = 0 is Bayes' rule alone; share = 1 is the plain average, every member weighted the same at every byte.

The rest is the parent's, with a member's index in front of everything: see rnn-eprop for the net, the traces and
the closed form for the table E. AdamW is written out here, because each member has its own learning rate and its
own clipping.
"""
import math
from typing import Any
import torch
from torch import Tensor

VALUES: int = 256                                                          # what a byte may be
START: int = 0                                                             # stands before the first byte of the stream
EPS: float = 1e-8                                                          # AdamW's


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
    """hidden, fan_in: each member's units, and the units each one reads. lrs: the members' learning rates, one
    member each. share: of every member's weight in the mix, what is spread over all members after each byte.
    every: bytes per change of the weights. beta1, beta2: AdamW's. warmup: the changes over which the learning rates
    rise from 0 (0: none). clip: the largest norm of a member's gradient."""
    def __init__(self, device: str, *, hidden: int = 1024, fan_in: int = 64, lrs: tuple[float, ...] = (3e-4,),
                 share: float = 1e-3, every: int = 16, beta1: float = 0.9, beta2: float = 0.999, warmup: int = 0,
                 clip: float = 1.0) -> None:
        if not 1 <= fan_in <= hidden:
            raise ValueError(f'fan_in ({fan_in}) must be from 1 to hidden ({hidden})')
        if every < 1 or not lrs or not 0 <= share <= 1:
            raise ValueError('every must be 1 or more, lrs must name a member or more, share must be from 0 to 1')
        n, k, T, K = hidden, fan_in, every, len(lrs)
        self.hidden, self.fan_in, self.every, self.members, self.share = n, k, T, K, share
        self.beta1, self.beta2, self.warmup, self.clip = beta1, beta2, warmup, clip
        self.lrs: Tensor = torch.tensor([float(lr) for lr in lrs], device=device)
        idx, E, W, Wo = [], [], [], []
        for _ in range(K):                                                 # a member: drawn as the parent draws its net
            idx.append(pattern(n, k))
            E.append(torch.randn(VALUES, n) * 0.5)
            W.append(torch.randn(n, k) / math.sqrt(k))
            Wo.append(torch.randn(n, VALUES) * 0.1 / math.sqrt(n))
        self.idx: Tensor = torch.stack(idx).to(device)                     # (K, n, k): the units each unit reads
        own = self.idx == torch.arange(n, device=device)[None, :, None]    # where a unit reads itself
        self.own_column: Tensor = own.float().argmax(2)[:, :, None]        # (K, n, 1): the column, 0 if nowhere
        self.reads_itself: Tensor = own.any(2).float()                     # (K, n): 1 where it does
        zeros = torch.zeros
        # the weights, a member a slice: E (K, 256, n), W (K, n, k), b (K, n), Wo (K, n, 256), bo (K, 256)
        self.weights: list[Tensor] = [torch.stack(E).to(device), torch.stack(W).to(device), zeros(K, n, device=device),
                                      torch.stack(Wo).to(device), zeros(K, VALUES, device=device)]
        self.first: list[Tensor] = [torch.zeros_like(p) for p in self.weights]     # AdamW's two averages
        self.second: list[Tensor] = [torch.zeros_like(p) for p in self.weights]
        self.updates: int = 0
        self.traces: list[Tensor] = [torch.zeros_like(p) for p in self.weights[:3]]
        self.h: Tensor = zeros(K, n, device=device)                        # the members' states
        # The bytes since the weights last changed, one place each: the states before the byte before it was read,
        # that byte, the states after, the scores given from them, and the byte that then came.
        self.before: Tensor = zeros(T, K, n, device=device)
        self.read: Tensor = zeros(T, dtype=torch.long, device=device)
        self.after: Tensor = zeros(T, K, n, device=device)
        self.scores: Tensor = zeros(T, K, VALUES, device=device)
        self.came: Tensor = zeros(T, dtype=torch.long, device=device)
        self.at: int = 0                                                   # the place being filled
        self.mix: Tensor = torch.full((K,), -math.log(K), device=device)   # the log of each member's weight
        self.said: Tensor = zeros(K, VALUES, device=device)                # the log of what each member last gave
        self.step(torch.tensor(START, device=device))

    def reads(self, h: Tensor) -> Tensor:
        """(K, n) states -> (K, n, k): for each unit, the states of the units it reads."""
        K, n, k = self.idx.shape
        return h.gather(1, self.idx.view(K, n * k)).view(K, n, k)

    def step(self, byte: Tensor) -> None:
        """Move every member's state on by a byte, into place `at`."""
        E, W, b = self.weights[:3]
        self.before[self.at] = self.h
        self.h = torch.tanh(E[:, byte] + (W * self.reads(self.h)).sum(2) + b)
        self.read[self.at], self.after[self.at] = byte, self.h

    def predict(self) -> Tensor:
        Wo, bo = self.weights[3:]
        self.scores[self.at] = torch.bmm(self.h[:, None, :], Wo)[:, 0] + bo
        self.said = torch.log_softmax(self.scores[self.at], -1)
        return torch.logsumexp(self.mix[:, None] + self.said, 0)           # the log of the mixed probabilities

    def learn(self, byte: Tensor) -> None:
        mix = self.mix + self.said[:, byte]                                # Bayes' rule, then the share spread
        mix = mix - torch.logsumexp(mix, 0)
        self.mix = torch.log((1 - self.share) * torch.exp(mix) + self.share / self.members)
        self.came[self.at] = byte
        self.at += 1
        if self.at == self.every:
            self.update()
            self.at = 0
        self.step(byte)

    def update(self) -> None:
        """For every member, one step of AdamW on its own losses of the `every` bytes held (their mean), and its
        traces moved on over them. As the parent's update, with the member in front and the byte second."""
        T, (eE, eW, eb) = self.every, self.traces
        E, W, b, Wo, bo = self.weights
        before, after = self.before, self.after.transpose(0, 1)            # after: (K, T, n)
        wrong = torch.softmax(self.scores, -1)                             # the gradient of the loss in the scores
        wrong[torch.arange(T, device=wrong.device), :, self.came] -= 1
        wrong = wrong.transpose(0, 1) / T                                  # (K, T, 256)
        g = torch.bmm(wrong, Wo.transpose(1, 2))                           # (K, T, n): the gradient in each state
        grads = [torch.empty(0)] * 3 + [torch.bmm(after.transpose(1, 2), wrong), wrong.sum(1)]
        u = 1 - after * after                                              # (K, T, n)
        a = u * (W.gather(2, self.own_column).squeeze(2) * self.reads_itself)[:, None, :]
        # the table: once for all T bytes (see the parent)
        D = a.cumprod(1)
        S = torch.cat([a[:, 1:].flip(1).cumprod(1).flip(1), torch.ones_like(a[:, :1])], 1)
        B = [g[:, -1]]
        for t in range(T - 2, -1, -1):
            B.append(torch.addcmul(g[:, t], a[:, t + 1], B[-1]))
        B.reverse()
        grads[0] = (eE * (D * g).sum(1)[:, None, :]).index_add_(1, self.read, u * torch.stack(B, 1))
        eE.mul_(D[:, -1][:, None, :]).index_add_(1, self.read, u * S)
        # the others: byte by byte
        grads[1], grads[2] = torch.zeros_like(W), torch.zeros_like(b)
        for t in range(T):
            eW.mul_(a[:, t][:, :, None]).addcmul_(u[:, t][:, :, None], self.reads(before[t]))
            grads[1].addcmul_(eW, g[:, t][:, :, None])
            eb.mul_(a[:, t]).add_(u[:, t])
            grads[2].addcmul_(eb, g[:, t])
        self.adamw(grads)

    def adamw(self, grads: list[Tensor]) -> None:
        """A step of AdamW (no weight decay) for every member, each with its own learning rate and its own clipping
        of its whole gradient to the norm `clip`."""
        norm = torch.stack([(gr * gr).flatten(1).sum(1) for gr in grads]).sum(0).sqrt()    # (K,)
        scale = torch.clamp(self.clip / (norm + 1e-6), max=1.0)
        self.updates += 1
        warm = min(1.0, self.updates / self.warmup) if self.warmup else 1.0
        size = self.lrs * warm / (1 - self.beta1 ** self.updates)                      # (K,)
        debias = math.sqrt(1 - self.beta2 ** self.updates)
        for p, gr, m, v in zip(self.weights, grads, self.first, self.second):
            shape = (-1,) + (1,) * (p.dim() - 1)
            gr = gr * scale.view(shape)
            m.mul_(self.beta1).add_(gr, alpha=1 - self.beta1)
            v.mul_(self.beta2).addcmul_(gr, gr, value=1 - self.beta2)
            p.sub_(size.view(shape) * m / (v.sqrt() / debias + EPS))

    def cost(self) -> dict[str, float]:
        """Per byte of the stream: the parent's cost for each member (see rnn-eprop), and the mixing, a few
        operations for each member's 256 probabilities."""
        n, k, K = self.hidden, self.fan_in, self.members
        weights = sum(p.numel() for p in self.weights) / K
        member = 7 * n * k + 6 * n * VALUES + (5 * VALUES * n + 8 * weights) / self.every
        return dict(flops_per_byte=K * (member + 4 * VALUES))

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, first=self.first, second=self.second, updates=self.updates,
                    traces=self.traces, idx=self.idx, h=self.h, before=self.before, read=self.read, after=self.after,
                    scores=self.scores, came=self.came, at=self.at, mix=self.mix, said=self.said)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.h.device
        self.updates, self.at = state['updates'], state['at']
        for name in ('weights', 'first', 'second', 'traces'):
            setattr(self, name, [t.to(device) for t in state[name]])
        for name in ('idx', 'h', 'before', 'read', 'after', 'scores', 'came', 'mix', 'said'):
            setattr(self, name, state[name].to(device))
