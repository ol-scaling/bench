"""rnn-bptt-lstm with each weight in two parts: a slow one and a fast one that decays.

The parent (a stack of LSTM layers on bytes, the exact gradient of windows of `horizon` bytes that do not overlap,
Adam without a first moment at a constant rate) is unchanged in its net, its passes and its gradient. What changes
is where a step goes. A weight is slow + fast. Both take every step, the slow part at `lr`, the fast part at its
own rate; and at every change the fast part falls back toward zero by the fraction `fast_decay`. So the slow part
is the parent's weight, and the fast part is a memory of the last 1 / fast_decay changes: what the bytes near now
asked of the weights, forgotten as the stream moves on. The gradient is taken at the sum, once, as in the parent.

As a model of the stream: the best weights drift in two ways, slowly and for good (the language being learned),
and quickly and back (the page being read). Slow = a random walk, fast = a walk pulled back to zero; the filter
for that model, with the diagonal scaling Adam already has, is this update.

The fast rate is learned from the stream (`meta` > 0). The fast part is linear in its rate, to first order, so
the derivative of a window's loss by the log of the rate is the window's gradient times the fast part: one dot
product a change. The log of the rate takes a step of `meta` against that derivative, scaled by its own running
root mean square. One rate for all weights, or one a tensor (`meta_each`). `fast_lr` is where it starts (and
where it stays, with `meta` 0). `fast_on` gives the fast part to some tensors only (table, rec, bias, out, joined
by +): for measuring where the memory matters. With `fast_lr` 0 this is the parent, to the bit.
"""
import math
from typing import Any
import torch
from torch import Tensor

VALUES: int = 256                                                          # what a byte may be


class Algorithm:
    def __init__(self, device: str, *, cells: int = 90, layers: int = 3, horizon: int = 10, lr: float = 1e-3,
                 opt: str = 'adam', beta1: float = 0.0, beta2: float = 0.9999, eps: float = 1e-8,
                 fast_lr: float = 0.0, fast_decay: float = 0.0, fast_on: str = 'all',
                 meta: float = 0.0, meta_each: bool = False) -> None:
        if opt not in ('sgd', 'adam'):
            raise ValueError(f'opt must be sgd or adam, not {opt!r}')
        if fast_lr and opt != 'adam':
            raise ValueError('the fast part is written for opt adam only')
        n, L, K = cells, layers, horizon
        self.n, self.L, self.K, self.lr, self.opt, self.beta1, self.beta2, self.eps = n, L, K, lr, opt, beta1, beta2, eps

        def start(rows: int, cols: int, spread: float) -> Tensor:
            return ((torch.rand(rows, cols) * 2 - 1) * spread).to(device)
        spread = 0.2                                                       # lstm-compress's, for the table and the scores
        # Per layer: table (256, 4n), the row a byte adds to the four parts of every cell (forget, in, out, new);
        # W (n or 2n, 4n), from its own outputs a byte ago and then from the layer under it, started uniform with
        # variance 1 / rows, so that what a cell is given does not grow with the width; bias (4n), forget at 1.
        self.table = [start(VALUES, 4 * n, spread) for _ in range(L)]
        self.W = [start(2 * n if layer else n, 4 * n, math.sqrt(3.0 / (2 * n if layer else n)))
                  for layer in range(L)]
        self.bias = [torch.zeros(4 * n, device=device) for _ in range(L)]
        for b in self.bias:
            b[:n] = 1.0
        self.out = start(L * n, VALUES, spread)
        self.out_bias = torch.zeros(VALUES, device=device)
        self.weights = [*self.table, *self.W, *self.bias, self.out, self.out_bias]
        self.m = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' and beta1 else []
        self.v = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' else []
        self.updates = 0
        # Kept: the sum (the weight, in self.weights) and the fast part.
        self.fast_lr, self.fast_decay = fast_lr, fast_decay
        self.fast = [torch.zeros_like(p) for p in self.weights] if fast_lr else []
        self.meta, self.meta_each = meta, meta_each
        self.lograte = [math.log(fast_lr) if fast_lr else 0.0 for _ in self.weights]
        self.metasq = [0.0 for _ in self.weights]
        groups = dict(table=range(0, L), rec=range(L, 2 * L), bias=range(2 * L, 3 * L), out=range(3 * L, 3 * L + 2))
        self.fast_idx = set(range(3 * L + 2)) if fast_on == 'all' else set(i for name in fast_on.split('+') for i in groups[name])
        # The state, and what the window's bytes left behind for the backward pass, one row a byte.
        self.h = torch.zeros(L, n, device=device)
        self.c = torch.zeros(L, n, device=device)
        self.at = 0                                                        # bytes of the window whose scores are out
        self.bytes = torch.zeros(K, dtype=torch.long, device=device)       # the byte each step read
        self.X = [torch.zeros(K, 2 * n if layer else n, device=device) for layer in range(L)]   # what W was given
        self.S = torch.zeros(L, K, 4 * n, device=device)                   # the four parts, squashed
        self.Cp = torch.zeros(L, K, n, device=device)                      # the cell states before the step
        self.TC = torch.zeros(L, K, n, device=device)                      # tanh of the cell states after it
        self.H = torch.zeros(K, L * n, device=device)                      # the outputs the scores were read from
        self.D = torch.zeros(K, VALUES, device=device)                     # probabilities given, less the byte that came
        self.logits = torch.zeros(VALUES, device=device)
        self.step(torch.zeros((), dtype=torch.long, device=device))

    def step(self, byte: Tensor) -> None:
        """Take `byte` into the state and work out the scores for the next one."""
        n, t = self.n, self.at
        self.bytes[t] = byte
        for layer in range(self.L):
            x = self.X[layer][t]
            x[:n] = self.h[layer]
            if layer:
                x[n:] = self.h[layer - 1]                                  # already moved on to this byte
            pre = x @ self.W[layer]
            pre += self.table[layer][byte]
            pre += self.bias[layer]
            s = self.S[layer, t]
            torch.sigmoid(pre[:3 * n], out=s[:3 * n])
            torch.tanh(pre[3 * n:], out=s[3 * n:])
            self.Cp[layer, t] = self.c[layer]
            c = torch.addcmul(s[:n] * self.c[layer], s[n:2 * n], s[3 * n:])
            self.c[layer] = c
            tc = torch.tanh(c, out=self.TC[layer, t])
            self.h[layer] = s[2 * n:3 * n] * tc
        hidden = self.H[t]
        hidden.copy_(self.h.reshape(-1))
        self.logits = torch.addmv(self.out_bias, self.out.t(), hidden)

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> None:
        d = self.D[self.at]
        torch.softmax(self.logits, 0, out=d)
        d[byte] -= 1.0
        self.at += 1
        if self.at == self.K:
            self.change()
            self.at = 0
        self.step(byte)

    def change(self) -> None:
        """The exact gradient of the window's summed loss, and one step on it."""
        n, L, K = self.n, self.L, self.K
        DH = self.D @ self.out.t()                                         # (K, L n): the loss's pull on each output
        SD = self.S * (1 - self.S)                                         # the slopes of the squashings
        SD[:, :, 3 * n:] = 1 - self.S[:, :, 3 * n:] ** 2
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts before squashing
        dh_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through W
        dc_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through the cell
        for t in range(K - 1, -1, -1):
            above = None                                                   # from the layer over it, at this byte
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer]
                if above is not None:
                    dh += above
                tc = self.TC[layer, t]
                dc = torch.addcmul(dc_later[layer], dh * s[2 * n:3 * n], 1 - tc * tc)
                dp = DP[layer, t]
                torch.mul(dc, self.Cp[layer, t], out=dp[:n])
                torch.mul(dc, s[3 * n:], out=dp[n:2 * n])
                torch.mul(dh, tc, out=dp[2 * n:3 * n])
                torch.mul(dc, s[n:2 * n], out=dp[3 * n:])
                dp *= SD[layer, t]
                dc_later[layer] = dc * s[:n]
                back = self.W[layer] @ dp
                dh_later[layer] = back[:n]
                above = back[n:] if layer else None
        grads = [torch.zeros_like(p).index_add_(0, self.bytes, DP[layer]) for layer, p in enumerate(self.table)]
        grads += [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DP[layer].sum(0) for layer in range(L)]
        grads += [self.H.t() @ self.D, self.D.sum(0)]
        self.updates += 1
        if self.opt == 'sgd':
            for p, g in zip(self.weights, grads):
                p.add_(g, alpha=-self.lr)
            return
        fix = math.sqrt(1 - self.beta2 ** self.updates)
        if self.meta and self.fast_lr:
            z = [float((g * f).sum()) if i in self.fast_idx else 0.0 for i, (g, f) in enumerate(zip(grads, self.fast))]
            if not self.meta_each:
                z = [sum(z)] * len(z)
            for i in self.fast_idx:
                self.metasq[i] = self.beta2 * self.metasq[i] + (1 - self.beta2) * z[i] * z[i]
                rms = math.sqrt(self.metasq[i] / (1 - self.beta2 ** self.updates)) + 1e-30
                self.lograte[i] -= self.meta * z[i] / rms
        rate = self.lr * fix / (1 - self.beta1 ** self.updates) if self.beta1 else self.lr * fix
        for i, (p, g, v) in enumerate(zip(self.weights, grads, self.v)):
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            if self.beta1:
                g = self.m[i].lerp_(g, 1 - self.beta1)
            den = v.sqrt().add_(self.eps * fix)
            if self.fast_lr and i in self.fast_idx:
                f = self.fast[i]
                p.sub_(f, alpha=self.fast_decay)
                ratio = math.exp(self.lograte[i]) / self.lr
                f.mul_(1 - self.fast_decay).addcdiv_(g, den, value=-rate * ratio)
                p.addcdiv_(g, den, value=-rate * (1 + ratio))
            else:
                p.addcdiv_(g, den, value=-rate)

    def cost(self) -> dict[str, float]:
        """Per byte. Products of matrices, at 2 a multiplication and addition: a layer's inputs with W going
        forward, W with the pull on its parts going back, and the two for W's gradient, so 3 times the forward;
        the same three for the scores' weights. Then about 60 operations a cell and layer on the gates, and the
        step: about 2 operations a weight with sgd, 7 with adam (9 with a first moment), plus the table of a
        gradient that only `horizon` rows of are not zero, once in `horizon` bytes."""
        n, L = self.n, self.L
        products = 3 * (2 * 4 * n * n * (2 * L - 1) + 2 * L * n * VALUES)
        weights = sum(p.numel() for p in self.weights)
        step = dict(sgd=2, adam=9 if self.beta1 else 7)[self.opt] * weights + 4 * n * VALUES * L
        if self.fast_lr:                                                   # 6 more a weight with a fast part, 2 for the rate
            step += (8 if self.meta else 6) * sum(self.weights[i].numel() for i in self.fast_idx)
        return dict(flops_per_byte=products + 60 * n * L + 4 * VALUES + step / self.K)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, m=self.m, v=self.v, fast=self.fast, lograte=self.lograte,
                    metasq=self.metasq, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Cp=self.Cp, TC=self.TC, H=self.H, D=self.D,
                    logits=self.logits)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lograte, self.metasq = list(state['lograte']), list(state['metasq'])
        for name in ('weights', 'm', 'v', 'fast', 'X'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)
        for name in ('h', 'c', 'bytes', 'S', 'Cp', 'TC', 'H', 'D'):
            getattr(self, name).copy_(state[name])
        self.logits = state['logits'].to(self.h.device).clone()
        self.updates, self.at = state['updates'], state['at']
