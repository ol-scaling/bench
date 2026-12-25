"""rnn-bptt-lstm-fast with a net that does not depend on the size of its weights.

The parent's weights walk at Adam's fixed step: their root mean square is lr times the root of the number of
changes (0.9 at 10 MB, 3.0 at 100 MB, at every width). A cell sums a row of them, so what the gates are given
grows with the stream and with the width until they saturate; the parent's widest net comes apart before 100 MB.
Three changes to the net, each a switch, each from Bellard's NNCP (2019, section 2):

  norm   each of a layer's four parts (forget, in, out, new) is brought to mean 0 and deviation 1 over the layer's
         cells, then given a gain and a bias a cell (layer normalisation). The parts no longer change when W and
         the table are scaled: the walk then only lowers the rate relative to the weights, as 1 / |w|.
  bound  c = f c + min(1 - f, i) j and h = o c: the cell stays within -1 and 1 without a tanh.
  dense  a layer reads every layer under it, not only the one just under.

And one to the step: `decay` > 0 gives the slow part the rate lr / sqrt(1 + bytes / decay), the schedule of
rnn-eprop-stack-decay; the fast part's rate stays its own. With all four off this is the parent, to the bit.
The gradient is exact over the window, as in the parent; the passes back through the normalisation and the
minimum are written out in `change`.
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
                 meta: float = 0.0, meta_each: bool = False, norm: bool = False, bound: bool = False,
                 dense: bool = False, norm_eps: float = 1e-5, decay: float = 0.0) -> None:
        if opt not in ('sgd', 'adam'):
            raise ValueError(f'opt must be sgd or adam, not {opt!r}')
        if fast_lr and opt != 'adam':
            raise ValueError('the fast part is written for opt adam only')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        n, L, K = cells, layers, horizon
        self.n, self.L, self.K, self.lr, self.opt, self.beta1, self.beta2, self.eps = n, L, K, lr, opt, beta1, beta2, eps
        self.norm, self.bound, self.dense, self.norm_eps, self.decay = norm, bound, dense, norm_eps, float(decay)
        self.rows = [n * (layer + 1) if dense else (2 * n if layer else n) for layer in range(L)]   # what a layer reads

        def start(rows: int, cols: int, spread: float) -> Tensor:
            return ((torch.rand(rows, cols) * 2 - 1) * spread).to(device)
        spread = 0.2                                                       # lstm-compress's, for the table and the scores
        # Per layer: table (256, 4n), the row a byte adds to the four parts of every cell (forget, in, out, new);
        # W (n or 2n, 4n), from its own outputs a byte ago and then from the layer under it, started uniform with
        # variance 1 / rows, so that what a cell is given does not grow with the width; bias (4n), forget at 1.
        self.table = [start(VALUES, 4 * n, spread) for _ in range(L)]
        self.W = [start(self.rows[layer], 4 * n, math.sqrt(3.0 / self.rows[layer])) for layer in range(L)]
        self.bias = [torch.zeros(4 * n, device=device) for _ in range(L)]
        for b in self.bias:
            b[:n] = 1.0
        self.out = start(L * n, VALUES, spread)
        self.out_bias = torch.zeros(VALUES, device=device)
        self.gain = [torch.ones(4 * n, device=device) for _ in range(L)] if norm else []   # after the normalisation
        self.weights = [*self.table, *self.W, *self.bias, self.out, self.out_bias, *self.gain]
        self.m = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' and beta1 else []
        self.v = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' else []
        self.updates = 0
        # Kept: the sum (the weight, in self.weights) and the fast part.
        self.fast_lr, self.fast_decay = fast_lr, fast_decay
        self.fast = [torch.zeros_like(p) for p in self.weights] if fast_lr else []
        self.meta, self.meta_each = meta, meta_each
        self.lograte = [math.log(fast_lr) if fast_lr else 0.0 for _ in self.weights]
        self.metasq = [0.0 for _ in self.weights]
        groups = dict(table=range(0, L), rec=range(L, 2 * L), out=range(3 * L, 3 * L + 2),
                      bias=[*range(2 * L, 3 * L), *range(3 * L + 2, len(self.weights))])
        self.fast_idx = set(range(len(self.weights))) if fast_on == 'all' else set(i for name in fast_on.split('+') for i in groups[name])
        # The state, and what the window's bytes left behind for the backward pass, one row a byte.
        self.h = torch.zeros(L, n, device=device)
        self.c = torch.zeros(L, n, device=device)
        self.at = 0                                                        # bytes of the window whose scores are out
        self.bytes = torch.zeros(K, dtype=torch.long, device=device)       # the byte each step read
        self.X = [torch.zeros(K, self.rows[layer], device=device) for layer in range(L)]   # what W was given
        self.S = torch.zeros(L, K, 4 * n, device=device)                   # the four parts, squashed
        self.Cp = torch.zeros(L, K, n, device=device)                      # the cell states before the step
        self.TC = torch.zeros(L, K, n, device=device)                      # tanh of the cell states after it (with bound: the states)
        self.XH = torch.zeros(L, K, 4, n, device=device)                   # the four parts at mean 0 and deviation 1
        self.SG = torch.zeros(L, K, 4, 1, device=device)                   # the deviations they had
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
            if layer:                                                      # the layers under it have already moved on to this byte
                x[n:] = self.h[:layer].reshape(-1) if self.dense else self.h[layer - 1]
            pre = x @ self.W[layer]
            pre += self.table[layer][byte]
            if self.norm:
                u = pre.view(4, n)
                u = u - u.mean(1, keepdim=True)
                sg = u.pow(2).mean(1, keepdim=True).sqrt_()
                xh = u / (sg + self.norm_eps)
                self.XH[layer, t] = xh
                self.SG[layer, t] = sg
                pre = xh.reshape(-1) * self.gain[layer]
            pre += self.bias[layer]
            s = self.S[layer, t]
            torch.sigmoid(pre[:3 * n], out=s[:3 * n])
            torch.tanh(pre[3 * n:], out=s[3 * n:])
            self.Cp[layer, t] = self.c[layer]
            if self.bound:
                c = torch.addcmul(s[:n] * self.c[layer], torch.minimum(1 - s[:n], s[n:2 * n]), s[3 * n:])
                self.c[layer] = c
                self.TC[layer, t] = c
                self.h[layer] = s[2 * n:3 * n] * c
            else:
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
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts as W and the table gave them
        DG = DP if not self.norm else torch.zeros_like(DP)                 # and on them after the gain, before squashing
        dh_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through W
        dc_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through the cell
        for t in range(K - 1, -1, -1):
            under = torch.zeros(L, n, device=DH.device)                    # from the layers over a layer, at this byte
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                f, i, o, j = s[:n], s[n:2 * n], s[2 * n:3 * n], s[3 * n:]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer] + under[layer]
                dg = DG[layer, t]
                tc = self.TC[layer, t]
                if self.bound:
                    dc = dc_later[layer] + dh * o
                    took_i = i < 1 - f                                     # where min(1 - f, i) is i
                    pull = dc * j
                    torch.sub(dc * self.Cp[layer, t], pull * (~took_i), out=dg[:n])
                    torch.mul(pull, took_i, out=dg[n:2 * n])
                    torch.mul(dh, tc, out=dg[2 * n:3 * n])
                    torch.mul(dc, torch.where(took_i, i, 1 - f), out=dg[3 * n:])
                else:
                    dc = torch.addcmul(dc_later[layer], dh * o, 1 - tc * tc)
                    torch.mul(dc, self.Cp[layer, t], out=dg[:n])
                    torch.mul(dc, j, out=dg[n:2 * n])
                    torch.mul(dh, tc, out=dg[2 * n:3 * n])
                    torch.mul(dc, i, out=dg[3 * n:])
                dg *= SD[layer, t]
                dc_later[layer] = dc * f
                dp = dg
                if self.norm:                                              # back through (u - mean) / (deviation + eps)
                    xh, sg = self.XH[layer, t], self.SG[layer, t]
                    dx = (dg * self.gain[layer]).view(4, n)
                    back = (dx - dx.mean(1, keepdim=True)) / (sg + self.norm_eps)
                    back -= xh * ((dx * xh).mean(1, keepdim=True) / sg.clamp(min=1e-30))
                    dp = DP[layer, t]
                    dp.copy_(back.reshape(-1))
                back = self.W[layer] @ dp
                dh_later[layer] = back[:n]
                if layer and self.dense:
                    under[:layer] += back[n:].view(layer, n)
                elif layer:
                    under[layer - 1] += back[n:]
        grads = [torch.zeros_like(p).index_add_(0, self.bytes, DP[layer]) for layer, p in enumerate(self.table)]
        grads += [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DG[layer].sum(0) for layer in range(L)]
        grads += [self.H.t() @ self.D, self.D.sum(0)]
        if self.norm:
            grads += [(DG[layer] * self.XH[layer].reshape(K, 4 * n)).sum(0) for layer in range(L)]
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
        lr = self.lr / math.sqrt(1 + (self.updates - 1) * K / self.decay) if self.decay else self.lr
        rate = lr * fix / (1 - self.beta1 ** self.updates) if self.beta1 else lr * fix
        for i, (p, g, v) in enumerate(zip(self.weights, grads, self.v)):
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            if self.beta1:
                g = self.m[i].lerp_(g, 1 - self.beta1)
            den = v.sqrt().add_(self.eps * fix)
            if self.fast_lr and i in self.fast_idx:
                f = self.fast[i]
                p.sub_(f, alpha=self.fast_decay)
                ratio = math.exp(self.lograte[i]) / lr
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
        products = 3 * (2 * 4 * n * sum(self.rows) + 2 * L * n * VALUES)
        weights = sum(p.numel() for p in self.weights)
        step = dict(sgd=2, adam=9 if self.beta1 else 7)[self.opt] * weights + 4 * n * VALUES * L
        if self.fast_lr:                                                   # 6 more a weight with a fast part, 2 for the rate
            step += (8 if self.meta else 6) * sum(self.weights[i].numel() for i in self.fast_idx)
        gates = (60 + (100 if self.norm else 0)) * n * L                   # the normalisation: about 25 a part and cell, there and back
        return dict(flops_per_byte=products + gates + 4 * VALUES + step / self.K)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, m=self.m, v=self.v, fast=self.fast, lograte=self.lograte,
                    metasq=self.metasq, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Cp=self.Cp, TC=self.TC, H=self.H, D=self.D,
                    XH=self.XH, SG=self.SG, logits=self.logits)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lograte, self.metasq = list(state['lograte']), list(state['metasq'])
        for name in ('weights', 'm', 'v', 'fast', 'X'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)
        for name in ('h', 'c', 'bytes', 'S', 'Cp', 'TC', 'H', 'D', 'XH', 'SG'):
            getattr(self, name).copy_(state[name])
        self.logits = state['logits'].to(self.h.device).clone()
        self.updates, self.at = state['updates'], state['at']
