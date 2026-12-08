"""A window net (models/, e.g. GPT), trained by backpropagation (autograd) on windows of the bytes it was given.

How the n = next_n bytes of an update are run, with k = context:
  n <  k  one row: the carried context (the last k - n bytes seen) followed by the n new bytes; the last n are scored.
          Byte i of the update sees k - n + i bytes of context. Carried: those k - n bytes.
  n >= k  n must be a multiple of k: n / k consecutive rows of k bytes, run as a batch, with no carried context (this is
          standard pretraining on consecutive windows). Carried: nothing.
Context is always recomputed ('cache' is planned).
"""
import torch
import torch.nn.functional as F
import models
import optimizers
from data import V
from .base import Algorithm


class WindowBackprop(Algorithm):
    def __init__(self, device: str, *, net: dict, next_n: int, optimizer: dict, steps: int = 1):
        """net: a window net's name and arguments (models/). next_n: bytes per update. optimizer: an optimiser's name and
        arguments. steps: optimiser steps per update (later steps recompute the forward pass on the same bytes)."""
        self.model = models.make(models.WindowNet, **net).to(device)
        self.k, self.n, self.steps = self.model.context, next_n, steps
        if not (self.n < self.k or self.n % self.k == 0):
            raise ValueError(f'next_n ({next_n}) must be below the context ({self.k}) or a multiple of it')
        self.optimizer = optimizers.make(self.model.parameters(), **optimizer)
        self.keep = max(self.k - self.n, 0)                                # bytes of context carried
        self.ctx = torch.zeros(0, dtype=torch.long, device=device)         # the last `keep` bytes seen
        self.inp = self.logits = None

    def next_n(self):
        return self.n

    def _forward(self, inp, n):                                            # inp (R, L) -> logits of the last n bytes, (n, V)
        return self.model(inp)[:, -n:].reshape(n, V)

    def predict(self, x):
        n = len(x)
        if n < self.k:
            self.inp = torch.cat([self.ctx, x])[None]
        else:
            self.inp = x.view(n // self.k, self.k)
        self.logits = self._forward(self.inp, n)
        if self.keep:
            self.ctx = torch.cat([self.ctx, x])[-self.keep:]
        return self.logits.detach()

    def learn(self, y):
        for s in range(self.steps):
            logits = self.logits if s == 0 else self._forward(self.inp, len(y))
            self.optimizer.zero_grad()
            F.cross_entropy(logits, y).backward()
            self.optimizer.step()
        self.inp = self.logits = None

    def cost(self):
        n, k = self.n, self.k
        fwd = self.model.forward_flops(1, k) if n < k else self.model.forward_flops(n // k, k)
        return dict(params=sum(p.numel() for p in self.model.parameters()),
                    flops_per_update=(3 * fwd + self.optimizer.flops()) * self.steps,   # forward, backward (twice the
                                                                          # forward), the optimiser's step
                    pred_memory=self.keep,                                  # carried bytes of context
                    learn_memory=self.optimizer.state_numbers())

    def state(self):
        return [self.ctx]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), ctx=self.ctx)

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.ctx = d['ctx']
