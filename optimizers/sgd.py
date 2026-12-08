"""Stochastic gradient descent with optional heavy-ball momentum, written out as torch.optim.SGD computes it."""
import torch
from .base import Optimizer


class SGD(Optimizer):
    def __init__(self, params, *, momentum: float = 0.0, weight_decay: float = 0.0, **shared):
        """momentum: 0 = none (and no state). weight_decay: added to the gradient (L2), on matrices only. shared: lr,
        clip, schedule, warmup (base.Optimizer)."""
        super().__init__(params, **shared)
        self.momentum, self.weight_decay = momentum, weight_decay
        if momentum:
            self.state = dict(buf=[torch.zeros_like(p) for p in self.params])

    def update(self, lr, coef):
        ps, gs = self.params, [p.grad for p in self.params]
        if self.weight_decay:
            mats = [i for i, p in enumerate(ps) if p.dim() >= 2]
            decayed = torch._foreach_add([gs[i] for i in mats], [ps[i] for i in mats], alpha=self.weight_decay)
            for i, g in zip(mats, decayed):
                gs[i] = g
        if self.momentum:
            torch._foreach_mul_(self.state['buf'], self.momentum)
            torch._foreach_add_(self.state['buf'], gs)
            gs = self.state['buf']
        torch._foreach_add_(ps, gs, alpha=-lr)

    def update_flops(self):
        P = sum(p.numel() for p in self.params)
        decayed = sum(p.numel() for p in self.params if p.dim() >= 2) if self.weight_decay else 0
        return P + decayed + (2 * P if self.momentum else 0)
