"""AdamW (Loshchilov and Hutter, 2019), as torch.optim.AdamW computes it.

Three kernels for the same update, chosen by `kernel`. The arithmetic, and so the FLOPs, are the same; they differ in
how much memory moves, which is what a step costs when an update is one byte and the step runs once per byte.
  compiled (default): one pointwise kernel per weight, from adamw_step below through torch.compile, which also applies
    the clip coefficient, so a step is one read of the gradient and one read and write of the weight and both moments
    (7 passes). On an A40 it runs at the copy bandwidth. Without a GPU the same function runs as written.
  fused: torch's fused kernel, the same 7 passes but at half the bandwidth on an A40, plus a pass to clip.
  foreach: the update written out in foreach operations, seven passes (eight with decay) each reading and writing whole
    tensors, plus a pass to clip. The one the FLOP tests count.
"""
import math
import torch
from .base import Optimizer


def adamw_step(p, g, m, v, coef, step_size, bc2, keep, b1, b2, eps):
    """One AdamW update, in place, on flat views p, g, m, v (P,). The per-step scalars are 0-d tensors in p's dtype,
    so that a changing rate or step count does not recompile: coef scales g first (clipping; None when off),
    step_size = lr / (1 - b1^t), bc2 = sqrt(1 - b2^t), keep = 1 - lr * weight_decay (None when the weight is not
    decayed). b1, b2, eps: numbers. Inductor fuses all of it into one pass; the scalars are computed outside, because
    inside it would compute them again for every element."""
    if coef is not None:
        g = g * coef
    if keep is not None:
        p.mul_(keep)
    m.lerp_(g, 1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    p.sub_(step_size * m / (torch.sqrt(v) / bc2 + eps))


KERNELS = ('compiled', 'fused', 'foreach')


class AdamW(Optimizer):
    def __init__(self, params, *, betas: tuple[float, float] = (0.9, 0.999), weight_decay: float = 0.0,
                 eps: float = 1e-8, kernel: str = 'compiled', **shared):
        """betas: decay of the first and second moments. weight_decay: decoupled, on matrices only. kernel: one of
        KERNELS (see the module docstring; the same numbers to rounding). shared: lr, clip, schedule, warmup
        (base.Optimizer)."""
        super().__init__(params, **shared)
        if kernel not in KERNELS:
            raise ValueError(f'kernel must be one of {KERNELS}, not {kernel!r}')
        self.betas, self.weight_decay, self.eps, self.kernel = tuple(betas), weight_decay, eps, kernel
        self.state = dict(m=[torch.zeros_like(p) for p in self.params], v=[torch.zeros_like(p) for p in self.params])
        self.folds_clip = kernel == 'compiled'
        if self.folds_clip:
            p = self.params[0]
            self.scalars = torch.zeros(3, dtype=p.dtype, device=p.device)  # step_size, bc2, keep: filled each step
            self.step_fn = torch.compile(adamw_step, dynamic=True) if p.device.type == 'cuda' else adamw_step

    def update(self, lr, coef):
        if self.kernel == 'compiled':
            return self._compiled(lr, coef)
        if self.kernel == 'fused':
            return self._fused(lr)
        b1, b2 = self.betas
        t = self.t + 1
        step_size, bc2_sqrt = lr / (1 - b1 ** t), math.sqrt(1 - b2 ** t)
        ps, gs, m, v = self.params, [p.grad for p in self.params], self.state['m'], self.state['v']
        if self.weight_decay:
            torch._foreach_mul_([p for p in ps if p.dim() >= 2], 1 - lr * self.weight_decay)
        torch._foreach_lerp_(m, gs, 1 - b1)
        torch._foreach_mul_(v, b2)
        torch._foreach_addcmul_(v, gs, gs, 1 - b2)
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, bc2_sqrt)
        torch._foreach_add_(denom, self.eps)
        torch._foreach_addcdiv_(ps, m, denom, -step_size)

    def _compiled(self, lr, coef):
        b1, b2 = self.betas
        t = self.t_dev + 1                                                 # on the device (float64), so a captured step
        self.scalars[0].copy_(lr / (1 - b1 ** t))                          # keeps its bias corrections moving
        self.scalars[1].copy_((1 - b2 ** t).sqrt())
        self.scalars[2].fill_(1 - lr * self.weight_decay)
        step_size, bc2, keep = self.scalars
        for p, m, v in zip(self.params, self.state['m'], self.state['v']):
            self.step_fn(p.view(-1), p.grad.view(-1), m.view(-1), v.view(-1), coef, step_size, bc2,
                         keep if self.weight_decay and p.dim() >= 2 else None, b1, b2, self.eps)

    def _fused(self, lr):
        b1, b2 = self.betas
        step = torch.full((), float(self.t + 1), dtype=torch.float32, device=self.params[0].device)  # bias correction
        mats = [i for i, p in enumerate(self.params) if p.dim() >= 2 and self.weight_decay]
        groups = [(mats, self.weight_decay), ([i for i in range(len(self.params)) if i not in mats], 0.0)]
        grads = [p.grad for p in self.params]
        for idx, decay in groups:
            if idx:
                ps, gs, m, v = ([ts[i] for i in idx] for ts in (self.params, grads, self.state['m'], self.state['v']))
                torch._fused_adamw_(ps, gs, m, v, [], [step] * len(idx), lr=lr, beta1=b1, beta2=b2, weight_decay=decay,
                                    eps=self.eps, amsgrad=False, maximize=False)

    def update_flops(self):
        P = sum(p.numel() for p in self.params)
        decayed = sum(p.numel() for p in self.params if p.dim() >= 2) if self.weight_decay else 0
        return 7 * P + decayed                     # lerp, mul, addcmul, sqrt, div, add, addcdiv; decay
