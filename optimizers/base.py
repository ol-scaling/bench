"""What every optimiser shares: its parameters, the learning-rate schedule, gradient clipping, and its carried state.

A subclass gives the update rule (update) and what one update costs (update_flops). The step count is kept twice: t on
the host (schedules, checkpoints) and t_dev on the device, so that a step captured in a CUDA graph (algorithms/graphed.py)
still counts; the compiled AdamW kernel reads its bias corrections from t_dev. Updates are written with torch's
foreach operations (one call over all parameters, as torch.optim does on GPU), so a step costs a handful of kernel
launches, not a handful per parameter tensor. A schedule depends only on the number of steps taken so far, never on a
total length, so any run can stop or resume.

FLOPs of an optimiser count every elementwise operation, one per element it writes (and one per element a reduction
reads), plus any matrix multiplies at 2 per multiply-add. Unlike a net's, an optimiser's elementwise work is not small:
it is a few operations per parameter per step, the same order as the net's own cost when an update is one byte.
"""
import math
from abc import ABC, abstractmethod
import torch
import metrics

SCHEDULES = {
    'constant': lambda step, warmup: 1.0,
    'warmup_constant': lambda step, warmup: min(1.0, (step + 1) / warmup),
    'inv_sqrt': lambda step, warmup: min((step + 1) / warmup, math.sqrt(warmup / (step + 1))),
}


class Optimizer(ABC):
    def __init__(self, params, *, lr: float, clip: float = 0.0, schedule: str = 'constant', warmup: int = 0):
        """lr: the peak rate, after warmup. clip: gradient norm, 0 = off. schedule: one of SCHEDULES, by step count;
        warmup: in steps."""
        if schedule not in SCHEDULES:
            raise ValueError(f'schedule must be one of {sorted(SCHEDULES)}, not {schedule!r}')
        if schedule != 'constant' and warmup < 1:
            raise ValueError(f'schedule {schedule} needs warmup >= 1')
        self.params = [p for p in params if p.requires_grad]
        self.lr, self.clip, self.schedule, self.warmup = lr, clip, schedule, warmup
        self.t = 0                                                         # steps taken
        self.t_dev = torch.zeros((), dtype=torch.float64, device=self.params[0].device)   # the same, on the device
        self.state = {}                                                    # name -> one tensor per parameter

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    folds_clip = False                     # True: update applies the clip coefficient itself, one pass fewer

    @torch.no_grad()
    def step(self):
        with metrics.phase('optimizer'):                                   # timed apart from the rest of learning
            coef = self._clip_coef() if self.clip else None
            if coef is not None and not self.folds_clip:
                torch._foreach_mul_([p.grad for p in self.params], coef)
                coef = None
            self.update(self.lr * SCHEDULES[self.schedule](self.t, self.warmup), coef)
            self.t += 1
            self.t_dev += 1                                                # in a captured step, this is what counts

    def _clip_coef(self):                                                  # as torch.nn.utils.clip_grad_norm_
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in self.params])))
        return torch.clamp(self.clip / (norm + 1e-6), max=1.0)             # a 0-d tensor; nothing waits for it

    @abstractmethod
    def update(self, lr: float, coef):
        """One step at rate lr, from each parameter's .grad. coef: None, or (when folds_clip) the 0-d tensor every
        gradient is to be scaled by first."""

    @abstractmethod
    def update_flops(self) -> int:
        """FLOPs of one update (see the module docstring for what counts)."""

    def flops(self) -> int:
        """FLOPs of one step: the update, clipping when on (a norm per parameter, the norm of those, the
        coefficient, and scaling every gradient), and the device step count."""
        P, k = sum(p.numel() for p in self.params), len(self.params)
        return self.update_flops() + (2 * P + k + 4 if self.clip else 0) + 1

    def state_numbers(self) -> int:
        """Numbers carried between steps (learning memory)."""
        return sum(t.numel() for ts in self.state.values() for t in ts)

    def state_dict(self):
        return dict(t=self.t, state=self.state)

    def load_state_dict(self, d):
        self.t, self.state = d['t'], d['state']
        self.t_dev.fill_(self.t)
