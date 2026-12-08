"""Optimisers and learning-rate schedules, shared by every algorithm.

A schedule depends only on the number of steps taken so far, never on a total length, so any run can stop or resume.

    opt = Opt(params, cfg);  opt.zero_grad();  ... set .grad ...;  opt.step()
"""
import math
import torch

SCHEDULES = {
    'constant': lambda step, warmup: 1.0,
    'warmup_constant': lambda step, warmup: min(1.0, (step + 1) / warmup),
    'inv_sqrt': lambda step, warmup: min((step + 1) / warmup, math.sqrt(warmup / (step + 1))),
}


class Opt:
    """cfg: name (adamw | sgd), lr, betas, momentum, weight_decay (matrices only), schedule, warmup, clip (0 = off)."""

    def __init__(self, params, cfg):
        self.params = [p for p in params if p.requires_grad]
        self.clip = cfg.get('clip', 0.0)
        wd = cfg.get('weight_decay', 0.0)
        groups = [dict(params=[p for p in self.params if p.dim() >= 2], weight_decay=wd),
                  dict(params=[p for p in self.params if p.dim() < 2], weight_decay=0.0)]
        if cfg['name'] == 'adamw':
            self.opt = torch.optim.AdamW(groups, lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))))
        elif cfg['name'] == 'sgd':
            self.opt = torch.optim.SGD(groups, lr=cfg['lr'], momentum=cfg.get('momentum', 0.0))
        else:
            raise ValueError(cfg['name'])
        rule, warmup = SCHEDULES[cfg.get('schedule', 'constant')], cfg.get('warmup', 1)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda step: rule(step, warmup))

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)

    def step(self):
        if self.clip:
            torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.sched.step()

    def state_dict(self):
        return dict(opt=self.opt.state_dict(), sched=self.sched.state_dict())

    def load_state_dict(self, d):
        self.opt.load_state_dict(d['opt'])
        self.sched.load_state_dict(d['sched'])


def state_numbers(cfg, n_params):
    """Numbers an optimiser carries between steps (its learning memory), from the config alone."""
    if cfg['name'] == 'adamw':
        return 2 * n_params
    return n_params if cfg.get('momentum', 0.0) else 0
