"""A recurrent net (models/), trained by UORO: unbiased online recurrent optimisation (Tallec and Ollivier, 2017).

RTRL carries the sensitivity S = dh/dtheta (n_hidden, P). UORO carries a rank-one estimate of it instead, two vectors
s (n_hidden,) and th (P,) with E[s th^T] = S, at the cost of a few steps of the cell per byte instead of n_hidden.
Each step, with fresh random signs nu (n_hidden,) and J_h, J_theta as in rtrl.py (never formed: one forward-mode and one
reverse-mode product through the cell),

    s'  = J_h s,   d = nu^T J_theta,   rho0 = sqrt(|th| / (|s'| + eps)) + eps,   rho1 = sqrt(|d| / (|nu| + eps)) + eps
    s  <- rho0 s' + rho1 nu,           th <- th / rho0 + d / rho1,                 eps = 1e-7

which keeps E[s th^T] = J_h S + J_theta (the cross terms vanish because nu is symmetric) with rho0 and rho1 balancing
the two factors' sizes. When the recurrence is unstable the sensitivity itself grows without bound, and in float32 the
two vectors overflow within a few hundred thousand bytes (seen at every size, 2026-12-08); so when |s| |th| passes
CAP, or either vector stops being finite, both are reset to zero (the credit restarts from that byte) and `resets`
counts it. That is the only approximation beyond the paper's. The gradient estimate of loss_t is (dL_t/dh_t . s) th:
unbiased, with variance.

`rank` k > 1 carries k independent such pairs, s (k, n_hidden) and th (k, P), each with its own signs, and averages
their k gradient estimates: still unbiased, with 1/k of the variance, for k times the products through the cell (the
k tangents and the k cotangents go through vmap in one call each) and k times the memory. Signs come from
the algorithm's own generator, seeded from the run's seed and saved with it, so runs reproduce and resume exactly.

Here, unlike the paper's net, the readout reads h_t after step t, so the step comes before the gradient estimate.
"""
import torch
from torch.func import jvp, vjp, vmap
from .rtrl import Forward

EPS = 1e-7
CAP = 1e12                         # of |s| |th|, the scale of the rank-one estimate; healthy nets sit near 1e4


class UORO(Forward):
    def __init__(self, device: str, *, rank: int = 1, **settings):
        """rank: independent rank-one estimates averaged (1 is the paper's algorithm). settings: as rtrl.Forward."""
        super().__init__(device, **settings)
        if rank < 1:
            raise ValueError(f'rank must be at least 1, not {rank}')
        self.rank = k = rank
        self.s = torch.zeros(k, self.model.n, dtype=self.h.dtype, device=self.h.device)   # (k, n_hidden)
        self.th = torch.zeros(k, self.P, dtype=self.h.dtype, device=self.h.device)        # (k, P)
        self.th_parts = [t.view(k, *s) for t, s in zip(self.th.split(self.sizes, 1), self.shapes)]   # views of th
        self.resets = torch.zeros((), dtype=torch.long, device=self.h.device)
        self.gen = torch.Generator(device=self.h.device)
        self.gen.manual_seed(int(torch.randint(0, 2 ** 62, ())))          # from the run's seed

    def signs(self):
        """nu (rank, n_hidden): independent random signs."""
        n = self.rank * self.model.n
        return torch.randint(0, 2, (n,), generator=self.gen, device=self.h.device).to(self.h.dtype) * 2 - 1

    def learn(self, y):
        g = self._readout_backward(y)                                      # (n, n_hidden)
        parts = [self.model.rec[k].detach() for k in self.names]
        k = self.rank
        grad = torch.zeros(self.P, dtype=self.th.dtype, device=self.th.device)              # (P,)
        for t in range(len(y)):
            prev, x = self.prev[t], self.x[t]
            s = vmap(lambda v: jvp(lambda h: self._cell_parts(parts, h, x), (prev,), (v,))[1])(self.s)   # J_h s, (k, n_h)
            nu = self.signs().view(k, -1)
            d = vmap(vjp(lambda *ps: self._cell_parts(ps, prev, x), *parts)[1])(nu)      # nu^T J_theta, per weight, (k, ...)
            d_norm = torch.stack([p.flatten(1).norm(dim=1) for p in d]).norm(dim=0)      # (k,)
            rho0 = torch.sqrt(self.th.norm(dim=1) / (s.norm(dim=1) + EPS)) + EPS          # (k,)
            rho1 = torch.sqrt(d_norm / (nu.norm(dim=1) + EPS)) + EPS                       # (k,)
            self.s = rho0[:, None] * s + rho1[:, None] * nu
            self.th.div_(rho0[:, None])                                    # th <- th / rho0 + d / rho1, in place
            for th_k, d_k in zip(self.th_parts, d):
                th_k.addcdiv_(d_k, rho1.view(-1, *([1] * (d_k.dim() - 1))))
            scale = self.s.norm(dim=1) * self.th.norm(dim=1)               # (k,)
            bad = ~(torch.isfinite(scale) & (scale <= CAP))                # a mask: no wait on the device
            self.s = self.s.masked_fill(bad[:, None], 0.0)                 # (a multiply would keep inf * 0 = nan)
            self.th.masked_fill_(bad[:, None], 0.0)
            self.resets += bad.sum()
            c = self.s @ g[t]                                              # (k,)
            grad.addmv_(self.th.t(), c, alpha=1.0 / k)                     # mean over the k estimates
        self._step_with_recurrent_grad(grad)

    def cost(self):
        m = self.model
        nh, P, k = m.n, self.P, self.rank
        per_byte = (4 + 2 * k) * m.step_flops() + 4 * m.readout_flops() + 2 * k * nh
        # cell: forward in predict; in learn, forward and k tangents (jvp), and forward and the batched backward of the
        # k cotangents (vjp), which torch counts as k + 1 products; readout: forward in predict and in learn, backward;
        # g . s per rank
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=self.n * per_byte + self.optimizer.flops(),
                    pred_memory=nh,
                    learn_memory=k * (nh + P) + self.optimizer.state_numbers())

    def state(self):
        return [self.h, self.s, self.th]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), h=self.h, s=self.s,
                    th=self.th.clone(), gen=self.gen.get_state(), resets=self.resets.clone())   # th changes in place

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.h, self.s = d['h'], d['s']
        self.th.copy_(d['th'])
        self.resets = d['resets'].clone()
        self.gen.set_state(d['gen'])
