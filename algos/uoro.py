"""A recurrent net (models/), trained by UORO: unbiased online recurrent optimisation (Tallec and Ollivier, 2017).

RTRL carries the sensitivity S = dh/dtheta (n_hidden, P). UORO carries a rank-one estimate of it instead, two vectors
s (n_hidden,) and th (P,) with E[s th^T] = S, at the cost of a few steps of the cell per byte instead of n_hidden.
Each step, with fresh random signs nu (n_hidden,) and J_h, J_theta as in rtrl.py (never formed: one forward-mode and one
reverse-mode product through the cell),

    s'  = J_h s,   d = nu^T J_theta,   rho0 = sqrt(|th| / (|s'| + eps)) + eps,   rho1 = sqrt(|d| / (|nu| + eps)) + eps
    s  <- rho0 s' + rho1 nu,           th <- th / rho0 + d / rho1,                 eps = 1e-7

which keeps E[s th^T] = J_h S + J_theta (the cross terms vanish because nu is symmetric) with rho0 and rho1 balancing
the two factors' sizes. The gradient estimate of loss_t is (dL_t/dh_t . s) th: unbiased, with variance. Signs come from
the algorithm's own generator, seeded from the run's seed and saved with it, so runs reproduce and resume exactly.

Here, unlike the paper's net, the readout reads h_t after step t, so the step comes before the gradient estimate.
"""
import torch
from torch.func import jvp, vjp
from .rtrl import Forward

EPS = 1e-7


class UORO(Forward):
    def __init__(self, device: str, **settings):
        """settings: as rtrl.Forward."""
        super().__init__(device, **settings)
        self.s = torch.zeros(self.model.n, dtype=self.h.dtype, device=self.h.device)      # (n_hidden,)
        self.th = torch.zeros(self.P, dtype=self.h.dtype, device=self.h.device)           # (P,)
        self.th_parts = self.split(self.th)                                # views, updated in place with th
        self.gen = torch.Generator(device=self.h.device)
        self.gen.manual_seed(int(torch.randint(0, 2 ** 62, ())))          # from the run's seed

    def signs(self):
        """nu (n_hidden,): independent random signs."""
        return torch.randint(0, 2, (self.model.n,), generator=self.gen, device=self.h.device).to(self.h.dtype) * 2 - 1

    def learn(self, y):
        g = self._readout_backward(y)                                      # (n, n_hidden)
        parts = [self.model.rec[k].detach() for k in self.names]
        grad = None                                                        # (P,)
        for t in range(len(y)):
            prev, x = self.prev[t], self.x[t]
            _, s = jvp(lambda h: self._cell_parts(parts, h, x), (prev,), (self.s,))      # J_h s
            nu = self.signs()
            d = vjp(lambda *ps: self._cell_parts(ps, prev, x), *parts)[1](nu)            # nu^T J_theta, per weight
            rho0 = torch.sqrt(self.th.norm() / (s.norm() + EPS)) + EPS
            rho1 = torch.sqrt(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(d))) / (nu.norm() + EPS)) + EPS
            self.s = rho0 * s + rho1 * nu
            self.th.div_(rho0)                                             # th <- th / rho0 + d / rho1, in place
            for th_k, d_k in zip(self.th_parts, d):
                th_k.addcdiv_(d_k, rho1)
            c = g[t] @ self.s
            grad = self.th * c if grad is None else grad.addcmul_(self.th, c)
        self._step_with_recurrent_grad(grad)

    def cost(self):
        m = self.model
        nh, P = m.n, self.P
        per_byte = 6 * m.step_flops() + 4 * m.readout_flops() + 2 * nh
        # cell: forward in predict; in learn, forward and tangent (jvp), and forward and backward (vjp; torch's backward
        # of a product costs two); readout: forward in predict and in learn, backward; g . s
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=self.n * per_byte + self.optimizer.flops(),
                    pred_memory=nh,
                    learn_memory=nh + P + self.optimizer.state_numbers())

    def state(self):
        return [self.h, self.s, self.th]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), h=self.h, s=self.s,
                    th=self.th.clone(), gen=self.gen.get_state())           # th changes in place

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.h, self.s = d['h'], d['s']
        self.th.copy_(d['th'])
        self.gen.set_state(d['gen'])
