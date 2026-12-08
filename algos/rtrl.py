"""RNN, trained by real-time recurrent learning (exact forward-mode gradient).

algo: next_n = n bytes per update.

Carried: the hidden state h (n_hidden,) and the sensitivity S = dh/dtheta (n_hidden, P) of the current state to the P
recurrent weights theta, through the whole past. Each step, with J_h = dh_t/dh_{t-1} and J_theta = the direct dh_t/dtheta,

    S_t = J_h S_{t-1} + J_theta,      d loss_t / d theta = (d loss_t / d h_t) S_t

so the gradient reaches back to the first byte. S is carried across updates as it is; past steps keep the Jacobians of the
weights they ran with (the usual online approximation; exact while the weights do not change).

The Jacobians come from torch.func.jacrev, so any cell in model.py works. The readout is trained by autograd directly.
"""
import torch
import torch.nn.functional as F
from torch.func import jacrev
import model as M
import optim


class Algo:
    def __init__(self, model, cfg):
        self.model, self.n = model, cfg['algo']['next_n']
        self.names = list(model.rec.keys())
        self.shapes = [model.rec[k].shape for k in self.names]
        self.sizes = [model.rec[k].numel() for k in self.names]
        self.opt = optim.Opt(model.parameters(), cfg['opt'])
        self.h = model.h0()                                                # (n_hidden,)
        self.S = torch.zeros(model.n, sum(self.sizes), dtype=self.h.dtype, device=self.h.device)   # (n_hidden, P)
        self.prev = self.x = self.H = None

    def next_n(self):
        return self.n

    def _cell(self, theta, h, x):                                          # the cell as a function of the flat weights
        p = {k: t.view(s) for k, t, s in zip(self.names, theta.split(self.sizes), self.shapes)}
        return M.cell(p, h, x, self.model.kind)

    @torch.no_grad()
    def predict(self, x):
        prev, H, h = [], [], self.h
        for t in range(len(x)):
            prev.append(h)
            h = self.model.step(h, x[t])
            H.append(h)
        self.prev, self.x, self.H, self.h = torch.stack(prev), x, torch.stack(H), h   # prev, H: (n, n_hidden)
        return self.model.readout(self.H)

    def learn(self, y):
        self.opt.zero_grad()
        H = self.H.clone().requires_grad_(True)
        F.cross_entropy(self.model.readout(H), y).backward()      # readout gradients, and g = dL/dH
        g = H.grad                                                         # (n, n_hidden)
        theta = torch.cat([self.model.rec[k].detach().flatten() for k in self.names])
        grad = torch.zeros_like(theta)
        for t in range(len(y)):
            J_theta, J_h = jacrev(self._cell, argnums=(0, 1))(theta, self.prev[t], self.x[t])
            self.S = J_h @ self.S + J_theta
            grad += g[t] @ self.S
        for k, gk, s in zip(self.names, grad.split(self.sizes), self.shapes):
            self.model.rec[k].grad = gk.view(s).clone()
        self.opt.step()
        self.prev = self.x = self.H = None

    def state(self):
        return [self.h, self.S]

    def state_dict(self):
        return dict(opt=self.opt.state_dict(), h=self.h, S=self.S)

    def load_state_dict(self, d):
        self.opt.load_state_dict(d['opt'])
        self.h, self.S = d['h'], d['S']


def cost(cfg):
    m, n = cfg['model'], cfg['algo']['next_n']
    nh = m['n']
    P = M.n_params(m) - nh * M.V - M.V                                    # recurrent weights only
    cell, ro = M.rnn_step_flops(m), M.readout_flops(m)
    per_byte = (2 + 2 * nh) * cell + 4 * ro + 2 * nh * nh * P + 2 * nh * P
    # cell: forward in predict and inside jacrev, plus one backward per row of the Jacobian; readout: forward in predict
    # and in learn, backward; S update J_h S; gradient g S
    return dict(flops_per_update=n * per_byte,
                pred_memory=nh,
                learn_memory=nh * P + optim.state_numbers(cfg['opt'], M.n_params(m)))
