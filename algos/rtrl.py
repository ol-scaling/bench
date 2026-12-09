"""A recurrent net (models/), trained by real-time recurrent learning (exact forward-mode gradient).

Carried: the hidden state h (n_hidden,) and the sensitivity S = dh/dtheta (n_hidden, P) of the current state to the P
recurrent weights theta, through the whole past. Each step, with J_h = dh_t/dh_{t-1} and J_theta = the direct dh_t/dtheta,

    S_t = J_h S_{t-1} + J_theta,      d loss_t / d theta = (d loss_t / d h_t) S_t

so the gradient reaches back to the first byte. S is carried across updates as it is; past steps keep the Jacobians of the
weights they ran with (the usual online approximation; exact while the weights do not change).

The Jacobians come from torch.func.jacrev applied to the net's step_with, so any recurrent net works; those of the n
steps of an update are computed in one batched call (vmap). The readout is trained by autograd directly.
"""
import torch
import torch.nn.functional as F
from torch.func import jacrev, vmap
import models
import optimizers
from .base import Algorithm


class Forward(Algorithm):
    """What RTRL and its approximations share: the net runs forward with no graph kept; the readout is trained by
    autograd; the recurrent weights are seen as one flat vector theta (P,), so that the step is a function of theta.
    A subclass carries (an estimate of) the sensitivity of h to theta and turns it into the gradient in learn.

    The recurrent weights live in theta: each is a view of its slice, so theta is never assembled by copying, and the
    gradient (P,) is handed to the optimiser as views of its slices, not copied either."""

    def __init__(self, device: str, *, net: dict, next_n: int, optimizer: dict):
        """net: a recurrent net's name and arguments (models/). next_n: bytes per update. optimizer: an optimiser's name
        and arguments."""
        self.model = m = models.make(models.RecurrentNet, **net).to(device)
        self.n = next_n
        self.names = list(m.rec.keys())
        self.shapes = [m.rec[k].shape for k in self.names]
        self.sizes = [m.rec[k].numel() for k in self.names]
        self.P = sum(self.sizes)
        self.theta = torch.cat([m.rec[k].detach().flatten() for k in self.names])   # (P,), the weights' storage
        for k, piece in zip(self.names, self.split(self.theta)):
            m.rec[k].data = piece                                          # loading a checkpoint copies into it
        self.optimizer = optimizers.make(m.parameters(), **optimizer)
        self.h = m.h0()                                                    # (n_hidden,)
        self.prev = self.x = self.H = None

    def next_n(self):
        return self.n

    def split(self, flat):
        """Views of a flat (P,) vector, one per recurrent weight, in the weights' shapes."""
        return [t.view(s) for t, s in zip(flat.split(self.sizes), self.shapes)]

    def _cell(self, theta, h, x):                                          # the cell as a function of the flat weights
        return self._cell_parts(self.split(theta), h, x)

    def _cell_parts(self, parts, h, x):                                    # ... and of the weights one by one
        return self.model.step_with(dict(zip(self.names, parts)), h, x)

    @torch.no_grad()
    def predict(self, x):
        prev, H, h = [], [], self.h
        for t in range(len(x)):
            prev.append(h)
            h = self.model.step(h, x[t])
            H.append(h)
        self.prev, self.x, self.H = torch.stack(prev), x, torch.stack(H)   # prev, H: (n, n_hidden)
        self.h.copy_(h)                                                    # in place: the carried state keeps its address
        return self.model.readout(self.H)

    def _readout_backward(self, y):
        """Zero the gradients, backpropagate the loss through the readout only; returns g = dL/dH (n, n_hidden)."""
        self.optimizer.zero_grad()
        H = self.H.clone().requires_grad_(True)
        F.cross_entropy(self.model.readout(H), y).backward()
        return H.grad

    def _step_with_recurrent_grad(self, grad):                             # grad (P,), fresh: set it, take the step
        for k, gk in zip(self.names, self.split(grad)):
            self.model.rec[k].grad = gk
        self.optimizer.step()
        self.prev = self.x = self.H = None


class RTRL(Forward):
    def __init__(self, device: str, **settings):
        """settings: as Forward."""
        super().__init__(device, **settings)
        self.S = torch.zeros(self.model.n, self.P, dtype=self.h.dtype, device=self.h.device)   # (n_hidden, P)

    def learn(self, y):
        g = self._readout_backward(y)                                      # (n, n_hidden)
        theta = self.theta
        grad = torch.zeros_like(theta)
        J_theta, J_h = vmap(jacrev(self._cell, argnums=(0, 1)), in_dims=(None, 0, 0))(theta, self.prev, self.x)
        for t in range(len(y)):                            # J_theta[t] (n_hidden, P), J_h[t] (n_hidden, n_hidden)
            self.S = J_h[t] @ self.S + J_theta[t]
            grad += g[t] @ self.S
        self._step_with_recurrent_grad(grad)

    def cost(self):
        m = self.model
        nh, P = m.n, self.P
        per_byte = (2 + 2 * nh) * m.step_flops() + 4 * m.readout_flops() + 2 * nh * nh * P + 2 * nh * P
        # cell: forward in predict and inside jacrev, plus one backward per row of the Jacobian; readout: forward in
        # predict and in learn, backward; S update J_h S; gradient g S
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=self.n * per_byte + self.optimizer.flops(),
                    pred_memory=nh,
                    learn_memory=nh * P + self.optimizer.state_numbers())

    def state(self):
        return [self.h, self.S]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), h=self.h, S=self.S)

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.h, self.S = d['h'], d['S']
