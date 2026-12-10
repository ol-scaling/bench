"""A recurrent net (models/), trained by truncated backpropagation through time.

Each update runs the RNN, with autograd on, over the last T bytes: the T - n bytes kept from before, then the n new ones,
starting from the hidden state kept from just before those T bytes (no gradient flows into it). The n new bytes are
scored; the loss of each reaches back at least T - n steps. With T = n this is plain truncated BPTT; with n = 1 and T > 1
it is the online form that re-runs the last T - 1 steps every byte, with the current weights.

Carried between updates: the last T - n bytes and the hidden state before them (with T = n: just the hidden state).
"""
import torch
import torch.nn.functional as F
import models
import optimizers
from .base import Algorithm


class BPTT(Algorithm):
    def __init__(self, device: str, *, net: dict, next_n: int, optimizer: dict, T: int | None = None):
        """net: a recurrent net's name and arguments (models/). next_n: bytes per update. optimizer: an optimiser's name and
        arguments. T: steps the gradient reaches back, at least next_n; None = next_n."""
        self.model = models.make(models.RecurrentNet, **net).to(device)
        self.n, self.T = next_n, next_n if T is None else T
        if self.T < self.n:
            raise ValueError(f'T ({T}) must be at least next_n ({next_n})')
        self.optimizer = optimizers.make(self.model.parameters(), **optimizer)
        self.past_h = self.model.h0()                                      # (n_hidden,) state before past_x[0]
        self.past_x = torch.zeros(0, dtype=torch.long, device=device)      # the last T - n bytes seen
        self.logits = None

    def next_n(self):
        return self.n

    def predict(self, x):
        n, keep = len(x), self.T - len(x)
        full = torch.cat([self.past_x, x])
        h, states = self.past_h.detach(), []
        for t in range(len(full)):
            h = self.model.step(h, full[t])
            states.append(h)
        H = torch.stack(states)                                            # (len(full), n_hidden)
        self.logits = self.model.readout(H[-n:])                           # (n, V)
        # carry forward the last `keep` bytes and the state before them
        cut = len(full) - min(keep, len(full))
        self.past_x = full[cut:]
        self.past_h = (states[cut - 1] if cut > 0 else self.past_h).detach()
        return self.logits.detach()

    def learn(self, y):
        self.optimizer.zero_grad()
        F.cross_entropy(self.logits, y).backward()
        self.optimizer.step()
        self.logits = None

    def cost(self):
        m = self.model
        fwd = self.T * m.step_flops() + self.n * m.readout_flops()
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=3 * fwd + self.optimizer.flops(),    # forward, backward (twice the forward), step
                    pred_memory=m.n + (self.T - self.n),                   # a hidden state and T - n bytes
                    learn_memory=self.optimizer.state_numbers())

    def state(self):
        return [self.past_x, self.past_h]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    past_x=self.past_x, past_h=self.past_h)

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.past_x, self.past_h = d['past_x'], d['past_h']
