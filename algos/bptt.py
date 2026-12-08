"""RNN, trained by truncated backpropagation through time.

algo: next_n = n bytes per update; T = how many steps back the gradient reaches (T >= n; default n).

Each update runs the RNN, with autograd on, over the last T bytes: the T - n bytes kept from before, then the n new ones,
starting from the hidden state kept from just before those T bytes (no gradient flows into it). The n new bytes are
scored; the loss of each reaches back at least T - n steps. With T = n this is plain truncated BPTT; with n = 1 and T > 1
it is the online form that re-runs the last T - 1 steps every byte, with the current weights.

Carried between updates: the last T - n bytes and the hidden state before them (with T = n: just the hidden state).
"""
import torch
import torch.nn.functional as F
import model as M
import optim


class Algo:
    def __init__(self, model, cfg):
        a = cfg['algo']
        self.model, self.n = model, a['next_n']
        self.T = a.get('T', self.n)
        assert self.T >= self.n, 'T must be at least next_n'
        self.opt = optim.Opt(model.parameters(), cfg['opt'])
        self.past_h = model.h0()                                           # (n_hidden,) state before past_x[0]
        self.past_x = torch.zeros(0, dtype=torch.long, device=self.past_h.device)  # the last T - n bytes seen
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
        self.opt.zero_grad()
        F.cross_entropy(self.logits, y).backward()
        self.opt.step()
        self.logits = None

    def state(self):
        return [self.past_x, self.past_h]

    def state_dict(self):
        return dict(opt=self.opt.state_dict(), past_x=self.past_x, past_h=self.past_h)

    def load_state_dict(self, d):
        self.opt.load_state_dict(d['opt'])
        self.past_x, self.past_h = d['past_x'], d['past_h']


def cost(cfg):
    m, a = cfg['model'], cfg['algo']
    n = a['next_n']
    T = a.get('T', n)
    fwd = T * M.rnn_step_flops(m) + n * M.readout_flops(m)
    return dict(flops_per_update=3 * fwd,                                 # forward + backward (twice the forward)
                pred_memory=m['n'] + (T - n),                               # a hidden state and T - n bytes
                learn_memory=optim.state_numbers(cfg['opt'], M.n_params(m)))
