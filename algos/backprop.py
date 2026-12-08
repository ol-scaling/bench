"""Transformer, trained by backpropagation (autograd) on the bytes it was given.

algo: next_n = n bytes per update; steps = optimiser steps per update (later steps recompute the forward pass on the same
bytes); context_mode = 'recompute' (the only mode so far; 'cache' is planned).

How the n bytes are run, with k = model context:
  n <  k  one row: the carried context (the last k - n bytes seen) followed by the n new bytes; the last n are scored.
          Byte i of the update sees k - n + i bytes of context.
  n >= k  n must be a multiple of k: n / k consecutive rows of k bytes, run as a batch, with no carried context (this is
          standard pretraining on consecutive windows).
"""
import torch
import torch.nn.functional as F
import model as M
import optim


class Algo:
    def __init__(self, model, cfg):
        a = cfg['algo']
        assert a.get('context_mode', 'recompute') == 'recompute', 'only context_mode=recompute is implemented'
        self.model, self.k, self.n, self.steps = model, model.context, a['next_n'], a.get('steps', 1)
        assert self.n < self.k or self.n % self.k == 0, 'next_n must be below the context or a multiple of it'
        self.opt = optim.Opt(model.parameters(), cfg['opt'])
        self.ctx = torch.zeros(0, dtype=torch.long, device=model.wte.weight.device)   # last k - 1 bytes seen
        self.inp = self.logits = None

    def next_n(self):
        return self.n

    def _forward(self, inp, n):                                            # inp (R, L) -> logits of the last n bytes, (n, V)
        return self.model(inp)[:, -n:].reshape(n, M.V)

    def predict(self, x):
        n = len(x)
        if n < self.k:
            self.inp = torch.cat([self.ctx[-(self.k - n):], x])[None]
        else:
            self.inp = x.view(n // self.k, self.k)
        self.logits = self._forward(self.inp, n)
        self.ctx = torch.cat([self.ctx, x])[max(0, len(self.ctx) + n - (self.k - 1)):]
        return self.logits.detach()

    def learn(self, y):
        for s in range(self.steps):
            logits = self.logits if s == 0 else self._forward(self.inp, len(y))
            self.opt.zero_grad()
            F.cross_entropy(logits, y).backward()
            self.opt.step()
        self.inp = self.logits = None

    def state(self):
        return [self.ctx]

    def state_dict(self):
        return dict(opt=self.opt.state_dict(), ctx=self.ctx)

    def load_state_dict(self, d):
        self.opt.load_state_dict(d['opt'])
        self.ctx = d['ctx']


def cost(cfg):
    m, a = cfg['model'], cfg['algo']
    n, k, steps = a['next_n'], m['context'], a.get('steps', 1)
    fwd = M.gpt_forward_flops(m, 1, k) if n < k else M.gpt_forward_flops(m, n // k, k)
    return dict(flops_per_update=3 * fwd * steps,                         # forward + backward (twice the forward)
                pred_memory=k - 1,                                          # carried bytes of context
                learn_memory=optim.state_numbers(cfg['opt'], M.n_params(m)))
