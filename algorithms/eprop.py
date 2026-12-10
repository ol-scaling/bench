"""A recurrent net (models/), trained by e-prop: eligibility propagation (Bellec et al., 2020), the diagonal of RTRL.

RTRL carries S = dh/dtheta (n_hidden, P) through J_h, the coupling between every pair of units. E-prop keeps, for each
weight, only the path through the one unit it feeds: with owner(p) the unit that weight p feeds directly (in these
one-layer cells every recurrent weight feeds exactly one unit: a row of W, a column of E, an entry of b), the
eligibility trace e (P,) and the gradient of loss_t are

    e_p <- a_t[i] e_p + d_t[p],   i = owner(p);     d loss_t / d theta_p ~ g_t[i] e_p

with a_t = dh_t[i]/dh_{t-1}[i] the self-coupling (the net's diag_jacobian), d_t = dh_t[owner(p)]/dtheta_p the direct
term (the net's direct_terms, in closed form) and g_t = dL_t/dh_t the learning signal, which comes through the readout
exactly (symmetric e-prop). Memory P, like the weights. Biased: credit through other units is dropped, so a unit learns
only from what it did to its own next state and the readout, never from what it did to the rest of the net.

The input table E (256, n_hidden) holds most of P and its direct term is one row per step (the byte's), so its trace
is advanced once per update of T steps instead of once per step. Over the update, with D_t = a_1 ... a_t (products
per unit, D_0 = 1) and S_t = a_{t+1} ... a_T, the recursion unrolls to

    e_E(T) = e_E(0) D_T + sum_t onehot(x_t) u_t S_t,
    grad_E = e_E(0) sum_t D_t g_t + sum_t onehot(x_t) u_t B_t,     B_t = g_t + a_{t+1} B_{t+1}

(u_t the table's direct row; all products per unit, i.e. per column): two passes over E per update and T rows,
instead of 3 T passes. No division anywhere, so the result is the per-step recursion's up to rounding (the tests
compare them). The other weights (W, b) get the per-step recursion, in their own shapes, so no gathers.
"""
import torch
from .rtrl import Forward


class EProp(Forward):
    capturable = True                      # its update can be replayed as a CUDA graph (algorithms/graphed.py)

    def __init__(self, device: str, **settings):
        """settings: as rtrl.Forward. The net must give owners(), diag_jacobian() and direct_terms(), and name its
        input_table; every other recurrent weight must feed the unit of its first index."""
        super().__init__(device, **settings)
        m = self.model
        if m.passes != 1:
            raise NotImplementedError('e-prop is written for one pass of the cell per byte')
        owners, self.table = m.owners(), m.input_table
        if self.table not in self.names:
            raise NotImplementedError(f'{type(m).__name__} names no input table in rec; e-prop keeps its trace lazily')
        nh, rows = m.n, torch.arange(m.n)
        for k in self.names:
            want = rows.expand(256, nh) if k == self.table else rows.view(-1, *([1] * (m.rec[k].dim() - 1))).expand_as(m.rec[k])
            if not torch.equal(owners[k].cpu(), want):
                raise NotImplementedError(f'e-prop expects {k} to feed the unit of its {"column" if k == self.table else "first index"}')
        self.e = torch.zeros(self.P, dtype=self.h.dtype, device=self.h.device)                 # (P,)
        self.e_parts = dict(zip(self.names, self.split(self.e)))                               # views, in the weights' shapes

    def learn(self, y):
        g = self._readout_backward(y)                                      # (T, n_hidden)
        with torch.no_grad():                                              # the trace is plain state, no graph
            grad = self.trace(g)
        self._step_with_recurrent_grad(grad)

    def trace(self, g):
        """Advance the trace over the T steps just predicted and return the gradient (P,) of their losses."""
        m, T, E = self.model, len(g), self.table
        prev, x, H = self.prev, self.x, self.H
        a = m.diag_jacobian(prev, H, x)                                    # (T, n_hidden) self-couplings
        D = a.cumprod(0)                                                   # D[t] = a_0 ... a_t (0-based here)
        S = torch.cat([a[1:].flip(0).cumprod(0).flip(0), torch.ones_like(a[:1])])   # S[t] = a_{t+1} ... a_{T-1}
        B = [g[-1]]                                                        # B[t] = g_t + a_{t+1} B_{t+1}
        for t in range(T - 2, -1, -1):
            B.append(torch.addcmul(g[t], a[t + 1], B[-1]))
        B.reverse()
        grad = torch.zeros_like(self.e)
        G = dict(zip(self.names, self.split(grad)))
        eE = self.e_parts[E]
        G[E].addcmul_(eE, (D * g).sum(0)[None])                            # the old trace's part, decayed step by step
        eE.mul_(D[-1][None])                                               # the old trace, at the end of the window
        rows_g, rows_e = [], []
        for t in range(T):
            d = m.direct_terms(prev[t], H[t], x[t])
            u = d[E]
            rows_g.append(u * B[t])
            rows_e.append(u * S[t])
            for k in self.names:
                if k == E:
                    continue
                e_k, shape = self.e_parts[k], (-1,) + (1,) * (self.e_parts[k].dim() - 1)
                torch.addcmul(d[k], a[t].view(shape), e_k, out=e_k)        # e <- a e + d
                G[k].addcmul_(e_k, g[t].view(shape))                       # grad += g e
        G[E].index_add_(0, x, torch.stack(rows_g))                         # the window's own rows
        eE.index_add_(0, x, torch.stack(rows_e))
        return grad

    def cost(self):
        m = self.model
        nh, P = m.n, self.P
        P_E = m.rec[self.table].numel()
        per_byte = m.step_flops() + 4 * m.readout_flops()
        # matrix multiplies: the cell forward in predict; the readout forward in predict and in learn, and its backward.
        # trace(), elementwise, per update: 3 passes over each per-step weight (direct term, trace, gradient; b's direct
        # term is free, hence -nh), 2 over the table, and vectors of nh: gain (2), self-coupling (3), the table's rows
        # (2) and adding them in (2), B (1), D g and its sum (2).
        trace = self.n * (3 * (P - P_E) - nh + 12 * nh) + 2 * P_E
        return dict(params=sum(p.numel() for p in m.parameters()),
                    flops_per_update=self.n * per_byte + trace + self.optimizer.flops(),
                    pred_memory=nh,
                    learn_memory=P + self.optimizer.state_numbers())

    def state(self):
        return [self.h, self.e]

    def state_dict(self):
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), h=self.h, e=self.e.clone())

    def load_state_dict(self, d):
        self.model.load_state_dict(d['model'])
        self.optimizer.load_state_dict(d['optimizer'])
        self.h = d['h']
        self.e.copy_(d['e'])
