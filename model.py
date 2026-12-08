"""Architectures only: a byte-level GPT and a one-layer RNN. How they learn lives in algos/.

Cost formulas (parameters, FLOPs) are plain functions of the model config, at the end of this file. FLOPs count matrix
multiplies only (2 per multiply-add), which is also what torch's FlopCounterMode counts; tests/test_costs.py checks them.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 256  # vocabulary: raw bytes


# ---------------------------------------------------------------- GPT

class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d, bias=False), nn.LayerNorm(d, bias=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.fc, self.out = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):                                                  # x (R, L, d)
        R, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(R, L, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)        # (R, n_head, L, d / n_head)
        x = x + self.proj(a.transpose(1, 2).reshape(R, L, d))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    """Byte-level GPT in the style of nanoGPT: learned positions, pre-LayerNorm, output map tied to the input table."""

    def __init__(self, n_layer, n_head, n_embd, context, **_):
        super().__init__()
        self.context = context
        self.wte, self.wpe = nn.Embedding(V, n_embd), nn.Embedding(context, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_layer))
        self.ln = nn.LayerNorm(n_embd, bias=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * n_layer) if name.endswith(('proj.weight', 'out.weight')) else 0.02
                nn.init.normal_(p, 0.0, std)

    def forward(self, idx):                                                # idx (R, L) bytes, L <= context
        L = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(L, device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.ln(x) @ self.wte.weight.t()                           # logits (R, L, V)


# ---------------------------------------------------------------- RNN

GATES = {'tanh': [''], 'gru': ['z', 'r', 'c']}


def cell(p, h, x, kind):
    """One step. p: recurrent weights by name; h (n,) or (R, n); x () or (R,) bytes. Returns the next h, same shape."""
    if kind == 'tanh':
        return torch.tanh(p['E'][x] + h @ p['W'].t() + p['b'])
    if kind == 'gru':
        z = torch.sigmoid(p['Ez'][x] + h @ p['Wz'].t() + p['bz'])
        r = torch.sigmoid(p['Er'][x] + h @ p['Wr'].t() + p['br'])
        c = torch.tanh(p['Ec'][x] + (r * h) @ p['Wc'].t() + p['bc'])
        return (1 - z) * h + z * c
    raise ValueError(kind)


class RNN(nn.Module):
    """h_t = cell(h_{t-1}, x_t); logits_t = h_t @ Wo + bo predicts byte t+1.

    rec: recurrent weights, per gate g: E{g} (V, n) input table, W{g} (n, n), b{g} (n). Readout: Wo (n, V), bo (V)."""

    def __init__(self, n, cell='tanh', **_):
        super().__init__()
        self.n, self.kind = n, cell
        self.rec = nn.ParameterDict()
        for g in GATES[cell]:
            self.rec['E' + g] = nn.Parameter(torch.randn(V, n) * 0.5)
            self.rec['W' + g] = nn.Parameter(torch.randn(n, n) / math.sqrt(n))
            self.rec['b' + g] = nn.Parameter(torch.zeros(n))
        self.Wo = nn.Parameter(torch.randn(n, V) * 0.1 / math.sqrt(n))
        self.bo = nn.Parameter(torch.zeros(V))

    def h0(self):
        return torch.zeros(self.n, device=self.bo.device, dtype=self.bo.dtype)

    def step(self, h, x):
        return cell(dict(self.rec), h, x, self.kind)

    def readout(self, h):                                                  # h (..., n) -> logits (..., V)
        return h @ self.Wo + self.bo


def make(cfg):
    return {'gpt': GPT, 'rnn': RNN}[cfg['arch']](**cfg)


# ---------------------------------------------------------------- costs (plain functions of the model config)

def n_params(cfg):
    if cfg['arch'] == 'gpt':
        d = cfg['n_embd']
        return 12 * cfg['n_layer'] * d * d + (V + cfg['context']) * d + (2 * cfg['n_layer'] + 1) * d
    n, g = cfg['n'], len(GATES[cfg['cell']])
    return g * (V * n + n * n + n) + n * V + V


def gpt_forward_flops(cfg, R, L):
    """One forward pass over R rows of L bytes. Attention is counted in full (L x L), as torch counts it."""
    d = cfg['n_embd']
    per_layer = 2 * L * d * 12 * d + 4 * L * L * d
    return R * (cfg['n_layer'] * per_layer + 2 * L * d * V)


def rnn_step_flops(cfg):
    """One step of the cell, forward."""
    return len(GATES[cfg['cell']]) * 2 * cfg['n'] * cfg['n']


def readout_flops(cfg):
    """One readout, forward."""
    return 2 * cfg['n'] * V
