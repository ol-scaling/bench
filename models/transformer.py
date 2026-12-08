"""Byte-level GPT in the style of nanoGPT: learned positions, pre-LayerNorm, output map tied to the input table.

FLOPs count matrix multiplies only (2 per multiply-add), which is also what torch's FlopCounterMode counts.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from data import V
from .base import WindowNet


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


class GPT(WindowNet):
    def __init__(self, *, n_layer: int, n_head: int, n_embd: int, context: int):
        """context: the most bytes the net sees at once."""
        super().__init__()
        if n_embd % n_head:
            raise ValueError(f'n_embd ({n_embd}) must be a multiple of n_head ({n_head})')
        self.n_layer, self.n_embd, self.context = n_layer, n_embd, context
        self.wte, self.wpe = nn.Embedding(V, n_embd), nn.Embedding(context, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head) for _ in range(n_layer))
        self.ln = nn.LayerNorm(n_embd, bias=False)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * n_layer) if name.endswith(('proj.weight', 'out.weight')) else 0.02
                nn.init.normal_(p, 0.0, std)

    def forward(self, idx):
        L = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(L, device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.ln(x) @ self.wte.weight.t()                           # logits (R, L, V)

    def forward_flops(self, R, L):
        """Attention is counted in full (L x L), as torch counts it."""
        d = self.n_embd
        per_layer = 2 * L * d * 12 * d + 4 * L * L * d
        return R * (self.n_layer * per_layer + 2 * L * d * V)
