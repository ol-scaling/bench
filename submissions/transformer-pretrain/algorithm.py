"""Pretraining, online: a transformer over bytes, trained the way a language model is pretrained, on the stream as it
arrives.

The tokenizer is the plain one: a token is a byte, so the prediction of the next token is the prediction of the next
byte. Bytes are gathered until there are batch x context of them. They are then cut into `batch` rows of `context`
bytes, and the weights are changed once, by one step of AdamW on the loss of predicting every byte of every row from
the bytes before it in its row. Every byte is trained on once.

While bytes are gathered the weights stand still and are only read: each byte is predicted from the bytes before it,
at most `context` of them. What the layers worked out for those bytes is kept (keys and values), so a prediction costs
one byte's pass, not a pass over them all. When `context` bytes are held, or the weights have just changed, the
later half of them is read again from position 0 and the rest dropped.
"""
from typing import Any, Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn

VALUES: int = 256                                                          # what a byte may be: the vocabulary
START: int = 0                                                             # stands before the first byte of the stream


class Block(nn.Module):
    """Attention over the bytes before, then a net applied to each byte alone; each added to what came in."""
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads: int = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x: Tensor, kept: Optional[tuple[Tensor, Tensor]] = None, at: int = 0) -> Tensor:
        """x: (rows, n, width). Without `kept`, each of the n sees those before it in its row. With it (one row):
        these n follow the `at` bytes whose keys and values are kept, see them too, and are kept in turn."""
        rows, n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(rows, n, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        if kept is None:
            mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            keys, values = kept                                            # each (heads, context, width / heads)
            keys[:, at:at + n], values[:, at:at + n] = k[0], v[0]
            sees = torch.ones(n, at + n, dtype=torch.bool, device=x.device).tril(at)
            mixed = F.scaled_dot_product_attention(q, keys[None, :, :at + n], values[None, :, :at + n], attn_mask=sees)
        x = x + self.out(mixed.transpose(1, 2).reshape(rows, n, width))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Transformer(nn.Module):
    def __init__(self, layers: int, width: int, heads: int, context: int) -> None:
        super().__init__()
        self.byte, self.place = nn.Embedding(VALUES, width), nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, VALUES)

    def forward(self, tokens: Tensor, kept: Optional[tuple[Tensor, Tensor]] = None, at: int = 0) -> Tensor:
        """tokens: (rows, n) -> for each, the scores of the byte after it: (rows, n, 256). `kept`: the keys and
        values of all layers, each (layers, heads, context, width / heads); see Block."""
        x = self.byte(tokens) + self.place.weight[at:at + tokens.shape[1]]
        for i, block in enumerate(self.blocks):
            x = block(x, None if kept is None else (kept[0][i], kept[1][i]), at)
        return self.head(self.norm(x))


class Algorithm:
    """layers, width, heads, context: the transformer. batch: rows of `context` bytes per change of the weights.
    lr, weight_decay: AdamW's. warmup: the changes over which lr rises from 0. clip: the gradient's largest norm."""
    def __init__(self, device: str, *, layers: int = 4, width: int = 128, heads: int = 4, context: int = 128,
                 batch: int = 16, lr: float = 1e-3, warmup: int = 20, weight_decay: float = 0.0,
                 clip: float = 1.0) -> None:
        self.layers, self.width, self.context, self.batch = layers, width, context, batch
        self.lr, self.warmup, self.clip = lr, warmup, clip
        self.half: int = context // 2                                      # the bytes read again when the rest go
        self.model = Transformer(layers, width, heads, context).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.updates: int = 0
        # the bytes since the weights last changed, after the one before them
        self.stream: Tensor = torch.full((batch * context + 1,), START, dtype=torch.long, device=device)
        self.filled: int = 1
        # the bytes the next prediction is made from, `at` of them, and their keys and values in every layer
        self.recent: Tensor = torch.zeros(context, dtype=torch.long, device=device)
        self.keys: Tensor = torch.zeros(layers, heads, context, width // heads, device=device)
        self.values: Tensor = torch.zeros_like(self.keys)
        self.at: int = 0
        self.logits: Tensor = torch.zeros(VALUES, device=device)
        self.read(self.stream[:1])

    @torch.no_grad()
    def read(self, tokens: Tensor) -> None:
        """Take in the bytes that came, (n,), after those held; leaves the prediction of the byte after them."""
        n = len(tokens)
        self.recent[self.at:self.at + n] = tokens
        self.logits = self.model(tokens[None], (self.keys, self.values), self.at)[0, -1]
        self.at += n

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> None:
        self.stream[self.filled] = byte
        self.filled += 1
        changed = self.filled == len(self.stream)
        if changed:
            self.update()
            self.stream[0], self.filled = byte, 1
        if changed or self.at == self.context:                             # read the last bytes again, from position 0
            last = torch.cat([self.recent[:self.at], byte[None]])[-self.half:]
            self.at = 0
            self.read(last)
        else:
            self.read(byte[None])

    def update(self) -> None:
        """One step on the bytes gathered: `batch` rows of `context`, each byte predicted from those before it in its
        row (the first of a row from nothing but the byte before the row)."""
        inputs, targets = self.stream[:-1].view(self.batch, self.context), self.stream[1:]
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * min(1.0, (self.updates + 1) / self.warmup)
        loss = F.cross_entropy(self.model(inputs).view(-1, VALUES), targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        self.updates += 1

    def cost(self) -> dict[str, float]:
        """Multiplications and additions in the matrix products, per byte of the stream; the rest (norms, GELU,
        softmax, AdamW's own arithmetic) is left out as small."""
        w, c, h = self.width, self.context, self.half

        def forward(seen: float) -> float:
            """One byte through the net, attending to `seen` bytes: per layer 24 w^2 in its six w x w products'
            worth of weights and 4 w for each byte attended to; then the scores of the 256 values."""
            return self.layers * (24 * w * w + 4 * seen * w) + 2 * w * VALUES
        predicting = forward((h + c) / 2)                                  # holding between half and all the context
        again = (h / (c - h) + h / (self.batch * c)) * forward(h / 2)      # read again: when full, and after a change
        training = 3 * forward((c + 1) / 2)                                # forward, and about twice that backward
        return dict(flops_per_byte=predicting + again + training)

    def state_dict(self) -> dict[str, Any]:
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                    stream=self.stream, filled=self.filled, recent=self.recent, keys=self.keys, values=self.values,
                    at=self.at, logits=self.logits)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.filled, self.at = state['updates'], state['filled'], state['at']
        for name in ('stream', 'recent', 'keys', 'values', 'logits'):
            setattr(self, name, state[name].to(self.stream.device))
