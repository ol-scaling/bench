"""A transformer over bytes that learns from the window it has just read: a fork of transformer-pretrain.

transformer-pretrain gathers batch x context bytes and then changes its weights once. This one changes them every
`stride` bytes, by one step of AdamW on a single row: the last `context` bytes of the stream. So the windows overlap,
and a change follows the bytes it learns from by `stride` bytes at most, not by thousands. The loss is over every
byte of the window, so a byte is trained on context / stride times, each time at another place in the row.

Predicting is as in the parent: the weights are only read, each byte is predicted from at most `context` bytes before
it, and what the layers worked out for those is kept (keys and values). When `context` bytes are held, or the weights
have just changed, the later half of them is read again from position 0 and the rest dropped.

On a GPU the pass for one byte is recorded once, as a CUDA graph, and played back for each byte, as in the parent:
the same arithmetic with one instruction to the GPU in place of a hundred or so. On a CPU nothing is recorded.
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

    def one(self, x: Tensor, keys: Tensor, values: Tensor, pos: Tensor, seen: Tensor) -> Tensor:
        """The same for one byte, with nothing whose size depends on how many bytes are held, so that the steps can
        be recorded once and played back. x: (1, width). pos: (1,), the byte's place. seen: (1, context), the
        places held, this one included; the rest of keys and values is left over from before and not looked at."""
        heads, width = self.heads, x.shape[-1]
        q, k, v = self.qkv(self.norm1(x)).view(3, heads, 1, width // heads)
        keys.index_copy_(1, pos, k)
        values.index_copy_(1, pos, v)
        mixed = F.scaled_dot_product_attention(q[None], keys[None], values[None], attn_mask=seen)
        x = x + self.out(mixed.reshape(1, width))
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
    """layers, width, heads, context: the transformer. stride: the bytes between changes of the weights. lr,
    weight_decay: AdamW's. warmup: the changes over which lr rises from 0. clip: the gradient's largest norm.
    graph: on a GPU, record the pass for one byte and play it back."""
    def __init__(self, device: str, *, layers: int = 4, width: int = 128, heads: int = 4, context: int = 128,
                 stride: int = 16, lr: float = 1e-3, warmup: int = 100, weight_decay: float = 0.0,
                 clip: float = 1.0, graph: bool = True) -> None:
        if not 1 <= stride <= context:
            raise ValueError(f'stride must be from 1 to context ({context}), not {stride}')
        self.layers, self.width, self.context, self.stride = layers, width, context, stride
        self.lr, self.warmup, self.clip = lr, warmup, clip
        self.half: int = context // 2                                      # the bytes read again when the rest go
        self.model = Transformer(layers, width, heads, context).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.updates: int = 0
        # the last context + 1 bytes of the stream, and how many of them have come since the weights last changed
        self.stream: Tensor = torch.full((context + 1,), START, dtype=torch.long, device=device)
        self.filled: int = 0
        # the bytes the next prediction is made from, `at` of them, and their keys and values in every layer
        self.recent: Tensor = torch.zeros(context, dtype=torch.long, device=device)
        self.keys: Tensor = torch.zeros(layers, heads, context, width // heads, device=device)
        self.values: Tensor = torch.zeros_like(self.keys)
        self.at: int = 0
        self.logits: Tensor = torch.zeros(VALUES, device=device)
        # What the recording reads and writes is always the same memory: the byte (tok), its place (pos), the keys
        # and values, the weights, and the scores (logits). So none of these is ever put in another's place.
        self.tok: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.pos: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.places: Tensor = torch.arange(context, device=device)
        self.recorded: Optional[torch.cuda.CUDAGraph] = None
        if graph and device.startswith('cuda'):
            with torch.no_grad():
                for _ in range(3):                                         # as PyTorch asks, before recording
                    self.one()
                self.recorded = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.recorded):
                    self.one()
        self.read(self.stream[-1:])

    def one(self) -> None:
        """The byte in tok, at place pos, after those held: its scores into logits."""
        m = self.model
        x = m.byte(self.tok) + m.place(self.pos)
        seen = (self.places <= self.pos)[None]
        for i, block in enumerate(m.blocks):
            x = block.one(x, self.keys[i], self.values[i], self.pos, seen)
        self.logits.copy_(m.head(m.norm(x))[0])

    @torch.no_grad()
    def read(self, tokens: Tensor) -> None:
        """Take in the bytes that came, (n,), after those held; leaves the prediction of the byte after them."""
        n = len(tokens)
        self.recent[self.at:self.at + n] = tokens
        if n == 1 and self.recorded is not None:
            self.tok.copy_(tokens)
            self.pos.fill_(self.at)
            self.recorded.replay()
        else:
            self.logits.copy_(self.model(tokens[None], (self.keys, self.values), self.at)[0, -1])
        self.at += n

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> None:
        self.stream[:-1] = self.stream[1:].clone()
        self.stream[-1] = byte
        self.filled += 1
        changed = self.filled == self.stride
        if changed:
            self.update()
            self.filled = 0
        if changed or self.at == self.context:                             # read the last bytes again, from position 0
            last = torch.cat([self.recent[:self.at], byte[None]])[-self.half:]
            self.at = 0
            self.read(last)
        else:
            self.read(byte[None])

    def update(self) -> None:
        """One step on the last `context` bytes, as one row, each byte predicted from those before it in the row."""
        inputs, targets = self.stream[None, :-1], self.stream[1:]
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * min(1.0, (self.updates + 1) / self.warmup)
        loss = F.cross_entropy(self.model(inputs)[0], targets)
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
        full = self.stride > c - h                                         # is the context ever filled between changes?
        predicting = forward(h + min(self.stride, c - h) / 2)
        again = h * (1 / self.stride + full / (c - h)) * forward(h / 2)    # read again: after a change, and when full
        training = 3 * c / self.stride * forward((c + 1) / 2)              # the whole window, every `stride` bytes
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
            getattr(self, name).copy_(state[name])                         # into the memory the recording uses
