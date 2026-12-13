"""transformer-tokens with its pass for one byte recorded on a GPU and played back: a fork of transformer-tokens.

Two recordings are made, as CUDA graphs: the pass for a byte that starts a chunk (the small part, the large part,
the small part's end) and for one that does not (the small part alone). Each byte plays one of them back: one
instruction to the GPU in place of one for each step. The arithmetic is the parent's. `hnet`, whose net decides the
chunks as it reads, is not recorded, and nothing is on a CPU. The rest of this text is the parent's.

A transformer that reads the stream in chunks, cut by a tokenizer it learns on the way: a fork of
transformer-window.

The parent runs its whole net on every byte. Here the net is in two parts. A small one works on bytes: a layer or
more reads each byte (the encoder), and what it makes of a byte is what the next byte is predicted from. A large one
works on chunks: it is run only where a chunk starts, on what the encoder made of that byte, and what it gives is
added to every byte of the chunk before the prediction (and before the decoder, more layers on bytes, if a config
asks for any). So the large part costs 1 / (bytes in a chunk) of what it would on bytes, and a prediction is still
made for every byte, from every byte before it.

Where chunks start is the tokenizer's business, and the only thing that differs between the configs:

    none      at every byte: the large part runs on bytes, as in the parent
    fixed     every `rate` bytes
    bpe       at the end of the longest run of bytes that pair merging has made a chunk; the merges are learned from
              the stream as it passes (Merges)
    surprise  at a byte the net itself gave little chance: one whose code length was above a bar, which moves so
              that one byte in `rate` is above it
    hnet      where what the encoder makes of a byte is unlike what it made of the one before; learned with the rest
              of the net, by the same loss (as in H-Net: Hwang, Wang and Gu, 2025)

Each decides from the bytes that have come, never from one still to come. The first byte of what the net holds
always starts a chunk. Learning and reading again are the parent's: one step of AdamW every `stride` bytes on the last
`context` bytes, and the later half of the context read again from position 0 after a step or when it is full.
"""
from dataclasses import dataclass
from typing import Any, Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn

VALUES: int = 256                                                          # what a byte may be: the vocabulary
START: int = 0                                                             # stands before the first byte of the stream
TOKENIZERS: tuple[str, ...] = ('none', 'fixed', 'bpe', 'surprise', 'hnet')
SURE: float = 1e-6                                                         # the least doubt a chunk's start is given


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


@dataclass
class Kept:
    """What the net has worked out for the bytes a prediction is made from, so that the next byte is all it has to
    read. near, far: the keys and values of the layers on bytes (encoder, then decoder) and on chunks, each a pair
    of (layers, heads, context, width / heads). at, chunks: how many bytes and chunks are held. last: what the large
    part gave for the chunk the latest byte is in, (1, local). before: what `hnet` holds the next byte against."""
    near: tuple[Tensor, Tensor]
    far: tuple[Tensor, Tensor]
    last: Tensor
    before: Tensor
    at: int = 0
    chunks: int = 0


class Net(nn.Module):
    """layers, width, heads: the large part, on chunks. local, local_heads, encoder, decoder: the small part, on
    bytes: its width and the layers before and after the large part. learned: whether it finds the chunks itself."""
    def __init__(self, layers: int, width: int, heads: int, context: int, local: int, local_heads: int, encoder: int,
                 decoder: int, learned: bool) -> None:
        super().__init__()
        self.byte, self.place = nn.Embedding(VALUES, local), nn.Embedding(context, local)
        self.encoder = nn.ModuleList(Block(local, local_heads) for _ in range(encoder))
        self.decoder = nn.ModuleList(Block(local, local_heads) for _ in range(decoder))
        self.widen, self.order = nn.Linear(local, width), nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm_far, self.narrow = nn.LayerNorm(width), nn.Linear(width, local)
        self.norm, self.head = nn.LayerNorm(local), nn.Linear(local, VALUES)
        nn.init.zeros_(self.narrow.weight)                                 # the large part gives nothing at first:
        nn.init.zeros_(self.narrow.bias)                                   # the net starts as its small part
        self.learned: bool = learned
        if learned:                                                       # two views of a byte, the same at first
            self.asks, self.answers = nn.Linear(local, local, bias=False), nn.Linear(local, local, bias=False)
            nn.init.eye_(self.asks.weight)
            nn.init.eye_(self.answers.weight)

    def forward(self, tokens: Tensor, cuts: Optional[Tensor] = None,
                kept: Optional[Kept] = None) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """tokens: (n,) bytes, one row. cuts: (n,) which of them start a chunk, unless the net finds that itself.
        Without `kept` they are a row from its start; with it they follow the bytes kept, and are kept in turn.
        Returns the scores of the byte after each, (n, 256); the cuts as used, (n,); and, if the net found them,
        how sure it was that each byte starts a chunk, (n,)."""
        n, at, done = len(tokens), 0 if kept is None else kept.at, 0 if kept is None else kept.chunks
        x = (self.byte(tokens) + self.place.weight[at:at + n])[None]
        for i, block in enumerate(self.encoder):
            x = block(x, None if kept is None else (kept.near[0][i], kept.near[1][i]), at)
        read = x[0]                                                        # what the encoder makes of each byte
        last = read.new_zeros(1, read.shape[1]) if kept is None or at == 0 else kept.last
        odds: Optional[Tensor] = None
        if self.learned:                                                   # unlike the byte before: a chunk starts
            answers = self.answers(read)
            before = answers[:1] if kept is None or at == 0 else kept.before
            odds = 0.5 * (1 - F.cosine_similarity(self.asks(read), torch.cat([before, answers[:-1]]), dim=-1))
            if at == 0:
                odds = torch.cat([odds.new_ones(1), odds[1:]])
            cuts = odds >= 0.5
            if kept is not None:
                kept.before = answers[-1:]
        elif cuts is None:
            raise ValueError('cuts are needed: this net does not find the chunks itself')
        elif at == 0:
            cuts = torch.cat([cuts.new_ones(1), cuts[1:]])
        table = last                                                       # what the large part gave, chunk by chunk
        m = int(cuts.sum())
        if m:
            x = (self.widen(read[cuts]) + self.order.weight[done:done + m])[None]
            for i, block in enumerate(self.blocks):
                x = block(x, None if kept is None else (kept.far[0][i], kept.far[1][i]), done)
            given = self.narrow(self.norm_far(x[0]))                       # (m, local)
            if odds is not None:                                           # a chunk it was unsure of is mixed with
                sure = odds[cuts]                                          # those before: sure * its own + the rest
                run = torch.log((1 - sure).clamp_min(SURE)).cumsum(0)
                mix = (sure * torch.exp((run[:, None] - run[None, :]).tril())).tril()
                given = mix @ given + torch.exp(run)[:, None] * last
            table = torch.cat([last, given])
        x = table[cuts.cumsum(0)]                                          # each byte gets its chunk's
        if odds is not None:                                               # times 1, but with a slope: so the loss
            sure = torch.where(cuts, odds, 1 - odds)                       # says how sure each choice should be
            x = x * (sure + (1 - sure).detach())[:, None]
        x = (read + x)[None]
        for i, block in enumerate(self.decoder, len(self.encoder)):
            x = block(x, None if kept is None else (kept.near[0][i], kept.near[1][i]), at)
        if kept is not None:
            kept.at, kept.chunks = at + n, done + m
            kept.last.copy_(table[-1:])                                    # into the memory the recordings use
        return self.head(self.norm(x[0])), cuts, odds

    def one(self, tok: Tensor, pos: Tensor, order: Tensor, places: Tensor, cut: bool, kept: Kept,
            logits: Tensor) -> None:
        """forward for one byte after those kept, of fixed sizes so that it can be recorded: the byte tok, (1,), at
        place pos, (1,); if it starts a chunk (cut), that chunk is number `order`, (1,). places: 0 .. context - 1.
        Its scores go into logits. Not for a net that finds the chunks itself."""
        x = self.byte(tok) + self.place(pos)
        seen = (places <= pos)[None]
        for i, block in enumerate(self.encoder):
            x = block.one(x, kept.near[0][i], kept.near[1][i], pos, seen)
        read = x
        if cut:
            x = self.widen(read) + self.order(order)
            held = (places <= order)[None]
            for i, block in enumerate(self.blocks):
                x = block.one(x, kept.far[0][i], kept.far[1][i], order, held)
            kept.last.copy_(self.narrow(self.norm_far(x)))
        x = read + kept.last
        for i, block in enumerate(self.decoder, len(self.encoder)):
            x = block.one(x, kept.near[0][i], kept.near[1][i], pos, seen)
        logits.copy_(self.head(self.norm(x))[0])


class Merges:
    """Pair merging (BPE) learned from the stream as it passes, used to say where chunks start.

    A chunk is the longest run of bytes that is known. Every `every` bytes, while chunks are shorter than `rate`
    bytes on average, the pair of chunks seen most often one after the other is made known: it, and so every start
    of it. The counts of pairs fade, so they are of the stream's recent past and of chunks as they are now."""
    WINDOW: int = 1024                                                     # bytes the average chunk length is over
    FADE: float = 0.9                                                      # of a pair's count, kept at each merge

    def __init__(self, rate: float, every: int, longest: int) -> None:
        self.rate, self.every, self.longest = rate, every, longest
        self.known: set[bytes] = set()
        self.pairs: dict[tuple[bytes, bytes], float] = {}
        self.before, self.chunk = b'', b''                                 # the chunk that ended, and the one going on
        self.seen: int = 0
        self.share: float = 1.0                                            # of late bytes, those starting a chunk

    def cut(self, byte: int) -> bool:
        """Take the next byte; does it start a chunk?"""
        longer = self.chunk + bytes([byte])
        cut = longer not in self.known
        if cut:
            if self.before:
                pair = (self.before, self.chunk)
                self.pairs[pair] = self.pairs.get(pair, 0.0) + 1.0
            self.before, self.chunk = self.chunk, bytes([byte])
        else:
            self.chunk = longer
        self.seen += 1
        self.share += (cut - self.share) / self.WINDOW
        if self.seen % self.every == 0 and self.share * self.rate > 1 and self.pairs:
            most = max(self.pairs, key=self.pairs.__getitem__)
            whole = most[0] + most[1]
            if len(whole) <= self.longest:
                self.known.update(whole[:end] for end in range(2, len(whole) + 1))
            self.pairs = {p: c * self.FADE for p, c in self.pairs.items() if p != most and c * self.FADE >= 0.5}
        return cut

    def state_dict(self) -> dict[str, Any]:
        """As strings and numbers; a byte is the character of the same number."""
        return dict(known=sorted(k.decode('latin-1') for k in self.known), seen=self.seen, share=self.share,
                    pairs=[[a.decode('latin-1'), b.decode('latin-1'), c] for (a, b), c in self.pairs.items()],
                    before=self.before.decode('latin-1'), chunk=self.chunk.decode('latin-1'))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.known = {k.encode('latin-1') for k in state['known']}
        self.pairs = {(a.encode('latin-1'), b.encode('latin-1')): c for a, b, c in state['pairs']}
        self.before, self.chunk = state['before'].encode('latin-1'), state['chunk'].encode('latin-1')
        self.seen, self.share = state['seen'], state['share']


class Algorithm:
    """layers, width, heads: the large part of the net. local, local_heads, encoder, decoder: the small part.
    context: the bytes held. stride: the bytes between changes of the weights. tokenizer: one of TOKENIZERS. rate:
    the bytes in a chunk, on average. lr, weight_decay: AdamW's. warmup: the changes over which lr rises from 0.
    clip: the gradient's largest norm. every, longest (bpe): the bytes between merges, and the longest chunk.
    step (surprise): how far the bar moves at a byte, in nats. ratio (hnet): the weight of the loss that holds the
    chunks to `rate`. graph: on a GPU, record the pass for one byte and play it back (not for hnet). local_lr: the
    learning rate of everything but the large part's layers (0: lr, as in the parent)."""
    def __init__(self, device: str, *, layers: int = 4, width: int = 128, heads: int = 4, context: int = 128,
                 stride: int = 32, local: int = 128, local_heads: int = 4, encoder: int = 1, decoder: int = 0,
                 tokenizer: str = 'none', rate: float = 4.0, lr: float = 1e-3, warmup: int = 100,
                 weight_decay: float = 0.0, clip: float = 1.0, every: int = 8, longest: int = 16,
                 step: float = 0.01, ratio: float = 1.0, graph: bool = True, local_lr: float = 0.0) -> None:
        if not 1 <= stride <= context:
            raise ValueError(f'stride must be from 1 to context ({context}), not {stride}')
        if tokenizer not in TOKENIZERS:
            raise ValueError(f'tokenizer must be one of {", ".join(TOKENIZERS)}, not {tokenizer}')
        if tokenizer == 'none':
            rate = 1.0
        elif rate <= 1 or (tokenizer == 'fixed' and rate != int(rate)):
            raise ValueError(f'rate must be above 1, and whole for fixed chunks, not {rate}')
        self.layers, self.width, self.context, self.stride = layers, width, context, stride
        self.local, self.near = local, encoder + decoder
        self.tokenizer, self.rate, self.step, self.ratio = tokenizer, rate, step, ratio
        self.lr, self.warmup, self.clip = lr, warmup, clip
        self.half: int = context // 2                                      # the bytes read again when the rest go
        self.model = Net(layers, width, heads, context, local, local_heads, encoder, decoder,
                         tokenizer == 'hnet').to(device)
        if local_lr:                                                       # the large part's layers, and the rest
            far = [p for p in self.model.blocks.parameters()]
            rest = [p for name, p in self.model.named_parameters() if not name.startswith('blocks.')]
            groups = [dict(params=far, lr=lr, top=lr), dict(params=rest, lr=local_lr, top=local_lr)]
            self.optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.updates: int = 0
        # the last context + 1 bytes of the stream, which of them start a chunk, and how many have come since the
        # weights last changed
        self.stream: Tensor = torch.full((context + 1,), START, dtype=torch.long, device=device)
        self.cuts: Tensor = torch.ones(context + 1, dtype=torch.bool, device=device)
        self.filled: int = 0
        self.seen: int = 0                                                 # bytes of the stream so far
        self.bar: float = 0.0                                              # surprise: the code length that cuts (nats)
        self.merges = Merges(rate, every, longest)
        # what the net has worked out for the bytes the next prediction is made from
        zeros = torch.zeros
        self.kept = Kept(near=(zeros(self.near, local_heads, context, local // local_heads, device=device),
                               zeros(self.near, local_heads, context, local // local_heads, device=device)),
                         far=(zeros(layers, heads, context, width // heads, device=device),
                              zeros(layers, heads, context, width // heads, device=device)),
                         last=zeros(1, local, device=device), before=zeros(1, local, device=device))
        self.logits: Tensor = torch.zeros(VALUES, device=device)
        # What the recordings read and write is always the same memory: the byte (tok), its place (pos), its chunk's
        # number (order), the keys and values, kept.last, the weights, and the scores (logits). So none of these is
        # ever put in another's place. recorded: the pass for a byte that starts no chunk, and for one that does.
        self.tok: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.pos: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.order: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.places: Tensor = torch.arange(context, device=device)
        self.recorded: Optional[tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]] = None
        if graph and device.startswith('cuda') and tokenizer != 'hnet':
            made = []
            with torch.no_grad():
                for cut in (False, True):
                    for _ in range(3):                                     # as PyTorch asks, before recording
                        self.one(cut)
                    made.append(torch.cuda.CUDAGraph())
                    with torch.cuda.graph(made[-1]):
                        self.one(cut)
            self.recorded = (made[0], made[1])
            self.kept.last.zero_()
        self.read(self.stream[-1:], self.cuts[-1:], True)

    def one(self, cut: bool) -> None:
        """The byte in tok, at place pos, after those held (if it starts a chunk, that chunk is number `order`): its
        scores into logits."""
        self.model.one(self.tok, self.pos, self.order, self.places, cut, self.kept, self.logits)

    @torch.no_grad()
    def read(self, tokens: Tensor, cuts: Tensor, cut: bool = True) -> None:
        """Take in the bytes that came, (n,), after those held; leaves the prediction of the byte after them. cut:
        when there is one byte, whether it starts a chunk, as cuts says."""
        kept = self.kept
        if len(tokens) == 1 and self.recorded is not None:
            cut = cut or kept.at == 0                                      # the first byte held always starts one
            self.tok.copy_(tokens)
            self.pos.fill_(kept.at)
            self.order.fill_(kept.chunks)
            self.recorded[cut].replay()
            kept.at, kept.chunks = kept.at + 1, kept.chunks + cut
        else:
            self.logits.copy_(self.model(tokens, cuts, kept)[0][-1])

    def predict(self) -> Tensor:
        return self.logits

    def cut(self, byte: Tensor) -> bool:
        """Does the byte that came start a chunk? Asked before anything else is done with it. (`hnet` does not ask:
        its net says, as it reads.)"""
        if self.tokenizer == 'fixed':
            return self.seen % int(self.rate) == 0
        if self.tokenizer == 'bpe':
            return self.merges.cut(int(byte))
        if self.tokenizer == 'surprise':
            cut = float(-F.log_softmax(self.logits, dim=0)[byte]) > self.bar
            self.bar += self.step * (cut - 1 / self.rate)
            return cut
        return True

    def learn(self, byte: Tensor) -> None:
        cut = self.cut(byte)
        self.stream[:-1] = self.stream[1:].clone()
        self.cuts[:-1] = self.cuts[1:].clone()
        self.stream[-1], self.cuts[-1] = byte, cut
        self.seen += 1
        self.filled += 1
        changed = self.filled == self.stride
        if changed:
            self.update()
            self.filled = 0
        if changed or self.kept.at == self.context:                        # read the last bytes again, from position 0
            self.kept.at = self.kept.chunks = 0
            self.read(self.stream[-self.half:], self.cuts[-self.half:])
        else:
            self.read(self.stream[-1:], self.cuts[-1:], cut)

    def update(self) -> None:
        """One step on the last `context` bytes, as one row, each byte predicted from those before it in the row."""
        for group in self.optimizer.param_groups:
            group['lr'] = group.get('top', self.lr) * min(1.0, (self.updates + 1) / self.warmup)
        logits, cuts, odds = self.model(self.stream[:-1], self.cuts[:-1])
        loss = F.cross_entropy(logits, self.stream[1:])
        if odds is not None:                                               # least when one byte in `rate` is a cut
            share, mean = cuts.float().mean(), odds.mean()
            held = ((self.rate - 1) * share * mean + (1 - share) * (1 - mean)) * self.rate / (self.rate - 1)
            loss = loss + self.ratio * held
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        self.updates += 1

    def cost(self) -> dict[str, float]:
        """Multiplications and additions in the matrix products, per byte of the stream, with a chunk every `rate`
        bytes; the rest (norms, GELU, softmax, AdamW's own arithmetic, the tokenizer's counting) is left out as
        small."""
        w, v, c, h = self.width, self.local, self.context, self.half

        def forward(seen: float) -> float:
            """One byte through the net, attending to `seen` bytes. The small part: per layer 24 v^2 in its six
            v x v products' worth of weights and 4 v for each byte attended to; then the scores of the 256 values.
            The large part, once in `rate` bytes: the same per layer at its width, over the chunks in `seen` bytes;
            and the way in and out of it."""
            near = self.near * (24 * v * v + 4 * seen * v) + 2 * v * VALUES + 4 * v * v * (self.tokenizer == 'hnet')
            far = self.layers * (24 * w * w + 4 * seen / self.rate * w) + 4 * v * w
            return near + far / self.rate
        full = self.stride > c - h                                         # is the context ever filled between changes?
        predicting = forward(h + min(self.stride, c - h) / 2)
        again = h * (1 / self.stride + full / (c - h)) * forward(h / 2)    # read again: after a change, and when full
        training = 3 * c / self.stride * forward((c + 1) / 2)              # the whole window, every `stride` bytes
        return dict(flops_per_byte=predicting + again + training)

    def state_dict(self) -> dict[str, Any]:
        kept = self.kept
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                    stream=self.stream, cuts=self.cuts, filled=self.filled, seen=self.seen, bar=self.bar,
                    merges=self.merges.state_dict(), logits=self.logits, at=kept.at, chunks=kept.chunks,
                    kept=[*kept.near, *kept.far, kept.last, kept.before])

    def load_state_dict(self, state: dict[str, Any]) -> None:
        device = self.stream.device
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.filled, self.seen, self.bar = state['updates'], state['filled'], state['seen'], state['bar']
        self.merges.load_state_dict(state['merges'])
        self.stream, self.cuts = state['stream'].to(device), state['cuts'].to(device)
        kept = self.kept
        self.logits.copy_(state['logits'])                                 # these into the memory the recordings use
        for mine, saved in zip([*kept.near, *kept.far, kept.last], state['kept']):
            mine.copy_(saved)
        kept.before, kept.at, kept.chunks = state['kept'][5].to(device), state['at'], state['chunks']
