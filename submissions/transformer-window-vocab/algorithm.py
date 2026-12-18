"""transformer-window on the tokens of rnn-eprop-vocab-cut.

With `vocabulary: 256` no token is made and this is the parent, to the bit. With more, the stream comes as tokens
(class Tokens: the same text as in the other submissions of the comparison); context and stride are then counted
in tokens, and:

a new token ab starts where its halves were: its row of the table read is b's, its scores (the head's row and bias)
are a's, lowered by log(count(a) / count(ab)) with `share`;
with `exclude`, the scores of tokens that cannot come next under longest match are left a millionth of the probability
between them in what is given out (class Tokens), and none in the loss the weights are changed by. In the loss the rule is applied wherever it was applied when the token
was predicted, by the vocabulary as it now stands, and never to the token that came (a token made since may
exclude what was then free to come).

`rate`: the bytes a token is taken to have, for cost().

The rest of this text is the parent's.

A transformer over bytes that learns from the window it has just read: a fork of transformer-pretrain.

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
import heapq
import math
from typing import Any, Optional
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---- tokens: begin (the same text in every submission of the comparison) ----
BYTES: int = 256                                                           # the tokens that are single bytes
START: int = 0                                                             # stands before the first token
BLOCK: int = 1024                                                          # bytes: no token runs over a multiple (SPEC)
EPS: float = 1e-6                                                          # the probability left, in all, to tokens that cannot come


class Cuts:
    """Which tokens cannot follow which, under longest match. After a, no b whose bytes start with q where
    a's bytes + q are a token. Kept up to date as tokens are added; row(a) lists the b's."""
    def __init__(self) -> None:
        self.piece: dict[int, bytes] = {}
        self.ids: dict[bytes, int] = {}
        self.starts: dict[bytes, set[int]] = {}                            # a prefix (or the whole): the tokens with it
        self.ext: dict[int, set[bytes]] = {}                               # a: the q's
        self.after: dict[bytes, set[int]] = {}                             # q: the a's that have it
        self.dirty: set[int] = set()                                       # rows that have changed
        for b in range(BYTES):
            self.add(b, bytes([b]))
        self.dirty.clear()                                                 # bytes alone exclude nothing

    def add(self, token: int, piece: bytes) -> None:
        self.piece[token], self.ids[piece] = piece, token
        for i in range(1, len(piece) + 1):
            self.starts.setdefault(piece[:i], set()).add(token)
            self.dirty.update(self.after.get(piece[:i], ()))               # rows that exclude by a prefix of it
        for i in range(1, len(piece)):                                     # it extends its prefixes that are tokens
            a = self.ids.get(piece[:i])
            if a is not None:
                self.ext.setdefault(a, set()).add(piece[i:])
                self.after.setdefault(piece[i:], set()).add(a)
                self.dirty.add(a)
        mine = {self.piece[t][len(piece):] for t in self.starts[piece] if t != token}  # tokens that extend it
        if mine:
            self.ext[token] = mine
            for q in mine:
                self.after.setdefault(q, set()).add(token)
        self.dirty.add(token)

    def row(self, a: int) -> list[int]:
        out: set[int] = set()
        for q in self.ext.get(a, ()):
            out |= self.starts.get(q, set())
        return sorted(out)


class Tokens:
    """The tokens of rnn-eprop-vocab-cut, apart from any net: made from the stream by merging the pairs that come
    most often (every `grow` tokens the `merges` commonest pairs of neighbours, of `longest` bytes at most, counts
    faded by 0.9 each time, until there are `vocabulary`), and which token cannot follow which under the harness's
    longest match (Cuts). A net calls see() once a token, gives each new token its rows, and, where see() says the
    rule holds, calls lower() on the scores it gives out and learns from the others alone.

    The excluded tokens are left the probability EPS between them, not none: a token is also cut at a log point,
    which no algorithm is told, and there one of them may come. EPS is about how often that is (a few points in a
    million tokens); what it costs is EPS bits a token where the rule holds and log2(their number / EPS) bits where
    it fails, both far below a thousandth of a bit a token. The score they get is set from the other scores at
    that moment, so it means the same whatever the scores' level is."""
    def __init__(self, device: str, vocabulary: int, grow: int, merges: int, longest: int, exclude: bool,
                 share: bool) -> None:
        self.vocabulary, self.grow, self.merges, self.longest = vocabulary, grow, merges, longest
        self.exclude, self.share = exclude, share
        self.pieces: list[bytes] = [bytes([b]) for b in range(BYTES)]
        self.known: set[bytes] = set(self.pieces)
        self.stands: Tensor = torch.zeros(vocabulary, dtype=torch.bool, device=device)
        self.stands[:BYTES] = True
        self.pairs: dict[tuple[int, int], float] = {}
        self.firsts: dict[int, float] = {}                                 # how often each token came (for share)
        self.last: int = START
        self.seen: int = 0
        self.position: int = 0                                             # bytes of the stream read
        self.cuts: Optional[Cuts] = Cuts() if exclude else None
        self.block: Optional[Tensor] = (torch.zeros(vocabulary, vocabulary, dtype=torch.bool, device=device)
                                        if exclude else None)
        self.count: list[int] = [0] * vocabulary                           # how many each row excludes

    def see(self, value: int) -> tuple[list[tuple[int, bytes, int, int, float]], bool]:
        """The token that came. Returns the tokens made now, each (its number, its bytes, its first half, its
        second half, how far under its first half's score it starts), and whether the rule of exclusion holds for
        the token that comes next."""
        self.position += len(self.pieces[value])
        pair = (self.last, value)
        self.pairs[pair] = self.pairs.get(pair, 0.0) + 1.0
        self.firsts[value] = self.firsts.get(value, 0.0) + 1.0
        self.last, self.seen = value, self.seen + 1
        made: list[tuple[int, bytes, int, int, float]] = []
        if self.seen % self.grow == 0 and len(self.pieces) < self.vocabulary:
            for first, second in heapq.nlargest(4 * self.merges, self.pairs, key=self.pairs.__getitem__):
                whole = self.pieces[first] + self.pieces[second]
                if len(made) == self.merges or len(self.pieces) == self.vocabulary:
                    break
                if len(whole) > self.longest or whole in self.known:
                    continue
                new = len(self.pieces)
                self.pieces.append(whole)
                self.known.add(whole)
                self.stands[new] = True
                down = (math.log(max(self.firsts.get(first, 1.0) / self.pairs[(first, second)], 1.0))
                        if self.share else 0.0)
                if self.cuts is not None:
                    self.cuts.add(new, whole)
                del self.pairs[(first, second)]
                made.append((new, whole, first, second, down))
            self.pairs = {pair: 0.9 * count for pair, count in self.pairs.items() if 0.9 * count >= 0.5}
            self.firsts = {token: 0.9 * count for token, count in self.firsts.items()}
        if self.cuts is None or self.block is None:
            return made, False
        if value in self.cuts.dirty:                                       # its row, as the vocabulary now stands
            self.cuts.dirty.discard(value)
            self.block[value] = False
            row = self.cuts.row(value)
            self.count[value] = len(row)
            if row:
                self.block[value, torch.tensor(row, device=self.block.device)] = True
        piece = self.pieces[value]                                         # a token made just now that goes on from
        fresh = any(len(new) > len(piece) and new.startswith(piece) for _, new, _, _, _ in made)   # this one was not
        return made, bool(self.position % BLOCK) and not fresh             # there when this one was cut; nor a block's end

    def lower(self, scores: Tensor, value: int) -> Tensor:
        """The scores of the tokens that cannot follow `value`, put so far under the others that together they
        have the probability EPS. Returns which they are, (vocabulary,)."""
        assert self.block is not None
        cannot = self.block[value]
        if self.count[value]:
            others = scores.masked_fill(cannot | ~self.stands, -math.inf)
            scores.masked_fill_(cannot, float(torch.logsumexp(others, 0)) + math.log(EPS / self.count[value]))
        return cannot

    def state_dict(self) -> dict[str, Any]:
        return dict(pieces=[piece.decode('latin-1') for piece in self.pieces[BYTES:]],
                    pairs=[[first, second, count] for (first, second), count in self.pairs.items()],
                    firsts=[[token, count] for token, count in self.firsts.items()],
                    last=self.last, seen=self.seen, position=self.position, block=self.block, count=self.count,
                    dirty=None if self.cuts is None else sorted(self.cuts.dirty))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pieces = self.pieces[:BYTES] + [piece.encode('latin-1') for piece in state['pieces']]
        self.known = set(self.pieces)
        self.stands.zero_()
        self.stands[:len(self.pieces)] = True
        self.pairs = {(int(first), int(second)): float(count) for first, second, count in state['pairs']}
        self.firsts = {int(token): float(count) for token, count in state['firsts']}
        self.last, self.seen, self.position = state['last'], state['seen'], state['position']
        if self.cuts is not None and self.block is not None:               # the rows as they stood: a row is brought
            self.cuts = Cuts()                                             # up to date only when its token next comes
            for token, piece in enumerate(self.pieces[BYTES:], BYTES):
                self.cuts.add(token, piece)
            self.block.copy_(state['block'])
            self.count = list(state['count'])
            self.cuts.dirty = set(state['dirty'])
# ---- tokens: end ----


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
    def __init__(self, layers: int, width: int, heads: int, context: int, values: int = BYTES) -> None:
        super().__init__()
        self.byte, self.place = nn.Embedding(values, width), nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, values)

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
                 clip: float = 1.0, graph: bool = True, vocabulary: int = 256, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 1.0, exclude: bool = False, share: bool = False) -> None:
        if not 1 <= stride <= context:
            raise ValueError(f'stride must be from 1 to context ({context}), not {stride}')
        self.layers, self.width, self.context, self.stride = layers, width, context, stride
        self.lr, self.warmup, self.clip = lr, warmup, clip
        self.half: int = context // 2                                      # the bytes read again when the rest go
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.model = Transformer(layers, width, heads, context, V).to(device)
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        self.ruled: Tensor = torch.zeros(context + 1, dtype=torch.bool, device=device)   # was the rule applied to it?
        self.rule: bool = False                                            # is it, to the token that comes next?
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
        self.logits: Tensor = torch.zeros(V, device=device)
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

    def learn(self, byte: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        self.stream[:-1] = self.stream[1:].clone()
        self.stream[-1] = byte
        made: list[tuple[int, bytes, int, int, float]] = []
        if self.vocabulary > BYTES:
            self.ruled[:-1] = self.ruled[1:].clone()
            self.ruled[-1] = self.rule
            value = int(byte)
            made, self.rule = self.tokens.see(value)
            with torch.no_grad():
                for new, _, first, second, down in made:                   # a new token starts where its halves were
                    self.model.byte.weight[new] = self.model.byte.weight[second]
                    self.model.head.weight[new] = self.model.head.weight[first]
                    self.model.head.bias[new] = self.model.head.bias[first] - down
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
        if self.vocabulary > BYTES:
            self.logits.masked_fill_(~self.tokens.stands, -math.inf)
            if self.rule:
                self.tokens.lower(self.logits, value)
            return [(new, whole) for new, whole, _, _, _ in made] or None
        return None

    def update(self) -> None:
        """One step on the last `context` bytes, as one row, each byte predicted from those before it in the row."""
        inputs, targets = self.stream[None, :-1], self.stream[1:]
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * min(1.0, (self.updates + 1) / self.warmup)
        scores = self.model(inputs)[0]
        if self.vocabulary > BYTES:
            scores = scores.masked_fill(~self.tokens.stands, -math.inf)
            if self.tokens.block is not None:
                cannot = self.tokens.block[inputs[0]] & self.ruled[1:, None]
                cannot.scatter_(1, targets[:, None], False)
                scores = scores.masked_fill(cannot, -math.inf)
        loss = F.cross_entropy(scores, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        self.updates += 1

    def cost(self) -> dict[str, float]:
        """Multiplications and additions in the matrix products, per byte of the stream, a token taken to be `rate`
        bytes; the rest (norms, GELU, softmax, AdamW's own arithmetic) is left out as small."""
        w, c, h = self.width, self.context, self.half

        def forward(seen: float) -> float:
            """One byte through the net, attending to `seen` bytes: per layer 24 w^2 in its six w x w products'
            worth of weights and 4 w for each byte attended to; then the scores of the values."""
            return self.layers * (24 * w * w + 4 * seen * w) + 2 * w * self.vocabulary
        full = self.stride > c - h                                         # is the context ever filled between changes?
        predicting = forward(h + min(self.stride, c - h) / 2)
        again = h * (1 / self.stride + full / (c - h)) * forward(h / 2)    # read again: after a change, and when full
        training = 3 * c / self.stride * forward((c + 1) / 2)              # the whole window, every `stride` bytes
        return dict(flops_per_byte=(predicting + again + training) / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                    stream=self.stream, filled=self.filled, recent=self.recent, keys=self.keys, values=self.values,
                    at=self.at, logits=self.logits, ruled=self.ruled, rule=self.rule, tokens=self.tokens.state_dict())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.filled, self.at = state['updates'], state['filled'], state['at']
        self.rule = state['rule']
        self.tokens.load_state_dict(state['tokens'])
        for name in ('stream', 'recent', 'keys', 'values', 'logits', 'ruled'):
            getattr(self, name).copy_(state[name])                         # into the memory the recording uses
