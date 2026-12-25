"""`transformer-window-vocab` with the counts of `rnn-bptt-lstm-vocab-counts` beside the net, and a rate that falls.

With `counts` k, how often each token has followed the last 1 to k tokens is kept in memory of a fixed size (class
Counts, the text of `rnn-bptt-lstm-vocab-graph-norm-counts-fast`), and a token that has followed the last j tokens
c times gets trust * log(1 + c / a) added to its score: a product of experts with the net. `trust` (one for each
order and each size of the context's total, in powers of two) and `a` (one for each order) are learned by the
gradient of the same loss as the net's weights, in the same step, at their own rate `count_lr` and without weight
decay. What each place of the window read from the tables when its token was predicted is kept beside the window
(`seen`), so the loss the weights are changed by is of the scores as they were given, with the tables as they
then were: nothing is counted from a token before it was predicted.

The counting and the reading are done on the CPU, one token at a time, outside the recorded pass. The memory is
about 400 MB at the defaults and is not counted by FLOPs; cost() counts the reading and scoring.

`settle`: the rates are divided by sqrt(1 + changes / settle); 0 leaves them as they are.

With `counts` 0 and `settle` 0 this is the parent, to the bit. The parent's text follows.

transformer-window on the tokens of rnn-eprop-vocab-cut.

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

BINS: int = 32                                                             # sizes of a context's total, powers of two


class Counts:
    """How often each token has followed the last k tokens, for k from 1 to `orders`, in memory of a fixed size.

    Order 1: a table of V by V counts, exact. Order k over 1: the k tokens are hashed to one of `rows` places, each
    with `slots` pairs of a token and its count, a tag to tell contexts that share a place apart, and the context's
    total. A context has two places it may be in (a place and its neighbour); a new context takes the one whose
    total is smaller. A token not among a context's slots takes the slot with the smallest count. So frequent
    contexts and their frequent successors are kept, and what is lost is rare.

    What the scores are given is in Algorithm.experts; this class only counts and reads. It is kept on the CPU:
    read and written one number at a time, memory and not arithmetic. The orders over 1 are in flat arrays
    (order, then place, then slot), which are quick to read a number at a time; `tag`, `total`, `token` and
    `count` are tensors over the same memory, for the state."""

    def __init__(self, vocabulary: int, orders: int, rows: int, slots: int) -> None:
        self.orders, self.rows, self.slots = orders, rows, slots
        self.first: Tensor = torch.zeros(vocabulary, vocabulary)
        more = max(orders - 1, 0)
        self.tags: Any = memoryview(bytearray(8 * more * rows)).cast('q')  # 0: empty
        self.totals: Any = memoryview(bytearray(4 * more * rows)).cast('f')
        self.tokens: Any = memoryview(bytearray(8 * more * rows * slots)).cast('q')
        self.counts: Any = memoryview(bytearray(4 * more * rows * slots)).cast('f')
        self.tag: Tensor = self.over(self.tags, torch.long).view(more, rows)
        self.total: Tensor = self.over(self.totals, torch.float).view(more, rows)
        self.token: Tensor = self.over(self.tokens, torch.long).view(more, rows, slots)
        self.count: Tensor = self.over(self.counts, torch.float).view(more, rows, slots)
        self.past: list[int] = [0] * max(orders, 1)                        # the last tokens, newest first

    @staticmethod
    def over(held: Any, dtype: torch.dtype) -> Tensor:
        """A tensor over the same memory (none to share if it is empty)."""
        return torch.frombuffer(held, dtype=dtype) if len(held) else torch.zeros(0, dtype=dtype)

    def places(self) -> list[tuple[int, int]]:
        """For each order over 1, the place and the tag of the context the last tokens are."""
        found: list[tuple[int, int]] = []
        key = (self.past[0] + 1) * 0x9E3779B1 & 0xFFFFFFFF
        for k in range(1, self.orders):
            key = (key ^ (self.past[k] + 1)) * 0x9E3779B1 & 0xFFFFFFFF
            key ^= key >> 15
            found.append((key % self.rows, (key * 0x85EBCA6B >> 7 & 0x3FFFFFFF) + 1))
        return found

    def find(self, order: int, place: int, tag: int) -> int:
        """Where the context is, of its two places; -1 if in neither."""
        base = order * self.rows
        for at in (place, place ^ 1):
            if self.tags[base + at] == tag:
                return at
        return -1

    def add(self, value: int) -> None:
        """`value` came after the last tokens; then it is the newest of them."""
        self.first[self.past[0], value] += 1
        slots = self.slots
        for order, (place, tag) in enumerate(self.places()):
            base = order * self.rows
            at = self.find(order, place, tag)
            if at < 0:                                                     # a new context: where less is lost
                at = place if self.totals[base + place] <= self.totals[base + (place ^ 1)] else place ^ 1
                self.tags[base + at] = tag
                self.totals[base + at] = 0
                for slot in range((base + at) * slots, (base + at + 1) * slots):
                    self.tokens[slot] = 0
                    self.counts[slot] = 0
            self.totals[base + at] += 1
            low = (base + at) * slots
            tokens, counts = self.tokens[low:low + slots].tolist(), self.counts[low:low + slots].tolist()
            hit = next((slot for slot in range(slots) if tokens[slot] == value and counts[slot] > 0), -1)
            if hit >= 0:
                self.counts[low + hit] += 1
            else:
                slot = counts.index(min(counts))                           # the first of the smallest
                self.tokens[low + slot] = value
                self.counts[low + slot] = 1
        self.past = [value] + self.past[:-1]

    def read(self) -> tuple[Tensor, list[int], list[float], list[float]]:
        """For the context the last tokens are: order 1's row of counts; and for the orders over 1, the tokens
        ((orders - 1) * slots, order by order), their counts (0 where there is none) and the totals (orders - 1)."""
        row = self.first[self.past[0]]
        more, slots = self.orders - 1, self.slots
        tokens: list[int] = [0] * (more * slots)
        counts: list[float] = [0.0] * (more * slots)
        totals: list[float] = [0.0] * more
        for order, (place, tag) in enumerate(self.places()):
            at = self.find(order, place, tag)
            if at >= 0:
                low = (order * self.rows + at) * slots
                tokens[order * slots:(order + 1) * slots] = self.tokens[low:low + slots].tolist()
                counts[order * slots:(order + 1) * slots] = self.counts[low:low + slots].tolist()
                totals[order] = self.totals[order * self.rows + at]
        return row, tokens, counts, totals

    def state_dict(self) -> dict[str, Any]:
        return dict(first=self.first, tag=self.tag, total=self.total, token=self.token, count=self.count,
                    past=self.past)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('first', 'tag', 'total', 'token', 'count'):
            getattr(self, name).copy_(state[name])
        self.past = list(state['past'])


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
    graph: on a GPU, record the pass for one byte and play it back. counts: the orders counted (0: none), in
    count_rows places of count_slots tokens each for every order over 1; count_lr: the rate of the experts' trust
    and concentrations. settle: the rates are divided by sqrt(1 + changes / settle) (0: not)."""
    def __init__(self, device: str, *, layers: int = 4, width: int = 128, heads: int = 4, context: int = 128,
                 stride: int = 16, lr: float = 1e-3, warmup: int = 100, weight_decay: float = 0.0,
                 clip: float = 1.0, graph: bool = True, vocabulary: int = 256, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 1.0, exclude: bool = False, share: bool = False,
                 counts: int = 0, count_rows: int = 1 << 20, count_slots: int = 8, count_lr: float = 1e-2,
                 settle: float = 0.0) -> None:
        if not 1 <= stride <= context:
            raise ValueError(f'stride must be from 1 to context ({context}), not {stride}')
        if counts and vocabulary == BYTES:
            raise ValueError('counts are of tokens: they need a vocabulary')
        self.layers, self.width, self.context, self.stride = layers, width, context, stride
        self.lr, self.warmup, self.clip = lr, warmup, clip
        self.count_lr, self.settle = count_lr, settle
        self.half: int = context // 2                                      # the bytes read again when the rest go
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.model = Transformer(layers, width, heads, context, V).to(device)
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        self.ruled: Tensor = torch.zeros(context + 1, dtype=torch.bool, device=device)   # was the rule applied to it?
        self.rule: bool = False                                            # is it, to the token that comes next?
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        # The experts: what they are trusted and the logs of their concentrations; and, for each place of the window,
        # what was read when its token was predicted, in one row: order 1's row (V), the other orders' tokens and
        # their counts (more * slots each), and the bins of the totals (one an order).
        self.orders: int = counts
        more = max(counts - 1, 0)
        self.memory: Optional[Counts] = Counts(V, counts, count_rows, count_slots) if counts else None
        self.trust: nn.Parameter = nn.Parameter(torch.zeros(counts, BINS, device=device))
        self.loga: nn.Parameter = nn.Parameter(torch.zeros(counts, device=device))
        self.seen: Tensor = torch.zeros(context if counts else 0, V + 2 * more * count_slots + counts, device=device)
        self.trust_c: Tensor = torch.zeros(counts, BINS)                   # trust and a on the CPU, for the scores,
        self.a_c: Tensor = torch.ones(counts)                              # as they were at the last change
        self.rank: Tensor = torch.arange(counts)
        if counts:
            self.optimizer.add_param_group(dict(params=[self.trust, self.loga], lr=count_lr, weight_decay=0.0))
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

    @torch.no_grad()
    def experts(self) -> None:
        """The counts' scores for the next token added to the net's; what was read becomes the window's newest row."""
        if self.memory is None:
            return
        row, tokens, counts, totals = self.memory.read()
        more, slots = self.orders - 1, self.memory.slots
        sizes = torch.tensor([float(row.sum())] + totals).add_(1).log2_().long().clamp_(max=BINS - 1)
        where, held = torch.tensor(tokens, dtype=torch.long), torch.tensor(counts)
        trust = self.trust_c[self.rank, sizes]
        said = trust[0] * torch.log1p(row / self.a_c[0])                   # on the CPU: a row and a few numbers
        if more:
            said.index_add_(0, where, (trust[1:, None] * torch.log1p(held.view(more, slots) / self.a_c[1:, None]))
                            .reshape(-1))
        sent = torch.cat([said, row, where.float(), held, sizes.float()]).to(self.logits.device)   # in one piece
        self.logits.add_(sent[:len(row)])
        self.seen[:-1] = self.seen[1:].clone()
        self.seen[-1] = sent[len(row):]

    def said(self) -> Tensor:
        """What the experts add to the scores of each place of the window, (context, V), from what each read then
        and trust and a as they are now: the same sum as in experts(), with its gradient."""
        V, more = self.vocabulary, self.orders - 1
        slots = self.memory.slots if self.memory is not None else 0
        first, flat, kept, bins = self.seen.split([V, more * slots, more * slots, self.orders], 1)
        bins = bins.long()
        a = self.loga.exp()
        order = torch.arange(self.orders, device=bins.device).expand(len(bins), -1)
        trust = self.trust[order, bins]                                    # (context, orders)
        added = trust[:, :1] * torch.log1p(first / a[0])
        if more:
            each = trust[:, 1:, None] * torch.log1p(kept.reshape(-1, more, slots) / a[1:, None])
            added = added.scatter_add(1, flat.long(), each.reshape(len(bins), -1))
        return added

    def mirror(self) -> None:
        """Trust and a as they are now, to the CPU, where the scores are put together."""
        self.trust_c, self.a_c = self.trust.detach().cpu().clone(), self.loga.detach().exp().cpu()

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
            if self.memory is not None:
                self.memory.add(value)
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
            self.experts()
            self.logits.masked_fill_(~self.tokens.stands, -math.inf)
            if self.rule:
                self.tokens.lower(self.logits, value)
            return [(new, whole) for new, whole, _, _, _ in made] or None
        return None

    def update(self) -> None:
        """One step on the last `context` bytes, as one row, each byte predicted from those before it in the row."""
        inputs, targets = self.stream[None, :-1], self.stream[1:]
        scale = min(1.0, (self.updates + 1) / self.warmup)
        if self.settle:
            scale /= math.sqrt(1 + self.updates / self.settle)
        for group, rate in zip(self.optimizer.param_groups, (self.lr, self.count_lr)):
            group['lr'] = rate * scale
        scores = self.model(inputs)[0]
        if self.orders:
            scores = scores + self.said()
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
        if self.orders:
            self.mirror()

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
        counting = 0.0
        if self.memory is not None:                                        # a row of V read and scored, the other
            each = 4 * self.vocabulary + 15 * (self.orders - 1) * self.memory.slots   # orders' slots the same; and
            counting = each * (1 + 2 * c / self.stride)                    # again, with the gradient, in the window
        return dict(flops_per_byte=(predicting + again + training + counting) / self.rate)

    def state_dict(self) -> dict[str, Any]:
        state = dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                     stream=self.stream, filled=self.filled, recent=self.recent, keys=self.keys, values=self.values,
                     at=self.at, logits=self.logits, ruled=self.ruled, rule=self.rule,
                     tokens=self.tokens.state_dict())
        if self.memory is not None:
            state.update(memory=self.memory.state_dict(), trust=self.trust.detach(), loga=self.loga.detach(),
                         seen=self.seen)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.filled, self.at = state['updates'], state['filled'], state['at']
        self.rule = state['rule']
        self.tokens.load_state_dict(state['tokens'])
        for name in ('stream', 'recent', 'keys', 'values', 'logits', 'ruled'):
            getattr(self, name).copy_(state[name])                         # into the memory the recording uses
        if self.memory is not None:
            self.memory.load_state_dict(state['memory'])
            with torch.no_grad():
                self.trust.copy_(state['trust'])
                self.loga.copy_(state['loga'])
            self.seen.copy_(state['seen'])
            self.mirror()
