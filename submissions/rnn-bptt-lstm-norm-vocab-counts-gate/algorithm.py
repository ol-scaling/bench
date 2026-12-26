"""rnn-bptt-lstm-norm-vocab-counts with the experts' trust read from the net: with `gate: false` it is that
submission, to the bit.

There an order's trust is one number for each size of its context's total. Here (`gate: true`) it is that number
plus G h, h the outputs of all the layers, the ones the scores are read from: the net says, token by token, how
far each order of counts is to be believed. That is the gating net of a mixture of experts (Jacobs, Jordan,
Nowlan and Hinton 1991), here over the experts of a product. G (L n by orders) starts at 0, where this is the
parent; it is a weight like the others, with the same gradient of the same loss (which now also reaches the net
through the trust it gave) and the same Adam step, and like the experts' other weights it has no fast part. The
weights' order: the parent's, then G. The parent's text follows.

----

rnn-bptt-lstm-fast on the tokens of rnn-eprop-vocab-cut, with experts that count, and with a net that does not
depend on the size of its weights: the union of two children of rnn-bptt-lstm-fast.

One child (tokens, counts) is this with `norm`, `bound`, `dense` false and `decay` 0, to the bit; the other (norm,
bound, dense, decay) is this with `vocabulary: 256`, to the bit. Their texts follow, then the parent's. Where the
two meet:

the weights are, in order: a table a layer, W a layer, a bias a layer, the scores' weights and their bias, then
with `norm` a gain a layer, then with `counts` the experts' trust and log a. The fast part is given as in each
child: to all but the experts' weights (`fast_on: all`), the gains with the biases (`fast_on: bias`);
with `dense` a layer reads its own row of its own table, its outputs a token ago, and the outputs of every layer
under it; the table's row is added before the normalisation, so its gradient is the pull before it;
`decay` counts bytes, not tokens: the rate of a change is lr / sqrt(1 + b / decay), b the bytes of the stream read
before the window's first token (with bytes that is the other child's (changes - 1) * horizon). The table's rows
that a window read take the step at that rate; a row not read has no gradient and so no step at any rate, which
is why the step on the rows read alone is still the step on the whole table;
a new token's rows are copied as before; a gain is of a cell, not of a token, and needs nothing.

---- the child with tokens ----

With `vocabulary: 256` no token is made and this is rnn-bptt-lstm-fast, to the bit; with `fast_lr: 0` it is
rnn-bptt-lstm-vocab, to the bit. With both (class Tokens: the same text as in the other submissions on these tokens):

a new token ab starts where its halves were, in both parts: the row it adds to the cells is b's, its scores are
a's, lowered by log(count(a) / count(ab)) with `share` (in the slow part);
with `exclude`, the scores of tokens that cannot come next under longest match are left a millionth of the
probability between them in what is given out, and none in what is learned from;
the table has a row a token, of which a window reads `horizon` at most, so its step is taken on those rows alone.
That is the same step as on the whole table: a row not read has no gradient, its mean square only fades and its
fast part only decays, and both are made up for when the row is next read (beta2, and 1 - fast_decay, to the
power of the changes since; the fast part before the row is read, since the weight is their sum).

`rate`: the bytes a token is taken to have, for cost().

Counts (class Counts): `counts` orders of them, as experts beside the net; see __init__.

---- the child with norm, bound, dense, decay ----

The parent's weights walk at Adam's fixed step: their root mean square is lr times the root of the number of
changes (0.9 at 10 MB, 3.0 at 100 MB, at every width). A cell sums a row of them, so what the gates are given
grows with the stream and with the width until they saturate; the parent's widest net comes apart before 100 MB.
Three changes to the net, each a switch, each from Bellard's NNCP (2019, section 2):

  norm   each of a layer's four parts (forget, in, out, new) is brought to mean 0 and deviation 1 over the layer's
         cells, then given a gain and a bias a cell (layer normalisation). The parts no longer change when W and
         the table are scaled: the walk then only lowers the rate relative to the weights, as 1 / |w|.
  bound  c = f c + min(1 - f, i) j and h = o c: the cell stays within -1 and 1 without a tanh.
  dense  a layer reads every layer under it, not only the one just under.

And one to the step: `decay` > 0 gives the slow part the rate lr / sqrt(1 + bytes / decay), the schedule of
rnn-eprop-stack-decay; the fast part's rate stays its own. With all four off this is the parent, to the bit.
The gradient is exact over the window, as in the parent; the passes back through the normalisation and the
minimum are written out in `change`.

---- the parent, rnn-bptt-lstm-fast ----

rnn-bptt-lstm with each weight in two parts: a slow one and a fast one that decays.

The parent (a stack of LSTM layers on bytes, the exact gradient of windows of `horizon` bytes that do not overlap,
Adam without a first moment at a constant rate) is unchanged in its net, its passes and its gradient. What changes
is where a step goes. A weight is slow + fast. Both take every step, the slow part at `lr`, the fast part at its
own rate; and at every change the fast part falls back toward zero by the fraction `fast_decay`. So the slow part
is the parent's weight, and the fast part is a memory of the last 1 / fast_decay changes: what the bytes near now
asked of the weights, forgotten as the stream moves on. The gradient is taken at the sum, once, as in the parent.

As a model of the stream: the best weights drift in two ways, slowly and for good (the language being learned),
and quickly and back (the page being read). Slow = a random walk, fast = a walk pulled back to zero; the filter
for that model, with the diagonal scaling Adam already has, is this update.

The fast rate is learned from the stream (`meta` > 0). The fast part is linear in its rate, to first order, so
the derivative of a window's loss by the log of the rate is the window's gradient times the fast part: one dot
product a change. The log of the rate takes a step of `meta` against that derivative, scaled by its own running
root mean square. One rate for all weights, or one a tensor (`meta_each`). `fast_lr` is where it starts (and
where it stays, with `meta` 0). `fast_on` gives the fast part to some tensors only (table, rec, bias, out, joined
by +): for measuring where the memory matters. With `fast_lr` 0 this is the parent, to the bit.
"""
import heapq
import math
from typing import Any, Optional
import torch
from torch import Tensor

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

class Counts:
    """How often each token has followed the last k tokens, for k from 1 to `orders`, in memory of a fixed size.

    Order 1: a table of V by V counts, exact. Order k over 1: the k tokens are hashed to one of `rows` places, each
    with `slots` pairs of a token and its count, a tag to tell contexts that share a place apart, and the context's
    total. A context has two places it may be in (a place and its neighbour); a new context takes the one whose
    total is smaller. A token not among a context's slots takes the slot with the smallest count. So frequent
    contexts and their frequent successors are kept, and what is lost is rare.

    What the scores are given is in Algorithm.step; this class only counts and reads."""

    def __init__(self, device: str, vocabulary: int, orders: int, rows: int, slots: int) -> None:
        self.orders, self.rows, self.slots = orders, rows, slots
        device = 'cpu'                                                     # read and written one number at a time: memory, not arithmetic
        self.first: Tensor = torch.zeros(vocabulary, vocabulary, device=device)
        more = max(orders - 1, 0)
        self.tag: Tensor = torch.zeros(more, rows, dtype=torch.long, device=device)      # 0: empty
        self.total: Tensor = torch.zeros(more, rows, device=device)
        self.token: Tensor = torch.zeros(more, rows, slots, dtype=torch.long, device=device)
        self.count: Tensor = torch.zeros(more, rows, slots, device=device)
        self.past: list[int] = [0] * max(orders, 1)                        # the last tokens, newest first

    def places(self) -> list[tuple[int, int]]:
        """For each order over 1, the place and the tag of the context the last tokens are."""
        found, key = [], (self.past[0] + 1) * 0x9E3779B1 & 0xFFFFFFFF
        for k in range(1, self.orders):
            key = (key ^ (self.past[k] + 1)) * 0x9E3779B1 & 0xFFFFFFFF
            key ^= key >> 15
            found.append((key % self.rows, (key * 0x85EBCA6B >> 7 & 0x3FFFFFFF) + 1))
        return found

    def find(self, order: int, place: int, tag: int) -> int:
        """Where the context is, of its two places; -1 if in neither."""
        for at in (place, place ^ 1):
            if int(self.tag[order, at]) == tag:
                return at
        return -1

    def add(self, value: int) -> None:
        """`value` came after the last tokens; then it is the newest of them."""
        self.first[self.past[0], value] += 1
        for order, (place, tag) in enumerate(self.places()):
            at = self.find(order, place, tag)
            if at < 0:                                                     # a new context: where less is lost
                at = place if float(self.total[order, place]) <= float(self.total[order, place ^ 1]) else place ^ 1
                self.tag[order, at] = tag
                self.total[order, at] = 0
                self.token[order, at] = 0
                self.count[order, at] = 0
            self.total[order, at] += 1
            tokens, counts = self.token[order, at], self.count[order, at]
            hit = ((tokens == value) & (counts > 0)).nonzero()
            if len(hit):
                counts[hit[0, 0]] += 1
            else:
                slot = int(counts.argmin())
                tokens[slot] = value
                counts[slot] = 1
        self.past = [value] + self.past[:-1]

    def read(self) -> tuple[Tensor, float, Tensor, Tensor, Tensor]:
        """For the context the last tokens are: order 1's row of counts and its total; and for the orders over 1,
        the tokens (orders - 1, slots), their counts (0 where there is none) and the totals (orders - 1)."""
        row = self.first[self.past[0]]
        more = self.orders - 1
        tokens = torch.zeros(more, self.slots, dtype=torch.long, device=row.device)
        counts = torch.zeros(more, self.slots, device=row.device)
        totals = torch.zeros(more, device=row.device)
        for order, (place, tag) in enumerate(self.places()):
            at = self.find(order, place, tag)
            if at >= 0:
                tokens[order], counts[order], totals[order] = self.token[order, at], self.count[order, at], self.total[order, at]
        return row, float(row.sum()), tokens, counts, totals

    def state_dict(self) -> dict[str, Any]:
        return dict(first=self.first, tag=self.tag, total=self.total, token=self.token, count=self.count, past=self.past)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('first', 'tag', 'total', 'token', 'count'):
            getattr(self, name).copy_(state[name])
        self.past = list(state['past'])


BINS: int = 32                                                             # sizes of a context's total, by powers of two


class Algorithm:
    def __init__(self, device: str, *, cells: int = 90, layers: int = 3, horizon: int = 10, lr: float = 1e-3,
                 opt: str = 'adam', beta1: float = 0.0, beta2: float = 0.9999, eps: float = 1e-8,
                 fast_lr: float = 0.0, fast_decay: float = 0.0, fast_on: str = 'all',
                 meta: float = 0.0, meta_each: bool = False, norm: bool = False, bound: bool = False,
                 dense: bool = False, norm_eps: float = 1e-5, decay: float = 0.0,
                 vocabulary: int = 256, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 1.0, exclude: bool = False, share: bool = False,
                 counts: int = 0, count_rows: int = 1 << 20, count_slots: int = 8, gate: bool = False) -> None:
        if opt not in ('sgd', 'adam'):
            raise ValueError(f'opt must be sgd or adam, not {opt!r}')
        if fast_lr and opt != 'adam':
            raise ValueError('the fast part is written for opt adam only')
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be at least {BYTES}, not {vocabulary}')
        if vocabulary > BYTES and opt == 'adam' and beta1:
            raise ValueError('with tokens the table is stepped a row at a time, which Adam with a first moment is not')
        if decay < 0:
            raise ValueError(f'decay must be 0 or more, not {decay}')
        n, L, K = cells, layers, horizon
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.lazy: bool = vocabulary > BYTES                               # the table stepped on the rows read alone
        self.n, self.L, self.K, self.lr, self.opt, self.beta1, self.beta2, self.eps = n, L, K, lr, opt, beta1, beta2, eps
        self.norm, self.bound, self.dense, self.norm_eps, self.decay = norm, bound, dense, norm_eps, float(decay)
        self.rows = [n * (layer + 1) if dense else (2 * n if layer else n) for layer in range(L)]   # what a layer reads

        def start(rows: int, cols: int, spread: float) -> Tensor:
            return ((torch.rand(rows, cols) * 2 - 1) * spread).to(device)
        spread = 0.2                                                       # lstm-compress's, for the table and the scores
        # Per layer: table (256, 4n), the row a byte adds to the four parts of every cell (forget, in, out, new);
        # W (n or 2n, 4n), from its own outputs a byte ago and then from the layer under it, started uniform with
        # variance 1 / rows, so that what a cell is given does not grow with the width; bias (4n), forget at 1.
        self.table = [start(V, 4 * n, spread) for _ in range(L)]
        self.W = [start(self.rows[layer], 4 * n, math.sqrt(3.0 / self.rows[layer])) for layer in range(L)]
        self.bias = [torch.zeros(4 * n, device=device) for _ in range(L)]
        for b in self.bias:
            b[:n] = 1.0
        self.out = start(L * n, V, spread)
        self.out_bias = torch.zeros(V, device=device)
        self.gain = [torch.ones(4 * n, device=device) for _ in range(L)] if norm else []   # after the normalisation
        self.weights = [*self.table, *self.W, *self.bias, self.out, self.out_bias, *self.gain]
        # Counts (class Counts) as experts beside the net: a token that has followed the last k tokens c times gets
        # trust * log(1 + c / a) added to its score. That is the predictive probability of a Dirichlet-multinomial
        # with concentration a, as a factor in a product of experts with the net. `trust` (one for each order and
        # each size of the context's total, by powers of two) and log a (one an order) are weights like the others:
        # they take the same gradient and the same step. They start at 0, where the scores are the net's alone.
        self.orders = counts
        if counts:
            if vocabulary == BYTES:
                raise ValueError('counts are of tokens: they need a vocabulary')
            self.memory = Counts(device, V, counts, count_rows, count_slots)
            self.trust = torch.zeros(counts, BINS, device=device)
            self.loga = torch.zeros(counts, device=device)
            self.weights += [self.trust, self.loga]
            # `gate`: the trust of an order is its number for the context's size plus a number read from the net's
            # outputs, G h: the net says when an order is to be believed (the gating net of a mixture of experts).
            # G starts at 0; its gradient, and what it sends back into the net, are of the same loss.
            self.gated = gate
            if gate:
                self.G = torch.zeros(L * n, counts, device=device)
                self.weights += [self.G]
            self.seen_trust = torch.zeros(K, counts, device=device)
            self.seen_first = torch.zeros(K, V, device=device)             # what each step of the window read
            self.seen_tokens = torch.zeros(K, max(counts - 1, 0), count_slots, dtype=torch.long, device=device)
            self.seen_counts = torch.zeros(K, max(counts - 1, 0), count_slots, device=device)
            self.seen_bins = torch.zeros(K, counts, dtype=torch.long, device=device)
        self.m = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' and beta1 else []
        self.v = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' else []
        self.updates = 0
        self.stamp = [torch.zeros(V, dtype=torch.long, device=device) for _ in range(L)]   # a row's last change
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        # Kept: the sum (the weight, in self.weights) and the fast part.
        self.fast_lr, self.fast_decay = fast_lr, fast_decay
        self.fast = [torch.zeros_like(p) for p in self.weights] if fast_lr else []
        self.meta, self.meta_each = meta, meta_each
        self.lograte = [math.log(fast_lr) if fast_lr else 0.0 for _ in self.weights]
        self.metasq = [0.0 for _ in self.weights]
        # The fast part: of all the net's weights, the gains among them; the experts' weights, last, have none.
        net = 3 * L + 2 + len(self.gain)
        groups = dict(table=range(0, L), rec=range(L, 2 * L), out=range(3 * L, 3 * L + 2),
                      bias=[*range(2 * L, 3 * L), *range(3 * L + 2, net)])
        self.fast_idx = set(range(net)) if fast_on == 'all' else set(i for name in fast_on.split('+') for i in groups[name])
        # With tokens, a table row's fast part is brought down to now when the row is next read: when it last was.
        self.decayed = [torch.zeros(V, dtype=torch.long, device=device) for _ in range(L)]
        self.late = [self.lazy and bool(fast_lr) and layer in self.fast_idx for layer in range(L)]
        self.read = 0                                                      # bytes of the stream learned from
        self.begun = 0                                                     # and of them, before the window now open
        # The state, and what the window's bytes left behind for the backward pass, one row a byte.
        self.h = torch.zeros(L, n, device=device)
        self.c = torch.zeros(L, n, device=device)
        self.at = 0                                                        # bytes of the window whose scores are out
        self.bytes = torch.zeros(K, dtype=torch.long, device=device)       # the byte each step read
        self.X = [torch.zeros(K, self.rows[layer], device=device) for layer in range(L)]   # what W was given
        self.S = torch.zeros(L, K, 4 * n, device=device)                   # the four parts, squashed
        self.Cp = torch.zeros(L, K, n, device=device)                      # the cell states before the step
        self.TC = torch.zeros(L, K, n, device=device)                      # tanh of the cell states after it (with bound: the states)
        self.XH = torch.zeros(L, K, 4, n, device=device)                   # the four parts at mean 0 and deviation 1
        self.SG = torch.zeros(L, K, 4, 1, device=device)                   # the deviations they had
        self.H = torch.zeros(K, L * n, device=device)                      # the outputs the scores were read from
        self.D = torch.zeros(K, V, device=device)                     # probabilities given, less the byte that came
        self.logits = torch.zeros(V, device=device)
        self.cannot: Optional[Tensor] = None                               # the tokens excluded from the scores now out
        self.step(torch.zeros((), dtype=torch.long, device=device))

    def step(self, byte: Tensor) -> None:
        """Take `byte` into the state and work out the scores for the next one."""
        n, t = self.n, self.at
        self.bytes[t] = byte
        index = int(byte) if any(self.late) else 0                         # a number, so that reading a row waits for nothing
        for layer in range(self.L):
            x = self.X[layer][t]
            x[:n] = self.h[layer]
            if layer:                                                      # the layers under it have already moved on to this byte
                x[n:] = self.h[:layer].reshape(-1) if self.dense else self.h[layer - 1]
            pre = x @ self.W[layer]
            if self.late[layer]:
                self.bring(layer, index)
            pre += self.table[layer][byte]
            if self.norm:
                u = pre.view(4, n)
                u = u - u.mean(1, keepdim=True)
                sg = u.pow(2).mean(1, keepdim=True).sqrt_()
                xh = u / (sg + self.norm_eps)
                self.XH[layer, t] = xh
                self.SG[layer, t] = sg
                pre = xh.reshape(-1) * self.gain[layer]
            pre += self.bias[layer]
            s = self.S[layer, t]
            torch.sigmoid(pre[:3 * n], out=s[:3 * n])
            torch.tanh(pre[3 * n:], out=s[3 * n:])
            self.Cp[layer, t] = self.c[layer]
            if self.bound:
                c = torch.addcmul(s[:n] * self.c[layer], torch.minimum(1 - s[:n], s[n:2 * n]), s[3 * n:])
                self.c[layer] = c
                self.TC[layer, t] = c
                self.h[layer] = s[2 * n:3 * n] * c
            else:
                c = torch.addcmul(s[:n] * self.c[layer], s[n:2 * n], s[3 * n:])
                self.c[layer] = c
                tc = torch.tanh(c, out=self.TC[layer, t])
                self.h[layer] = s[2 * n:3 * n] * tc
        hidden = self.H[t]
        hidden.copy_(self.h.reshape(-1))
        self.logits = torch.addmv(self.out_bias, self.out.t(), hidden)
        if self.orders:
            row, total, tokens, counts, totals = self.memory.read()
            sizes = torch.cat([torch.tensor([total]), totals]).add_(1).log2_().long().clamp_(max=BINS - 1)
            more, slots = tokens.shape                                     # all of it to the device in one piece
            sent = torch.cat([row, tokens.reshape(-1).float(), counts.reshape(-1), sizes.float()]).to(self.logits.device)
            row, tokens, counts, sizes = sent.split([len(row), more * slots, more * slots, self.orders])
            tokens, counts, sizes = tokens.long().reshape(more, slots), counts.reshape(more, slots), sizes.long()
            self.seen_first[t], self.seen_tokens[t], self.seen_counts[t], self.seen_bins[t] = row, tokens, counts, sizes
            trust, a = self.trust[torch.arange(self.orders, device=row.device), sizes], self.loga.exp()
            if self.gated:
                trust = trust + hidden @ self.G
            self.seen_trust[t] = trust
            self.logits.add_(trust[0] * torch.log1p(row / a[0]))
            if self.orders > 1:
                self.logits.index_add_(0, tokens.reshape(-1), (trust[1:, None] * torch.log1p(counts / a[1:, None])).reshape(-1))

    def bring(self, layer: int, row: int) -> None:
        """The fast part of a table row, decayed for the changes since it was last brought down, and the row with it."""
        keep = (1 - self.fast_decay) ** (self.updates - self.decayed[layer][row]).double()
        f = self.fast[layer][row]
        gone = f * (1 - keep).to(f.dtype)
        self.table[layer][row] -= gone
        self.fast[layer][row] = f - gone
        self.decayed[layer][row] = self.updates

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        d = self.D[self.at]
        off = ~self.tokens.stands if self.cannot is None else ~self.tokens.stands | self.cannot
        torch.softmax(self.logits.masked_fill(off, -math.inf), 0, out=d)
        d[byte] -= 1.0
        self.at += 1
        self.read += len(self.tokens.pieces[int(byte)]) if self.lazy else 1
        if self.at == self.K:
            self.change()
            self.at = 0
            self.begun = self.read
        if self.vocabulary == BYTES:
            self.step(byte)
            return None
        value = int(byte)
        if self.orders:
            self.memory.add(value)
        made, rule = self.tokens.see(value)
        L = self.L
        for new, _, first, second, down in made:                           # a new token starts where its halves were
            for layer, table in enumerate(self.table):
                if self.late[layer]:
                    self.bring(layer, int(second))
                    self.decayed[layer][new] = self.updates
                table[new] = table[second]
                if self.fast:
                    self.fast[layer][new] = self.fast[layer][second]
            self.out[:, new] = self.out[:, first]
            self.out_bias[new] = self.out_bias[first] - down
            if self.fast:
                self.fast[3 * L][:, new] = self.fast[3 * L][:, first]
                self.fast[3 * L + 1][new] = self.fast[3 * L + 1][first]
        self.step(byte)
        self.cannot = self.tokens.lower(self.logits, value).clone() if rule else None
        return [(new, whole) for new, whole, _, _, _ in made] or None

    def gradient(self) -> list[Tensor]:
        """The exact gradient of the window's summed loss, a tensor a weight; of the table with tokens, a row for
        each token the window read."""
        n, L, K = self.n, self.L, self.K
        DH = self.D @ self.out.t()                                         # (K, L n): the loss's pull on each output
        if self.orders:                                                    # what the experts said, by D
            a = self.loga.exp()
            first = torch.log1p(self.seen_first / a[0])
            said = [(self.D * first).sum(1, keepdim=True)]                 # (K, 1)
            lean = [(self.D * (1 - torch.exp(-first))).sum(1, keepdim=True)]   # c / (c + a) = 1 - 1 / (1 + c / a)
            if self.orders > 1:
                d = self.D.gather(1, self.seen_tokens.reshape(K, -1)).reshape(self.seen_counts.shape)
                d = d * (self.seen_counts > 0)
                said.append((d * torch.log1p(self.seen_counts / a[1:, None])).sum(2))
                lean.append((d * self.seen_counts / (self.seen_counts + a[1:, None])).sum(2))
            said, lean = torch.cat(said, 1), torch.cat(lean, 1)            # (K, orders)
            if self.gated:
                DH += said @ self.G.t()                                    # through the trust the outputs gave
        SD = self.S * (1 - self.S)                                         # the slopes of the squashings
        SD[:, :, 3 * n:] = 1 - self.S[:, :, 3 * n:] ** 2
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts as W and the table gave them
        DG = DP if not self.norm else torch.zeros_like(DP)                 # and on them after the gain, before squashing
        dh_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through W
        dc_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through the cell
        for t in range(K - 1, -1, -1):
            under = torch.zeros(L, n, device=DH.device)                    # from the layers over a layer, at this byte
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                f, i, o, j = s[:n], s[n:2 * n], s[2 * n:3 * n], s[3 * n:]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer] + under[layer]
                dg = DG[layer, t]
                tc = self.TC[layer, t]
                if self.bound:
                    dc = dc_later[layer] + dh * o
                    took_i = i < 1 - f                                     # where min(1 - f, i) is i
                    pull = dc * j
                    torch.sub(dc * self.Cp[layer, t], pull * (~took_i), out=dg[:n])
                    torch.mul(pull, took_i, out=dg[n:2 * n])
                    torch.mul(dh, tc, out=dg[2 * n:3 * n])
                    torch.mul(dc, torch.where(took_i, i, 1 - f), out=dg[3 * n:])
                else:
                    dc = torch.addcmul(dc_later[layer], dh * o, 1 - tc * tc)
                    torch.mul(dc, self.Cp[layer, t], out=dg[:n])
                    torch.mul(dc, j, out=dg[n:2 * n])
                    torch.mul(dh, tc, out=dg[2 * n:3 * n])
                    torch.mul(dc, i, out=dg[3 * n:])
                dg *= SD[layer, t]
                dc_later[layer] = dc * f
                dp = dg
                if self.norm:                                              # back through (u - mean) / (deviation + eps)
                    xh, sg = self.XH[layer, t], self.SG[layer, t]
                    dx = (dg * self.gain[layer]).view(4, n)
                    back = (dx - dx.mean(1, keepdim=True)) / (sg + self.norm_eps)
                    back -= xh * ((dx * xh).mean(1, keepdim=True) / sg.clamp(min=1e-30))
                    dp = DP[layer, t]
                    dp.copy_(back.reshape(-1))
                back = self.W[layer] @ dp
                dh_later[layer] = back[:n]
                if layer and self.dense:
                    under[:layer] += back[n:].view(layer, n)
                elif layer:
                    under[layer - 1] += back[n:]
        if self.lazy:
            grads = [DP[layer] for layer in range(L)]                      # of the table: a row for each token read
        else:
            grads = [torch.zeros_like(p).index_add_(0, self.bytes, DP[layer]) for layer, p in enumerate(self.table)]
        grads += [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DG[layer].sum(0) for layer in range(L)]
        grads += [self.H.t() @ self.D, self.D.sum(0)]
        if self.norm:
            grads += [(DG[layer] * self.XH[layer].reshape(K, 4 * n)).sum(0) for layer in range(L)]
        if self.orders:                                                    # of trust and log a
            order = torch.arange(self.orders, device=said.device).expand(K, -1)
            grads += [torch.zeros_like(self.trust).index_put_((order.reshape(-1), self.seen_bins.reshape(-1)),
                                                              said.reshape(-1), accumulate=True),
                      -(self.seen_trust * lean).sum(0)]
            if self.gated:
                grads += [self.H.t() @ said]
        return grads

    def change(self) -> None:
        """One step on the gradient of the window's summed loss."""
        L = self.L
        grads = self.gradient()
        self.updates += 1
        if self.opt == 'sgd':
            for i, (p, g) in enumerate(zip(self.weights, grads)):
                if self.lazy and i < L:
                    p.index_add_(0, self.bytes, g, alpha=-self.lr)
                else:
                    p.add_(g, alpha=-self.lr)
            return
        fix = math.sqrt(1 - self.beta2 ** self.updates)
        if self.meta and self.fast_lr:
            z = [float((g * (f[self.bytes] if self.lazy and i < L else f)).sum()) if i in self.fast_idx else 0.0
                 for i, (g, f) in enumerate(zip(grads, self.fast))]
            if not self.meta_each:
                z = [sum(z)] * len(z)
            for i in self.fast_idx:
                self.metasq[i] = self.beta2 * self.metasq[i] + (1 - self.beta2) * z[i] * z[i]
                rms = math.sqrt(self.metasq[i] / (1 - self.beta2 ** self.updates)) + 1e-30
                self.lograte[i] -= self.meta * z[i] / rms
        lr = self.lr / math.sqrt(1 + self.begun / self.decay) if self.decay else self.lr
        rate = lr * fix / (1 - self.beta1 ** self.updates) if self.beta1 else lr * fix
        for i, (p, g, v) in enumerate(zip(self.weights, grads, self.v)):
            if self.lazy and i < L:                                        # the table: the rows read, each once
                rows, where = torch.unique(self.bytes, return_inverse=True)
                g = torch.zeros(len(rows), g.shape[1], device=g.device).index_add_(0, where, g)
                faded = v[rows] * (self.beta2 ** (self.updates - self.stamp[i][rows]).double()).to(v.dtype)[:, None]
                faded.addcmul_(g, g, value=1 - self.beta2)
                v[rows] = faded
                self.stamp[i][rows] = self.updates
                den = faded.sqrt().add_(self.eps * fix)
                if self.fast_lr and i in self.fast_idx:                    # brought down to the last change as read
                    f = self.fast[i][rows]
                    ratio = math.exp(self.lograte[i]) / lr
                    p[rows] -= self.fast_decay * f + rate * (1 + ratio) * g / den
                    self.fast[i][rows] = (1 - self.fast_decay) * f - rate * ratio * g / den
                    self.decayed[i][rows] = self.updates
                else:
                    p[rows] -= rate * g / den
                continue
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            if self.beta1:
                g = self.m[i].lerp_(g, 1 - self.beta1)
            den = v.sqrt().add_(self.eps * fix)
            if self.fast_lr and i in self.fast_idx:
                f = self.fast[i]
                p.sub_(f, alpha=self.fast_decay)
                ratio = math.exp(self.lograte[i]) / lr
                f.mul_(1 - self.fast_decay).addcdiv_(g, den, value=-rate * ratio)
                p.addcdiv_(g, den, value=-rate * (1 + ratio))
            else:
                p.addcdiv_(g, den, value=-rate)

    def cost(self) -> dict[str, float]:
        """Per byte, a token taken to be `rate` bytes. Per token: products of matrices, at 2 a multiplication and
        addition: a layer's inputs with W going forward, W with the pull on its parts going back, and the two for
        W's gradient, so 3 times the forward; the same three for the scores' weights, L n by V. Then about 60
        operations a cell and layer on the gates (100 more with `norm`: about 25 a part and cell, there and back),
        4 V on the scores (2 V more with `exclude`), and the step: about 2 operations a weight with sgd, 7 with
        adam (9 with a first moment), and with a fast part 6 more (8 with its rate learned), once in `horizon`
        tokens. Of the table, with bytes, the whole and the gradient laid out in it; with tokens, the `horizon`
        rows read alone, and 3 operations a number of a row whose fast part is brought down as it is read."""
        n, L, V = self.n, self.L, self.vocabulary
        products = 3 * (2 * 4 * n * sum(self.rows) + 2 * L * n * V)
        each = dict(sgd=2, adam=9 if self.beta1 else 7)[self.opt]
        more = (8 if self.meta else 6) if self.fast_lr else 0
        step = 0.0
        for i, p in enumerate(self.weights):
            mine = each + (more if i in self.fast_idx else 0)
            if i < L and self.lazy:
                step += mine * self.K * 4 * n
            else:
                step += mine * p.numel() + (4 * n * V if i < L else 0)
        gates = (60 + (100 if self.norm else 0)) * n * L
        token = products + gates + 4 * V + (2 * V if self.tokens.exclude else 0) + step / self.K
        token += 3 * 4 * n * sum(self.late)
        if self.orders:                                                    # a row of V read and scored, and its part of the gradient;
            token += 8 * V + 30 * (self.orders - 1) * self.memory.slots    # the slots of the orders over 1, the same and kept
            token += 3 * 2 * L * n * self.orders if self.gated else 0      # G: forward, back, and its gradient
        return dict(flops_per_byte=token / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, m=self.m, v=self.v, fast=self.fast, lograte=self.lograte,
                    metasq=self.metasq, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Cp=self.Cp, TC=self.TC, H=self.H, D=self.D,
                    XH=self.XH, SG=self.SG, read=self.read, begun=self.begun,
                    logits=self.logits, stamp=self.stamp, decayed=self.decayed, tokens=self.tokens.state_dict(),
                    memory=self.memory.state_dict() if self.orders else None,
                    seen=[self.seen_first, self.seen_tokens, self.seen_counts, self.seen_bins, self.seen_trust] if self.orders else None,
                    cannot=self.cannot)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lograte, self.metasq = list(state['lograte']), list(state['metasq'])
        for name in ('weights', 'm', 'v', 'fast', 'X', 'stamp', 'decayed'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)
        for name in ('h', 'c', 'bytes', 'S', 'Cp', 'TC', 'H', 'D', 'XH', 'SG'):
            getattr(self, name).copy_(state[name])
        self.logits = state['logits'].to(self.h.device).clone()
        self.updates, self.at = state['updates'], state['at']
        self.read, self.begun = state['read'], state['begun']
        self.tokens.load_state_dict(state['tokens'])
        if self.orders:
            self.memory.load_state_dict(state['memory'])
            for mine, theirs in zip((self.seen_first, self.seen_tokens, self.seen_counts, self.seen_bins, self.seen_trust), state['seen']):
                mine.copy_(theirs)
        self.cannot = None if state['cannot'] is None else state['cannot'].to(self.h.device).clone()
