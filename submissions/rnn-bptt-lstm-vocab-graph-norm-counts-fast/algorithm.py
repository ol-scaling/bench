"""`rnn-bptt-lstm-vocab-graph-norm-counts`, the counting made faster; what is computed is the same.

In the parent the counts' part of a token's work took about as long as half the net's: the tables were torch
tensors read and written a number at a time, and the experts' scores were put together on the GPU in some twenty
small operations. Here the tables of the orders over 1 are flat typed views of plain bytes (the tensors of
the state are views of the same memory), the experts' scores are put together on the CPU from copies of trust
and a that are refreshed at each change, and they go to the device with what was read in one piece. The scores
differ from the parent's by rounding only (a sum taken in another order). The parent's text follows.

`rnn-bptt-lstm-vocab-graph-norm` with the counts of `rnn-bptt-lstm-vocab-counts` beside the net.

With `counts` k, how often each token has followed the last 1 to k tokens is kept in memory of a fixed size (class
Counts, the text of `rnn-bptt-lstm-vocab-counts`), and a token that has followed the last j tokens c times gets
trust * log(1 + c / a) added to its score: the predictive probability of a Dirichlet-multinomial with
concentration a, as a factor in a product of experts with the net. `trust` (one for each order and each size of
the context's total, by powers of two) and log a (one an order) start at 0, where the scores are the net's alone,
and are learned by the gradient of the same loss with Adam's step at the rate of the moment (no fast part, and
left out of the clipping: they are a few hundred numbers).

The counting and the reading are done outside the recorded work, one token at a time on the CPU: after the
recorded forward pass has written the net's scores, the experts' scores are added to them, and what was read is
kept for the window's gradient. The net's gradient needs no change: it goes back from the probabilities given,
which are those of the sum. `counts` needs `stride` equal to `horizon`.

The memory is about 400 MB at the defaults and is not counted by FLOPs; cost() counts the reading and scoring.

With `counts` 0 this is the parent, to the bit. The parent's text follows.

`rnn-bptt-lstm-vocab-graph-sched` with layer normalization on what goes into the gates.

In the parent what goes into a cell's four parts (forget, in, out, new) is a sum, inputs times W plus the token's
row plus a bias, and how large that sum is depends on how large the weights are. The weights grow as the run
goes (a random walk of about `lr` a change, ledger 21 Dec), the sums with them, and the gates end up pressed
flat against 0 and 1: the breakdowns of the wide nets. Here, with `norm`, each of the four parts of a layer has
its sum (without the bias) brought to mean 0 and variance 1 over the layer's cells, then multiplied by a gain
of its own for each cell (1 at the start) and given the bias: layer normalization (Ba, Kiros and Hinton 2016),
each of the four parts normalized apart, the cell state left as it is. The gradient goes back through the
normalization exactly.

What goes into the gates is then the same whatever the size of W and the table's rows: only their direction
counts. A weight that grows moves its direction less at each step of the same length, so the growth works as a
rate that falls by itself (Arora, Li and Lyu 2019, "auto rate-tuning"), and it cannot press the gates flat; only
the gains can, and they are 4 * cells numbers a layer. The scores' weights are not normalized. `decay` is
refused with `norm`: it would shrink the gains.

With `norm` false this is the parent, to the bit. The parent's text follows.

`rnn-bptt-lstm-vocab-graph-wd` with a rate that falls as the run goes: lr / sqrt(1 + changes / settle).

A stream is read once, so the rate that is best for the first megabytes (high: there is everything to learn) is
not the best for the hundredth (lower: the steps' noise is then most of what a step does). The parent's rate is
one number for the whole run, and at 1024 cells the two halves of the run want different ones: 1e-3 is ahead of
5e-4 to 14 to 35 MB and behind after. Here the rate at change N is lr / sqrt(1 + N / settle), no lower than
lr * floor: the inverse square root schedule of online gradient descent (Zinkevich 2003), which is `lr` at the
start and lr / sqrt(2) after `settle` changes. The fast part keeps its own rate (learned or fixed), which the
schedule leaves alone; the shrinking of `decay` stays at 1 - lr * decay, by the rate of the start.

With `settle` 0 this is the parent, to the bit. The parent's text follows.

`rnn-bptt-lstm-vocab-graph-overlap` with every weight shrunk a little at each change (decoupled weight decay).

Adam without a first moment divides each weight's gradient by its own running size, so a weight whose gradient is
mostly noise still moves about `lr` at every change, either way: a random walk, whose root mean square after N
changes is about lr * sqrt(N). The checkpoints of a broken run show just that (ledger, 21 Dec). Here each weight
is first multiplied by 1 - lr * decay and then stepped: the decay of AdamW (Loshchilov and Hutter 2019), which
shrinks the weight itself and stays out of Adam's division. A walk of steps `lr` shrunk so settles at a root mean
square near sqrt(lr / (2 * decay)). All the weights are shrunk, the biases too. A row of the table is shrunk when
it is read, once for every change since it was last read, so the table needs no pass of its own (the tokens of
the window that reads it see the row as it was left, the shrinking still owed: a few parts in a million). With the fast
weights the sum is what shrinks (the table's fast part has its own decay already).

With `decay` 0 this is the parent, to the bit. The parent's text follows.

`rnn-bptt-lstm-vocab-graph-clip` with windows that overlap: a change every `stride` tokens, credit `horizon` back.

The parent (the LSTM stack on tokens, recorded as CUDA graphs, Adam without a first moment, with or without the
fast weights and the clipping) changes its weights once every `horizon` tokens by the gradient of those tokens'
losses, carried back to the window's first token and no further. So one number sets two things: how often the
weights change, and how far a loss is carried back (between 0 and horizon - 1 tokens, by where the token falls).

Here they are two numbers. The weights change every `stride` tokens. The change is by the gradient of the losses
of those `stride` newest tokens alone (each token's loss is counted once in the run, as in the parent: nothing is
learned from twice), carried back through the last `horizon` tokens, so every loss reaches between
horizon - stride and horizon - 1 tokens back. This is truncated backpropagation through time with its two
lengths apart (Williams and Peng 1990: BPTT(h; h')), written from that description.

What it takes. The window's tokens are kept in a ring of `horizon` places, the newest written over the oldest,
and the backward pass goes round the ring from the newest place; there is one recording of the change for each
place the ring can start at (horizon / stride of them). The older tokens of the window were taken in before the
last changes of the weights, and what they left behind is used as it stands (not worked out again): the gradient
through them is that of slightly older weights. The pass back costs horizon / stride times the parent's.

With `stride` equal to `horizon` (or 0) this is the parent, to the bit.
"""
import heapq
import math
from functools import partial
from typing import Any, Callable, Optional
import torch
from torch import Tensor

NORM_EPS: float = 1e-5                                                     # added to a part's variance before the root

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



class Algorithm:
    """cells: the LSTM cells of a layer. layers: how many. horizon: the tokens of a window, which is how far back
    the gradient reaches. stride: tokens per change of the weights (0: horizon; it must divide horizon). lr, beta2,
    eps: Adam's, without a first moment (opt and beta1 are taken so that the parent's configs can be given as
    they are; anything but adam and 0 is refused). vocabulary, grow, merges, longest, exclude, share: the tokens
    (class Tokens). rate: the bytes a token is taken to have, for cost(). graph: on a GPU, record the work and
    play it back. fast_lr: the fast part's rate at the start (0: no fast part). fast_decay: the fraction of the
    fast part lost at a change. meta: the step of the log of the fast rate (0: the rate stays at fast_lr). clip:
    the longest a window's gradient may be, in multiples of the running root mean square of its length (0: any).
    decay: at a change every weight is multiplied by 1 - lr * decay before its step (0: not shrunk).
    settle: the changes after which the rate is lr / sqrt(2) (0: the rate stays at lr). floor: the least the rate
    falls to, as a fraction of lr. norm: what goes into each of a layer's four parts is brought to mean 0 and
    variance 1 over the cells, then given a gain and the bias. counts: the orders counted (0: none), in
    count_rows places of count_slots tokens each for every order over 1."""
    def __init__(self, device: str, *, cells: int = 90, layers: int = 3, horizon: int = 10, lr: float = 1e-3,
                 opt: str = 'adam', beta1: float = 0.0, beta2: float = 0.9999, eps: float = 1e-8,
                 vocabulary: int = 256, grow: int = 256, merges: int = 4, longest: int = 16, rate: float = 1.0,
                 exclude: bool = False, share: bool = False, graph: bool = True,
                 fast_lr: float = 0.0, fast_decay: float = 0.0, meta: float = 0.0, clip: float = 0.0,
                 stride: int = 0, decay: float = 0.0, settle: float = 0.0, floor: float = 0.0,
                 norm: bool = False, counts: int = 0, count_rows: int = 1 << 20, count_slots: int = 8) -> None:
        if counts and stride not in (0, horizon):
            raise ValueError('counts are written for stride equal to horizon')
        if counts and vocabulary == BYTES:
            raise ValueError('counts are of tokens: they need a vocabulary')
        if opt != 'adam' or beta1:
            raise ValueError(f'only opt adam with beta1 0 is recorded, not {opt!r} with beta1 {beta1}')
        if norm and decay:
            raise ValueError('decay would shrink the gains of norm: give one or the other')
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be at least {BYTES}, not {vocabulary}')
        if stride < 0 or horizon % (stride or horizon):
            raise ValueError(f'stride must divide horizon {horizon}, not {stride}')
        n, L, K = cells, layers, horizon
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.n, self.L, self.K, self.lr, self.beta2, self.eps = n, L, K, lr, beta2, eps
        self.fast_lr, self.fast_decay, self.meta, self.clip = fast_lr, fast_decay, meta, clip
        self.stride: int = stride or horizon
        self.keep: float = 1.0 - lr * decay                                # what a change leaves of a weight
        self.settle, self.floor = settle, floor
        self.norm = norm

        def start(rows: int, cols: int, spread: float) -> Tensor:
            return ((torch.rand(rows, cols) * 2 - 1) * spread).to(device)
        spread = 0.2                                                       # lstm-compress's, for the table and the scores
        # Per layer: table (V, 4n), the row a token adds to the four parts of every cell (forget, in, out, new);
        # W (n or 2n, 4n), from its own outputs a token ago and then from the layer under it; bias (4n), forget 1.
        self.table: list[Tensor] = [start(V, 4 * n, spread) for _ in range(L)]
        self.W: list[Tensor] = [start(2 * n if layer else n, 4 * n, math.sqrt(3.0 / (2 * n if layer else n)))
                                for layer in range(L)]
        self.bias: list[Tensor] = [torch.zeros(4 * n, device=device) for _ in range(L)]
        for b in self.bias:
            b[:n] = 1.0
        self.out: Tensor = start(L * n, V, spread)
        self.out_bias: Tensor = torch.zeros(V, device=device)
        # With norm, a layer's gains (4n): what multiplies each cell's four parts after they are normalized.
        self.gain: list[Tensor] = [torch.ones(4 * n, device=device) for _ in range(L)] if norm else []
        self.weights: list[Tensor] = [*self.table, *self.W, *self.bias, *self.gain, self.out, self.out_bias]
        self.v: list[Tensor] = [torch.zeros_like(p) for p in self.weights]  # the gradients' mean squares
        self.updates: int = 0
        # The fast parts. With them `table` holds the slow part alone and `tfast` each row's fast part as it stood
        # at the row's last step; the other weights hold the sum, and `fast` their fast parts.
        self.tfast: list[Tensor] = [torch.zeros_like(p) for p in self.table] if fast_lr else []
        self.fast: list[Tensor] = [torch.zeros_like(p) for p in self.weights[L:]] if fast_lr else []
        self.lograte: Tensor = torch.full((), math.log(fast_lr) if fast_lr else 0.0, dtype=torch.double,
                                          device=device)
        self.metasq: Tensor = torch.zeros((), dtype=torch.double, device=device)   # mean square of its derivative
        self.length: Tensor = torch.zeros((), dtype=torch.double, device=device)   # mean squared length of the gradient
        # A table row's last change, and the count of changes, the step's size and the mean square's correction
        # as tensors, filled before a change.
        self.stamp: list[Tensor] = [torch.zeros(V, dtype=torch.double, device=device) for _ in range(L)]
        self.now: Tensor = torch.zeros((), dtype=torch.double, device=device)
        self.size: Tensor = torch.zeros((), device=device)
        self.lrnow: Tensor = torch.full((), lr, dtype=torch.double, device=device)   # the rate at this change
        self.fix: Tensor = torch.ones((), device=device)
        self.sums: Tensor = torch.zeros(V, 4 * n, device=device)           # where equal rows' gradients are added up
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        # The state, and what the window's tokens left behind for the backward pass, one row a token: a ring.
        self.h: Tensor = torch.zeros(L, n, device=device)
        self.c: Tensor = torch.zeros(L, n, device=device)
        self.at: int = 0                                                   # the ring's place the next token goes to
        self.bytes: Tensor = torch.zeros(K, dtype=torch.long, device=device)    # the token each step read
        self.X: list[Tensor] = [torch.zeros(K, 2 * n if layer else n, device=device) for layer in range(L)]
        self.S: Tensor = torch.zeros(L, K, 4 * n, device=device)           # the four parts, squashed
        # With norm: the four parts normalized (before the gain), and one over each part's spread.
        self.Y: Tensor = torch.zeros(L, K, 4 * n, device=device) if norm else torch.zeros(0, device=device)
        self.R: Tensor = torch.zeros(L, K, 4, device=device) if norm else torch.zeros(0, device=device)
        self.Cp: Tensor = torch.zeros(L, K, n, device=device)              # the cell states before the step
        self.TC: Tensor = torch.zeros(L, K, n, device=device)              # tanh of the cell states after it
        self.H: Tensor = torch.zeros(K, L * n, device=device)              # the outputs the scores were read from
        self.D: Tensor = torch.zeros(K, V, device=device)                  # probabilities given, less what came
        # For a ring whose oldest place is phase * stride: the `stride` newest places, whose losses the change is by.
        self.newest: Tensor = torch.tensor([[(phase * self.stride - back) % K for back in range(self.stride, 0, -1)]
                                            for phase in range(K // self.stride)], dtype=torch.long, device=device)
        # What the recorded work reads and writes, at fixed places: the token, the scores, the tokens left out.
        self.token: Tensor = torch.full((1,), START, dtype=torch.long, device=device)
        self.logits: Tensor = torch.zeros(V, device=device)
        self.off: Tensor = ~self.tokens.stands
        # The experts: what they are trusted and their concentrations, the mean squares of the gradients of both,
        # and what each place of the window read (order 1's row; the other orders' tokens and counts; the bins).
        self.orders: int = counts
        more = max(counts - 1, 0)
        self.memory: Optional[Counts] = Counts(V, counts, count_rows, count_slots) if counts else None
        self.trust: Tensor = torch.zeros(counts, BINS, device=device)
        self.loga: Tensor = torch.zeros(counts, device=device)
        self.trust_v: Tensor = torch.zeros_like(self.trust)
        self.loga_v: Tensor = torch.zeros_like(self.loga)
        # A place's reading in one row: order 1's row (V), the tokens and the counts (more * slots each), the bins.
        self.seen: Tensor = torch.zeros(K if counts else 0, V + 2 * more * count_slots + counts, device=device)
        self.trust_c: Tensor = torch.zeros(counts, BINS)                   # trust and a on the CPU, for the scores;
        self.a_c: Tensor = torch.ones(counts)                              # as they were at the last change
        self.rank: Tensor = torch.arange(counts)
        self.pulls: list[Any] = []                                         # the recordings, a place each
        self.forwards: list[Any] = []
        self.changed: list[Any] = []                                       # one for each place the ring can start at
        if graph and torch.device(device).type == 'cuda':
            # Each is run first (its setting up is not recorded) and then recorded. The step's size is 0, so the
            # weights stay as they are (and the fast parts 0, and their rate where it starts); what the trial runs
            # did to the rest is put back to where it began.
            for place in range(K):
                self.pulls.append(self.record(partial(self.pull, place)))
                self.forwards.append(self.record(partial(self.forward, place)))
            for phase in range(K // self.stride):
                self.changed.append(self.record(partial(self.change, phase)))
            for held in (self.h, self.c, self.bytes, *self.X, self.S, self.Y, self.R, self.Cp, self.TC, self.H,
                         self.D, self.logits,
                         *self.v, *self.stamp, self.sums, self.metasq, self.length):
                held.zero_()
        self.run(self.forwards, self.forward, 0)
        self.experts(0)

    @staticmethod
    def record(work: Callable[[], None]) -> Any:
        """`work` run three times, then recorded."""
        for _ in range(3):
            work()
        recorded = torch.cuda.CUDAGraph()
        with torch.cuda.graph(recorded):
            work()
        return recorded

    @staticmethod
    def run(recorded: list[Any], work: Callable[[int], None], place: int) -> None:
        if recorded:
            recorded[place].replay()
        else:
            work(place)

    def pull(self, t: int) -> None:
        """The probabilities given for the token now in `token`, less that token, into place t."""
        d = torch.softmax(self.logits.masked_fill(self.off, -math.inf), 0)
        d[self.token] -= 1.0
        self.D[t] = d

    def forward(self, t: int) -> None:
        """Take the token in `token` into the state, into place t, and work out the scores for the next one."""
        n = self.n
        self.bytes[t] = self.token[0]
        for layer in range(self.L):
            x = self.X[layer][t]
            x[:n] = self.h[layer]
            if layer:
                x[n:] = self.h[layer - 1]                                  # already moved on to this token
            row = self.table[layer].index_select(0, self.token)[0]
            if self.fast_lr:                                               # its fast part, less what it has lost since
                since = self.now - self.stamp[layer].index_select(0, self.token)
                row = row + self.tfast[layer].index_select(0, self.token)[0] * torch.pow(1 - self.fast_decay,
                                                                                         since).float()
            if self.norm:                                                  # each of the four parts over its n cells
                parts = (x @ self.W[layer] + row).view(4, n)
                parts = parts - parts.mean(1, keepdim=True)
                under = torch.rsqrt(parts.pow(2).mean(1, keepdim=True) + NORM_EPS)
                y = (parts * under).reshape(-1)
                self.Y[layer, t] = y
                self.R[layer, t] = under[:, 0]
                pre = torch.addcmul(self.bias[layer], self.gain[layer], y)
            else:
                pre = x @ self.W[layer] + row + self.bias[layer]
            s = self.S[layer, t]
            s[:3 * n] = torch.sigmoid(pre[:3 * n])
            s[3 * n:] = torch.tanh(pre[3 * n:])
            self.Cp[layer, t] = self.c[layer]
            c = torch.addcmul(s[:n] * self.c[layer], s[n:2 * n], s[3 * n:])
            self.c[layer] = c
            tc = torch.tanh(c)
            self.TC[layer, t] = tc
            self.h[layer] = s[2 * n:3 * n] * tc
        self.H[t] = self.h.reshape(-1)
        self.logits.copy_(torch.addmv(self.out_bias, self.out.t(), self.H[t]))

    def experts(self, t: int) -> None:
        """The counts' scores for the next token added to the net's, and what was read kept in place t."""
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
        self.seen[t] = sent[len(row):]

    def trusted(self, rate: float, fix: float) -> None:
        """One step of the experts' trust and log a on the window held: the gradient of its summed loss, which is
        what the experts said weighed by the probabilities given less what came (D), and Adam's step."""
        K, more = self.K, self.orders - 1
        slots = self.memory.slots if self.memory is not None else 0
        held = more * slots
        seen_first, flat, kept, bins = self.seen.split([self.seen.shape[1] - 2 * held - self.orders, held, held,
                                                        self.orders], 1)
        seen_tokens, seen_counts, seen_bins = flat.long(), kept.reshape(K, more, slots), bins.long()
        a = self.loga.exp()
        first = torch.log1p(seen_first / a[0])
        said = [(self.D * first).sum(1, keepdim=True)]                     # (K, 1)
        lean = [(self.D * (1 - torch.exp(-first))).sum(1, keepdim=True)]   # c / (c + a) = 1 - 1 / (1 + c / a)
        if self.orders > 1:
            d = self.D.gather(1, seen_tokens).reshape(seen_counts.shape)
            d = d * (seen_counts > 0)
            said.append((d * torch.log1p(seen_counts / a[1:, None])).sum(2))
            lean.append((d * seen_counts / (seen_counts + a[1:, None])).sum(2))
        told, leant = torch.cat(said, 1), torch.cat(lean, 1)               # (K, orders)
        order = torch.arange(self.orders, device=told.device).expand(K, -1)
        trust = self.trust[order, seen_bins]
        grads = [torch.zeros_like(self.trust).index_put_((order.reshape(-1), seen_bins.reshape(-1)),
                                                         told.reshape(-1), accumulate=True),
                 -(trust * leant).sum(0)]
        for p, g, v in zip((self.trust, self.loga), grads, (self.trust_v, self.loga_v)):
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            p.addcdiv_(g, v.sqrt() + self.eps * fix, value=-rate * fix)
        self.mirror()

    def mirror(self) -> None:
        """Trust and a as they are now, to the CPU, where the scores are put together."""
        self.trust_c, self.a_c = self.trust.cpu().clone(), self.loga.exp().cpu()

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        self.token.copy_(byte)
        self.run(self.pulls, self.pull, self.at)
        self.at = (self.at + 1) % self.K
        if self.at % self.stride == 0:                                     # `stride` new tokens: the place the next
            self.update(self.at // self.stride)                            # one goes to holds the window's oldest
        value = int(byte)
        if self.memory is not None:
            self.memory.add(value)
        made, rule = self.tokens.see(value)
        for new, _, first, second, down in made:                           # a new token starts where its halves were
            for layer, table in enumerate(self.table):
                table[new] = table[second]
                if self.fast_lr:
                    self.tfast[layer][new] = self.tfast[layer][second]
                    self.stamp[layer][new] = self.stamp[layer][second]
            self.out[:, new] = self.out[:, first]
            self.out_bias[new] = self.out_bias[first] - down
        self.run(self.forwards, self.forward, self.at)
        self.experts(self.at)
        if rule:
            self.off.copy_(~self.tokens.stands | self.tokens.lower(self.logits, value))
        else:
            self.off.copy_(~self.tokens.stands)
        return [(new, whole) for new, whole, _, _, _ in made] or None

    def update(self, phase: int) -> None:
        """One change of the weights on the window held, whose oldest place is phase * stride."""
        self.updates += 1
        fix = math.sqrt(1 - self.beta2 ** self.updates)
        self.fix.fill_(fix)
        rate = self.lr
        if self.settle:
            rate = max(self.lr / math.sqrt(1 + (self.updates - 1) / self.settle), self.lr * self.floor)
        self.lrnow.fill_(rate)
        self.size.fill_(rate * fix)
        self.now.fill_(self.updates)
        self.run(self.changed, self.change, phase)
        if self.orders:                                                    # D is as the window left it
            self.trusted(rate, fix)

    def summed(self, rows: Tensor, each: Tensor) -> Tensor:
        """(K, 4n): for each of `rows`, the sum of `each` over the places with the same row."""
        self.sums.index_copy_(0, rows, torch.zeros_like(each))
        self.sums.index_add_(0, rows, each)
        return self.sums.index_select(0, rows)

    def change(self, phase: int) -> None:
        """The gradient of the summed loss of the `stride` newest tokens, carried back through the window, and one
        step on it. The window's places in the order the tokens came start at phase * stride."""
        n, L, K = self.n, self.L, self.K
        order = [(phase * self.stride + i) % K for i in range(K)]
        if self.stride == K:
            D, H = self.D, self.H
            DH = D @ self.out.t()                                          # (K, L n): the loss's pull on each output
        else:                                                              # the newest tokens' losses alone
            D, H = self.D.index_select(0, self.newest[phase]), self.H.index_select(0, self.newest[phase])
            DH = torch.zeros(K, L * n, device=D.device).index_copy_(0, self.newest[phase], D @ self.out.t())
        SD = self.S * (1 - self.S)                                         # the slopes of the squashings
        SD[:, :, 3 * n:] = 1 - self.S[:, :, 3 * n:] ** 2
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts before squashing
        # With norm DP holds the pull on the parts before they are normalized (what W and the table see) and DB
        # the pull after the gain and bias (what the gains and biases see); without, they are one.
        DB = torch.zeros(L, K, 4 * n, device=DH.device) if self.norm else DP
        dh_later = [torch.zeros(n, device=DH.device) for _ in range(L)]    # from the token after, through W
        dc_later = [torch.zeros(n, device=DH.device) for _ in range(L)]    # from the token after, through the cell
        for t in reversed(order):
            above: Optional[Tensor] = None                                 # from the layer over it, at this token
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer]
                if above is not None:
                    dh = dh + above
                tc = self.TC[layer, t]
                dc = torch.addcmul(dc_later[layer], dh * s[2 * n:3 * n], 1 - tc * tc)
                dp = torch.cat([dc * self.Cp[layer, t], dc * s[3 * n:], dh * tc, dc * s[n:2 * n]]) * SD[layer, t]
                if self.norm:                                              # back through the gain and the normalizing
                    DB[layer, t] = dp
                    y = self.Y[layer, t].view(4, n)
                    pull = (dp * self.gain[layer]).view(4, n)
                    pull = pull - pull.mean(1, keepdim=True) - y * (pull * y).mean(1, keepdim=True)
                    dp = (pull * self.R[layer, t][:, None]).reshape(-1)
                DP[layer, t] = dp
                dc_later[layer] = dc * s[:n]
                back = self.W[layer] @ dp
                dh_later[layer] = back[:n]
                above = back[n:] if layer else None
        rows = self.bytes
        low = self.eps * self.fix
        tabled = [self.summed(rows, DP[layer]) for layer in range(L)]      # the table's gradient, on the rows read
        grads = [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DB[layer].sum(0) for layer in range(L)]
        if self.norm:
            grads += [(DB[layer] * self.Y[layer]).sum(0) for layer in range(L)]
        grads += [H.t() @ D, D.sum(0)]
        if self.clip:                                                      # no longer than clip times the usual
            # Its squared length: DP . tabled counts each row read once.
            square = torch.stack([(DP[layer] * tabled[layer]).sum() for layer in range(L)]
                                 + [(g * g).sum() for g in grads]).sum().double()
            most = self.clip ** 2 * self.length / self.fix.double() ** 2
            over = (self.length > 0) & (square > most)
            kept = torch.where(over, most / square.clamp_min(1e-300), torch.ones_like(square))   # of the squared length
            self.length.mul_(self.beta2).add_((1 - self.beta2) * square * kept)
            scale = kept.sqrt().float()
            DP = DP * scale
            tabled = [g * scale for g in tabled]
            grads = [g * scale for g in grads]
        held: list[Tensor] = []                                            # the rows' fast parts as the window read
        ratio: Optional[Tensor] = None                                     # the fast rate over the slow
        if self.fast_lr:
            for layer in range(L):
                since = self.now - 1 - self.stamp[layer].index_select(0, rows)
                held.append(self.tfast[layer].index_select(0, rows)
                            * torch.pow(1 - self.fast_decay, since).float()[:, None])
            if self.meta:                                                  # the loss by the log of the rate: g . fast
                z = torch.stack([(DP[layer] * held[layer]).sum() for layer in range(L)]
                                + [(g * f).sum() for g, f in zip(grads, self.fast)]).sum().double()
                self.metasq.mul_(self.beta2).addcmul_(z, z, value=1 - self.beta2)
                self.lograte.sub_(self.meta * z / (self.metasq.sqrt() / self.fix + 1e-30))
            ratio = (self.lograte.exp() / self.lrnow).float()
        for layer in range(L):                                             # the table: the rows read
            g = tabled[layer]
            v, stamp = self.v[layer], self.stamp[layer]
            since = self.now - stamp.index_select(0, rows)                 # the changes a row has missed
            faded = v.index_select(0, rows) * torch.pow(self.beta2, since).float()[:, None]
            faded = faded.addcmul(g, g, value=1 - self.beta2)
            step = self.size * (g / (faded.sqrt() + low))
            moved = self.table[layer].index_select(0, rows)
            if self.keep != 1.0:                                           # shrunk for every change since it was read
                moved = moved * torch.pow(self.keep, since).float()[:, None]
            moved = moved - step
            if ratio is not None:
                self.tfast[layer].index_copy_(0, rows, (1 - self.fast_decay) * held[layer] - ratio * step)
            v.index_copy_(0, rows, faded)
            stamp.index_copy_(0, rows, self.now.expand(K))
            self.table[layer].index_copy_(0, rows, moved)
        for i, (p, g, v) in enumerate(zip(self.weights[L:], grads, self.v[L:])):
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            step = self.size * (g / (v.sqrt() + low))
            if self.keep != 1.0:
                p.mul_(self.keep)
            if ratio is None:
                p.sub_(step)
            else:
                f = self.fast[i]
                p.sub_(f, alpha=self.fast_decay)
                f.mul_(1 - self.fast_decay).sub_(ratio * step)
                p.sub_((1 + ratio) * step)

    def cost(self) -> dict[str, float]:
        """Per byte, a token taken to be `rate` bytes, as the parent counts it, with the pass back and W's gradient
        horizon / stride times each token. Per token: products of matrices, at 2 a multiplication and addition: a
        layer's inputs with W going forward once, W with the pull on its parts going back and the product for W's
        gradient horizon / stride times each; three for the scores' weights, L n by V (forward, the pull on the
        outputs, the gradient: the losses are the newest tokens' alone, so once each). Then about 30 operations a
        cell and layer on the gates going forward and 30 going back, 4 V on the scores (2 V more with `exclude`),
        and the step at 7 operations a weight once in `stride` tokens, of the table the `horizon` rows read alone.
        The fast part: 6 more a weight stepped, 2 more for the rate when it is learned, and 3 a cell's part and
        layer each token going forward. The clipping: 3 more a weight stepped."""
        n, L, V = self.n, self.L, self.vocabulary
        over = self.K / self.stride
        products = 2 * 4 * n * n * (2 * L - 1) * (1 + 2 * over) + 3 * 2 * L * n * V
        table = sum(p.numel() for p in self.table)
        stepped = sum(p.numel() for p in self.weights) - table + self.K * 4 * n * L
        step = 7 * stepped
        token = products + (30 + 30 * over) * n * L + 4 * V + (2 * V if self.tokens.exclude else 0)
        if self.fast_lr:
            step += (8 if self.meta else 6) * stepped
            token += 3 * 4 * n * L
        if self.clip:
            step += 3 * stepped
        if self.keep != 1.0:                                               # one multiplication more a weight stepped
            step += stepped
        if self.norm:                                                      # about 6 operations a cell's part forward
            token += (6 + 8 * over) * 4 * n * L                            # and 8 back, and 2 for the gains' gradient
        if self.memory is not None:                                        # a row of V read and scored, and its part
            token += 8 * V + 30 * (self.orders - 1) * self.memory.slots    # of the gradient; the other orders the same
        return dict(flops_per_byte=(token + step / self.stride) / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, v=self.v, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Y=self.Y, R=self.R, Cp=self.Cp, TC=self.TC, H=self.H,
                    D=self.D, logits=self.logits, off=self.off, stamp=self.stamp, tfast=self.tfast, fast=self.fast,
                    lograte=self.lograte, metasq=self.metasq, length=self.length,
                    trust=self.trust, loga=self.loga, trust_v=self.trust_v, loga_v=self.loga_v,
                    seen=self.seen, memory=self.memory.state_dict() if self.memory is not None else None,
                    tokens=self.tokens.state_dict())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'v', 'X', 'stamp', 'tfast', 'fast'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)                                         # in place: the recordings hold them
        for name in ('h', 'c', 'bytes', 'S', 'Y', 'R', 'Cp', 'TC', 'H', 'D', 'logits', 'off', 'lograte', 'metasq',
                     'length', 'trust', 'loga', 'trust_v', 'loga_v', 'seen'):
            getattr(self, name).copy_(state[name])
        self.mirror()
        if self.memory is not None:
            self.memory.load_state_dict(state['memory'])
        self.updates, self.at = state['updates'], state['at']
        self.now.fill_(self.updates)                                       # the forward pass reads it
        self.tokens.load_state_dict(state['tokens'])
