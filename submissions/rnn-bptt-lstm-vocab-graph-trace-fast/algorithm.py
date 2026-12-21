"""`rnn-bptt-lstm-vocab-graph-clip` with credit carried forward in traces: real-time recurrent learning, cut down.

The parent (the LSTM stack on tokens, recorded as CUDA graphs, Adam without a first moment, with the clipping)
carries a loss back through its window of `horizon` tokens and no further. Real-time recurrent learning carries
the other way: beside the state it keeps the derivative of the state by every weight, moved forward with each
token, so a loss can be credited to a weight however long ago the weight acted, with no pass back. Kept whole
that is cells times weights numbers, out of reach. The cut that an LSTM invites is its own first learning rule
(Hochreiter and Schmidhuber 1997; a diagonal approximation of real-time recurrent learning, of the family of
e-prop, Bellec et al. 2020, and SnAp-1, Menick et al. 2021): keep, for each weight into a cell, the derivative
of that one cell's memory by it, carried along the memory's own path alone,

    trace <- forget gate * trace + (what the weight does to the memory now)

one number a weight (for the weights of the forget gate, the input gate and the new value; the output gate's
weights do not reach the memory). A loss's pull on a cell's memory, times the trace, is then the gradient.

Here, on windows. Within a window the traces' sum is a pass back along the memory alone, so the parent's pass
back does that part, and a trace is needed only for what came before the window: the gradient is

    (the window's gradient, as below)  +  trace at the window's start * the window's pull on the memory at its start

and the traces are moved over the window in one product. Two settings:

`recurrent: false`: real-time recurrent learning cut down as above, and nothing else. The pass back within the
window follows the memory only, not the outputs fed back through the recurrent weights; credit reaches back
without limit along the memory and not at all along the recurrent weights. `horizon` is then only how often the
weights change. Between layers the pull goes down at the same token, as in the parent.

`recurrent: true`: the parent's exact gradient within the window (memory and recurrent weights), plus the trace
term for what lies before it: the parent, with credit along the memory beyond the window.

A lower layer is credited for what it did through the layer above only within the window; beyond it only through
its own memory. With traces every row of the table has a gradient at every change, so the table is stepped whole
(the parent's step on the rows read is the same rule where the other rows' gradients are 0). With `trace: false`
(and `recurrent: true`) this is the parent, to the bit.

`rnn-bptt-lstm-vocab-graph-trace-fast`: the above with the fast weights allowed beside the traces (the parent
`-trace` refuses them). The matrices' fast parts are as without traces. The table's: with traces every row is
stepped at every change, so every row's fast part decays and takes its step at every change too, as a matrix's
does, and no row has missed changes when it is read. The learned rate's derivative takes the whole table's
gradient times its fast part, where without traces it takes the rows read.
"""
import heapq
import math
from functools import partial
from typing import Any, Callable, Optional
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


class Algorithm:
    """cells: the LSTM cells of a layer. layers: how many. horizon: tokens per change of the weights, and how far
    back the pass back reaches. lr, beta2, eps: Adam's, without a first moment (opt and beta1 are taken so that
    the parent's configs can be given as they are; anything but adam and 0 is refused). vocabulary, grow, merges,
    longest, exclude, share: the tokens (class Tokens). rate: the bytes a token is taken to have, for cost().
    graph: on a GPU, record the work and play it back. fast_lr, fast_decay, meta: the fast weights (with
    traces too). clip: the longest a window's gradient may be, in multiples of the running root mean square of its
    length (0: any). trace: carry each weight's effect on its cell's memory forward, for credit beyond the window.
    recurrent: within the window, carry a loss back through the recurrent weights too (false: along the memory
    alone, which with trace is real-time recurrent learning cut down to one cell a weight)."""
    def __init__(self, device: str, *, cells: int = 90, layers: int = 3, horizon: int = 10, lr: float = 1e-3,
                 opt: str = 'adam', beta1: float = 0.0, beta2: float = 0.9999, eps: float = 1e-8,
                 vocabulary: int = 256, grow: int = 256, merges: int = 4, longest: int = 16, rate: float = 1.0,
                 exclude: bool = False, share: bool = False, graph: bool = True,
                 fast_lr: float = 0.0, fast_decay: float = 0.0, meta: float = 0.0, clip: float = 0.0,
                 trace: bool = False, recurrent: bool = True) -> None:
        if opt != 'adam' or beta1:
            raise ValueError(f'only opt adam with beta1 0 is recorded, not {opt!r} with beta1 {beta1}')
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be at least {BYTES}, not {vocabulary}')
        n, L, K = cells, layers, horizon
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.n, self.L, self.K, self.lr, self.beta2, self.eps = n, L, K, lr, beta2, eps
        self.fast_lr, self.fast_decay, self.meta, self.clip = fast_lr, fast_decay, meta, clip
        self.trace, self.recurrent = trace, recurrent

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
        self.weights: list[Tensor] = [*self.table, *self.W, *self.bias, self.out, self.out_bias]
        self.v: list[Tensor] = [torch.zeros_like(p) for p in self.weights]  # the gradients' mean squares
        self.updates: int = 0
        # The traces: for each weight into a cell (table, W, bias; the output gate's columns stay 0), the
        # derivative of that cell's memory, as it stood before the window, by the weight.
        self.traces: list[Tensor] = [torch.zeros_like(p) for p in self.weights[:3 * L]] if trace else []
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
        self.fix: Tensor = torch.ones((), device=device)
        self.sums: Tensor = torch.zeros(V, 4 * n, device=device)           # where equal rows' gradients are added up
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        # The state, and what the window's tokens left behind for the backward pass, one row a token.
        self.h: Tensor = torch.zeros(L, n, device=device)
        self.c: Tensor = torch.zeros(L, n, device=device)
        self.at: int = 0                                                   # tokens of the window whose scores are out
        self.bytes: Tensor = torch.zeros(K, dtype=torch.long, device=device)    # the token each step read
        self.X: list[Tensor] = [torch.zeros(K, 2 * n if layer else n, device=device) for layer in range(L)]
        self.S: Tensor = torch.zeros(L, K, 4 * n, device=device)           # the four parts, squashed
        self.Cp: Tensor = torch.zeros(L, K, n, device=device)              # the cell states before the step
        self.TC: Tensor = torch.zeros(L, K, n, device=device)              # tanh of the cell states after it
        self.H: Tensor = torch.zeros(K, L * n, device=device)              # the outputs the scores were read from
        self.D: Tensor = torch.zeros(K, V, device=device)                  # probabilities given, less what came
        # What the recorded work reads and writes, at fixed places: the token, the scores, the tokens left out.
        self.token: Tensor = torch.full((1,), START, dtype=torch.long, device=device)
        self.logits: Tensor = torch.zeros(V, device=device)
        self.off: Tensor = ~self.tokens.stands
        self.pulls: list[Any] = []                                         # the recordings, a place each
        self.forwards: list[Any] = []
        self.changed: Any = None
        if graph and torch.device(device).type == 'cuda':
            # Each is run first (its setting up is not recorded) and then recorded. The step's size is 0, so the
            # weights stay as they are (and the fast parts 0, and their rate where it starts); what the trial runs
            # did to the rest is put back to where it began.
            for place in range(K):
                self.pulls.append(self.record(partial(self.pull, place)))
                self.forwards.append(self.record(partial(self.forward, place)))
            self.changed = self.record(self.change)
            for held in (self.h, self.c, self.bytes, *self.X, self.S, self.Cp, self.TC, self.H, self.D, self.logits,
                         *self.v, *self.stamp, self.sums, self.metasq, self.length, *self.traces):
                held.zero_()
        self.run(self.forwards, self.forward, 0)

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

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        self.token.copy_(byte)
        self.run(self.pulls, self.pull, self.at)
        self.at += 1
        if self.at == self.K:
            self.update()
            self.at = 0
        value = int(byte)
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
        if rule:
            self.off.copy_(~self.tokens.stands | self.tokens.lower(self.logits, value))
        else:
            self.off.copy_(~self.tokens.stands)
        return [(new, whole) for new, whole, _, _, _ in made] or None

    def update(self) -> None:
        """One change of the weights on the window held."""
        self.updates += 1
        fix = math.sqrt(1 - self.beta2 ** self.updates)
        self.fix.fill_(fix)
        self.size.fill_(self.lr * fix)
        self.now.fill_(self.updates)
        if self.changed is None:
            self.change()
        else:
            self.changed.replay()

    def summed(self, rows: Tensor, each: Tensor) -> Tensor:
        """(K, 4n): for each of `rows`, the sum of `each` over the places with the same row."""
        self.sums.index_copy_(0, rows, torch.zeros_like(each))
        self.sums.index_add_(0, rows, each)
        return self.sums.index_select(0, rows)

    def change(self) -> None:
        """The gradient of the window's summed loss (by the settings: exact within the window, or along the
        memory alone; with or without the traces' part for what came before it), and one step on it."""
        n, L, K = self.n, self.L, self.K
        DH = self.D @ self.out.t()                                         # (K, L n): the loss's pull on each output
        SD = self.S * (1 - self.S)                                         # the slopes of the squashings
        SD[:, :, 3 * n:] = 1 - self.S[:, :, 3 * n:] ** 2
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts before squashing
        dh_later = [torch.zeros(n, device=DH.device) for _ in range(L)]    # from the token after, through W
        dc_later = [torch.zeros(n, device=DH.device) for _ in range(L)]    # from the token after, through the cell
        for t in range(K - 1, -1, -1):
            above: Optional[Tensor] = None                                 # from the layer over it, at this token
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer]
                if above is not None:
                    dh = dh + above
                tc = self.TC[layer, t]
                dc = torch.addcmul(dc_later[layer], dh * s[2 * n:3 * n], 1 - tc * tc)
                dp = torch.cat([dc * self.Cp[layer, t], dc * s[3 * n:], dh * tc, dc * s[n:2 * n]]) * SD[layer, t]
                DP[layer, t] = dp
                dc_later[layer] = dc * s[:n]
                back = self.W[layer] @ dp
                if self.recurrent:
                    dh_later[layer] = back[:n]
                above = back[n:] if layer else None
        rows = self.bytes
        low = self.eps * self.fix
        tabled = [self.summed(rows, DP[layer]) for layer in range(L)]      # the table's gradient, on the rows read
        grads = [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DP[layer].sum(0) for layer in range(L)]
        grads += [self.H.t() @ self.D, self.D.sum(0)]
        whole: list[Tensor] = []                                           # with traces: the table's gradient, all rows
        if self.trace:
            none = torch.zeros(n, device=DH.device)
            for layer in range(L):
                # dc_later is now the window's pull on the memory as it stood before the window; a trace times it
                # is the gradient through everything the weight did before the window.
                before = torch.cat([dc_later[layer], dc_later[layer], none, dc_later[layer]])
                eT, eW, eb = self.traces[layer], self.traces[L + layer], self.traces[2 * L + layer]
                whole.append(torch.zeros_like(eT).index_add_(0, rows, DP[layer]).addcmul_(eT, before))
                grads[layer] = grads[layer].addcmul(eW, before)
                grads[L + layer] = grads[L + layer].addcmul(eb, before)
                # The traces moved over the window: what was there, times the forget gates of the window; and what
                # each token of the window did to the memory, times the forget gates after it.
                forget = self.S[layer, :, :n]                              # (K, n)
                since = torch.flip(torch.cumprod(torch.flip(forget, [0]), 0), [0])   # from each token on
                after = torch.cat([since[1:], torch.ones(1, n, device=DH.device)])   # after each token
                kept = torch.cat([since[0], since[0], none, since[0]])
                does = torch.cat([self.Cp[layer], self.S[layer, :, 3 * n:], torch.zeros(K, n, device=DH.device),
                                  self.S[layer, :, n:2 * n]], 1) * SD[layer] * after.repeat(1, 4)
                eT.mul_(kept).index_add_(0, rows, does)
                eW.mul_(kept).add_(self.X[layer].t() @ does)
                eb.mul_(kept).add_(does.sum(0))
        if self.clip:                                                      # no longer than clip times the usual
            # Its squared length: DP . tabled counts each row read once.
            table_squares = ([(g * g).sum() for g in whole] if self.trace
                             else [(DP[layer] * tabled[layer]).sum() for layer in range(L)])
            square = torch.stack(table_squares + [(g * g).sum() for g in grads]).sum().double()
            most = self.clip ** 2 * self.length / self.fix.double() ** 2
            over = (self.length > 0) & (square > most)
            kept2 = torch.where(over, most / square.clamp_min(1e-300), torch.ones_like(square))   # of the square
            self.length.mul_(self.beta2).add_((1 - self.beta2) * square * kept2)
            scale = kept2.sqrt().float()
            DP = DP * scale
            tabled = [g * scale for g in tabled]
            whole = [g * scale for g in whole]
            grads = [g * scale for g in grads]
        held: list[Tensor] = []                                            # the rows' fast parts as the window read
        ratio: Optional[Tensor] = None                                     # the fast rate over the slow
        if self.fast_lr:
            for layer in range(L):
                since = self.now - 1 - self.stamp[layer].index_select(0, rows)
                held.append(self.tfast[layer].index_select(0, rows)
                            * torch.pow(1 - self.fast_decay, since).float()[:, None])
            if self.meta:                                                  # the loss by the log of the rate: g . fast
                table_z = ([(whole[layer] * self.tfast[layer]).sum() for layer in range(L)] if self.trace
                           else [(DP[layer] * held[layer]).sum() for layer in range(L)])
                z = torch.stack(table_z + [(g * f).sum() for g, f in zip(grads, self.fast)]).sum().double()
                self.metasq.mul_(self.beta2).addcmul_(z, z, value=1 - self.beta2)
                self.lograte.sub_(self.meta * z / (self.metasq.sqrt() / self.fix + 1e-30))
            ratio = (self.lograte.exp() / self.lr).float()
        for layer in range(L):                                             # the table
            v = self.v[layer]
            if self.trace:                                                 # all its rows
                g = whole[layer]
                v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
                step = self.size * (g / (v.sqrt() + low))
                if ratio is not None:                                      # every row's fast part, and none behind
                    self.tfast[layer].mul_(1 - self.fast_decay).sub_(ratio * step)
                    self.stamp[layer].copy_(self.now.expand_as(self.stamp[layer]))
                self.table[layer].sub_(step)
                continue
            g = tabled[layer]                                              # the rows read
            stamp = self.stamp[layer]
            since = self.now - stamp.index_select(0, rows)                 # the changes a row has missed
            faded = v.index_select(0, rows) * torch.pow(self.beta2, since).float()[:, None]
            faded = faded.addcmul(g, g, value=1 - self.beta2)
            step = self.size * (g / (faded.sqrt() + low))
            moved = self.table[layer].index_select(0, rows) - step
            if ratio is not None:
                self.tfast[layer].index_copy_(0, rows, (1 - self.fast_decay) * held[layer] - ratio * step)
            v.index_copy_(0, rows, faded)
            stamp.index_copy_(0, rows, self.now.expand(K))
            self.table[layer].index_copy_(0, rows, moved)
        for i, (p, g, v) in enumerate(zip(self.weights[L:], grads, self.v[L:])):
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            step = self.size * (g / (v.sqrt() + low))
            if ratio is None:
                p.sub_(step)
            else:
                f = self.fast[i]
                p.sub_(f, alpha=self.fast_decay)
                f.mul_(1 - self.fast_decay).sub_(ratio * step)
                p.sub_((1 + ratio) * step)

    def cost(self) -> dict[str, float]:
        """Per byte, a token taken to be `rate` bytes, as the parent counts it. Per token: products of matrices, at
        2 a multiplication and addition: a layer's inputs with W going forward, W with the pull on its parts going
        back, and the two for W's gradient, so 3 times the forward; the same three for the scores' weights, L n by
        V. Then about 60 operations a cell and layer on the gates, 4 V on the scores (2 V more with `exclude`), and
        the step at 7 operations a weight once in `horizon` tokens, of the table the `horizon` rows read alone.
        The fast part: 6 more a weight stepped, 2 more for the rate when it is learned, and 3 a cell's part and
        layer each token going forward. The clipping: 3 more a weight stepped. The traces: one more product of a
        layer's inputs with what the tokens did (4 times the forward in all), 4 operations a traced weight once in
        `horizon` tokens (table, W, bias: its part of the gradient and its move), and the whole table stepped."""
        n, L, V = self.n, self.L, self.vocabulary
        products = (4 if self.trace else 3) * 2 * 4 * n * n * (2 * L - 1) + 3 * 2 * L * n * V
        table = sum(p.numel() for p in self.table)
        dense = sum(p.numel() for p in self.weights) - table
        stepped = dense + (table if self.trace else self.K * 4 * n * L)
        step = 7 * stepped
        token = products + 60 * n * L + 4 * V + (2 * V if self.tokens.exclude else 0)
        if self.fast_lr:
            step += (8 if self.meta else 6) * stepped
            token += 3 * 4 * n * L
        if self.clip:
            step += 3 * stepped
        if self.trace:
            step += 4 * sum(p.numel() for p in self.traces)
        return dict(flops_per_byte=(token + step / self.K) / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, v=self.v, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Cp=self.Cp, TC=self.TC, H=self.H, D=self.D,
                    logits=self.logits, off=self.off, stamp=self.stamp, tfast=self.tfast, fast=self.fast,
                    lograte=self.lograte, metasq=self.metasq, length=self.length, traces=self.traces,
                    tokens=self.tokens.state_dict())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'v', 'X', 'stamp', 'tfast', 'fast', 'traces'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)                                         # in place: the recordings hold them
        for name in ('h', 'c', 'bytes', 'S', 'Cp', 'TC', 'H', 'D', 'logits', 'off', 'lograte', 'metasq', 'length'):
            getattr(self, name).copy_(state[name])
        self.updates, self.at = state['updates'], state['at']
        self.now.fill_(self.updates)                                       # the forward pass reads it
        self.tokens.load_state_dict(state['tokens'])
