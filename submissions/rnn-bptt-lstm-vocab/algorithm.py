"""rnn-bptt-lstm, the LSTM stack trained by exact backpropagation through short windows, on the tokens of rnn-eprop-vocab-cut.

With `vocabulary: 256` no token is made and this is the byte net below, to the bit. With more, the stream comes as
tokens (class Tokens: the same text as in the other submissions of the comparison), and:

a new token ab starts where its halves were: the row it adds to the cells is b's (what it leaves behind is what b
left), its scores are a's, lowered by log(count(a) / count(ab)) with `share`;
with `exclude`, the scores of tokens that cannot come next under longest match are left a millionth of the probability
between them in what is given out (class Tokens), and none in what is learned from, so no gradient reaches them;
the table has a row a token, of which a window reads `horizon` at most, so its step is taken on those rows alone.
With Adam and no first moment that is the same step: a row not read has no gradient and does not move, and its
mean square only fades, which is made up for when the row is next read (by beta2 to the power of the changes
since). The scores' weights are stepped whole.

`rate`: the bytes a token is taken to have, for cost().

The rest of this text is the byte net's.

A stack of LSTM layers on bytes, trained by exact backpropagation through short windows that do not overlap.

The net. `layers` layers of `cells` LSTM cells. A layer reads the byte that came last (a row of a table: the byte as
a one-hot input), its own outputs a byte ago, and, above the first layer, the outputs of the layer under it at this
byte. The 256 scores are read linearly from the outputs of all the layers.

The rule. Every `horizon` bytes the weights change once, by the exact gradient of the loss summed over those bytes,
carried back through the states to the byte the last change was made at and no further (the state there is taken as
given). Between changes the weights stand still, so the states and scores worked out as the bytes came are the ones
the gradient is taken at: nothing is worked out twice, and a byte costs one pass forward and one back whatever the
horizon. The backward pass is written out by hand, so what it costs can be counted.

The step. `opt: sgd`: the gradient times `lr`. `opt: adam`: Adam with its bias corrections (`beta1` 0: no first
moment, the gradient divided by the root of its mean square over about 1 / (1 - beta2) changes). No schedule, no
clipping, no weight decay: the rate is constant, so nothing depends on how long the stream is.

The net, the windows and the starting values of the table and the scores are those of lstm-compress v3 (Knoll),
read from its source; it steps by plain gradient descent at 0.05 and moves the scores' weights after every byte.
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


class Algorithm:
    def __init__(self, device: str, *, cells: int = 90, layers: int = 3, horizon: int = 10, lr: float = 1e-3,
                 opt: str = 'adam', beta1: float = 0.0, beta2: float = 0.9999, eps: float = 1e-8,
                 vocabulary: int = 256, grow: int = 256, merges: int = 4,
                 longest: int = 16, rate: float = 1.0, exclude: bool = False, share: bool = False) -> None:
        if opt not in ('sgd', 'adam'):
            raise ValueError(f'opt must be sgd or adam, not {opt!r}')
        if vocabulary < BYTES:
            raise ValueError(f'vocabulary must be at least {BYTES}, not {vocabulary}')
        if vocabulary > BYTES and opt == 'adam' and beta1:
            raise ValueError('with tokens the table is stepped a row at a time, which Adam with a first moment is not')
        n, L, K = cells, layers, horizon
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.lazy: bool = vocabulary > BYTES                               # the table stepped on the rows read alone
        self.n, self.L, self.K, self.lr, self.opt, self.beta1, self.beta2, self.eps = n, L, K, lr, opt, beta1, beta2, eps

        def start(rows: int, cols: int, spread: float) -> Tensor:
            return ((torch.rand(rows, cols) * 2 - 1) * spread).to(device)
        spread = 0.2                                                       # lstm-compress's, for the table and the scores
        # Per layer: table (256, 4n), the row a byte adds to the four parts of every cell (forget, in, out, new);
        # W (n or 2n, 4n), from its own outputs a byte ago and then from the layer under it, started uniform with
        # variance 1 / rows, so that what a cell is given does not grow with the width; bias (4n), forget at 1.
        self.table = [start(V, 4 * n, spread) for _ in range(L)]
        self.W = [start(2 * n if layer else n, 4 * n, math.sqrt(3.0 / (2 * n if layer else n)))
                  for layer in range(L)]
        self.bias = [torch.zeros(4 * n, device=device) for _ in range(L)]
        for b in self.bias:
            b[:n] = 1.0
        self.out = start(L * n, V, spread)
        self.out_bias = torch.zeros(V, device=device)
        self.weights = [*self.table, *self.W, *self.bias, self.out, self.out_bias]
        self.m = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' and beta1 else []
        self.v = [torch.zeros_like(p) for p in self.weights] if opt == 'adam' else []
        self.updates = 0
        self.stamp = [torch.zeros(V, dtype=torch.long, device=device) for _ in range(L)]   # a row's last change
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        # The state, and what the window's bytes left behind for the backward pass, one row a byte.
        self.h = torch.zeros(L, n, device=device)
        self.c = torch.zeros(L, n, device=device)
        self.at = 0                                                        # bytes of the window whose scores are out
        self.bytes = torch.zeros(K, dtype=torch.long, device=device)       # the byte each step read
        self.X = [torch.zeros(K, 2 * n if layer else n, device=device) for layer in range(L)]   # what W was given
        self.S = torch.zeros(L, K, 4 * n, device=device)                   # the four parts, squashed
        self.Cp = torch.zeros(L, K, n, device=device)                      # the cell states before the step
        self.TC = torch.zeros(L, K, n, device=device)                      # tanh of the cell states after it
        self.H = torch.zeros(K, L * n, device=device)                      # the outputs the scores were read from
        self.D = torch.zeros(K, V, device=device)                     # probabilities given, less the byte that came
        self.logits = torch.zeros(V, device=device)
        self.cannot: Optional[Tensor] = None                               # the tokens excluded from the scores now out
        self.step(torch.zeros((), dtype=torch.long, device=device))

    def step(self, byte: Tensor) -> None:
        """Take `byte` into the state and work out the scores for the next one."""
        n, t = self.n, self.at
        self.bytes[t] = byte
        for layer in range(self.L):
            x = self.X[layer][t]
            x[:n] = self.h[layer]
            if layer:
                x[n:] = self.h[layer - 1]                                  # already moved on to this byte
            pre = x @ self.W[layer]
            pre += self.table[layer][byte]
            pre += self.bias[layer]
            s = self.S[layer, t]
            torch.sigmoid(pre[:3 * n], out=s[:3 * n])
            torch.tanh(pre[3 * n:], out=s[3 * n:])
            self.Cp[layer, t] = self.c[layer]
            c = torch.addcmul(s[:n] * self.c[layer], s[n:2 * n], s[3 * n:])
            self.c[layer] = c
            tc = torch.tanh(c, out=self.TC[layer, t])
            self.h[layer] = s[2 * n:3 * n] * tc
        hidden = self.H[t]
        hidden.copy_(self.h.reshape(-1))
        self.logits = torch.addmv(self.out_bias, self.out.t(), hidden)

    def predict(self) -> Tensor:
        return self.logits

    def learn(self, byte: Tensor) -> Optional[list[tuple[int, Optional[bytes]]]]:
        d = self.D[self.at]
        off = ~self.tokens.stands if self.cannot is None else ~self.tokens.stands | self.cannot
        torch.softmax(self.logits.masked_fill(off, -math.inf), 0, out=d)
        d[byte] -= 1.0
        self.at += 1
        if self.at == self.K:
            self.change()
            self.at = 0
        if self.vocabulary == BYTES:
            self.step(byte)
            return None
        value = int(byte)
        made, rule = self.tokens.see(value)
        for new, _, first, second, down in made:                           # a new token starts where its halves were
            for table in self.table:
                table[new] = table[second]
            self.out[:, new] = self.out[:, first]
            self.out_bias[new] = self.out_bias[first] - down
        self.step(byte)
        self.cannot = self.tokens.lower(self.logits, value).clone() if rule else None
        return [(new, whole) for new, whole, _, _, _ in made] or None

    def change(self) -> None:
        """The exact gradient of the window's summed loss, and one step on it."""
        n, L, K = self.n, self.L, self.K
        DH = self.D @ self.out.t()                                         # (K, L n): the loss's pull on each output
        SD = self.S * (1 - self.S)                                         # the slopes of the squashings
        SD[:, :, 3 * n:] = 1 - self.S[:, :, 3 * n:] ** 2
        DP = torch.zeros(L, K, 4 * n, device=DH.device)                    # the pull on the four parts before squashing
        dh_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through W
        dc_later = torch.zeros(L, n, device=DH.device)                     # from the byte after, through the cell
        for t in range(K - 1, -1, -1):
            above = None                                                   # from the layer over it, at this byte
            for layer in range(L - 1, -1, -1):
                s = self.S[layer, t]
                dh = DH[t, layer * n:(layer + 1) * n] + dh_later[layer]
                if above is not None:
                    dh += above
                tc = self.TC[layer, t]
                dc = torch.addcmul(dc_later[layer], dh * s[2 * n:3 * n], 1 - tc * tc)
                dp = DP[layer, t]
                torch.mul(dc, self.Cp[layer, t], out=dp[:n])
                torch.mul(dc, s[3 * n:], out=dp[n:2 * n])
                torch.mul(dh, tc, out=dp[2 * n:3 * n])
                torch.mul(dc, s[n:2 * n], out=dp[3 * n:])
                dp *= SD[layer, t]
                dc_later[layer] = dc * s[:n]
                back = self.W[layer] @ dp
                dh_later[layer] = back[:n]
                above = back[n:] if layer else None
        if self.lazy:
            grads = [DP[layer] for layer in range(L)]                      # of the table: a row for each token read
        else:
            grads = [torch.zeros_like(p).index_add_(0, self.bytes, DP[layer]) for layer, p in enumerate(self.table)]
        grads += [self.X[layer].t() @ DP[layer] for layer in range(L)]
        grads += [DP[layer].sum(0) for layer in range(L)]
        grads += [self.H.t() @ self.D, self.D.sum(0)]
        self.updates += 1
        if self.opt == 'sgd':
            for i, (p, g) in enumerate(zip(self.weights, grads)):
                if self.lazy and i < L:
                    p.index_add_(0, self.bytes, g, alpha=-self.lr)
                else:
                    p.add_(g, alpha=-self.lr)
            return
        fix = math.sqrt(1 - self.beta2 ** self.updates)
        rate = self.lr * fix / (1 - self.beta1 ** self.updates) if self.beta1 else self.lr * fix
        for i, (p, g, v) in enumerate(zip(self.weights, grads, self.v)):
            if self.lazy and i < L:                                        # the table: the rows read, each once
                rows, where = torch.unique(self.bytes, return_inverse=True)
                g = torch.zeros(len(rows), g.shape[1], device=g.device).index_add_(0, where, g)
                faded = v[rows] * (self.beta2 ** (self.updates - self.stamp[i][rows]).double()).float()[:, None]
                faded.addcmul_(g, g, value=1 - self.beta2)
                v[rows] = faded
                self.stamp[i][rows] = self.updates
                p[rows] -= rate * g / faded.sqrt().add_(self.eps * fix)
                continue
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            if self.beta1:
                g = self.m[i].lerp_(g, 1 - self.beta1)
            p.addcdiv_(g, v.sqrt().add_(self.eps * fix), value=-rate)

    def cost(self) -> dict[str, float]:
        """Per byte, a token taken to be `rate` bytes. Per token: products of matrices, at 2 a multiplication and
        addition: a layer's inputs with W going forward, W with the pull on its parts going back, and the two for
        W's gradient, so 3 times the forward; the same three for the scores' weights, L n by V. Then about 60
        operations a cell and layer on the gates, 4 V on the scores (2 V more with `exclude`), and the step: about 2
        operations a weight with sgd, 7 with adam (9 with a first moment), once in `horizon` tokens. Of the table,
        with bytes, the whole and the gradient laid out in it; with tokens, the `horizon` rows read alone."""
        n, L, V = self.n, self.L, self.vocabulary
        products = 3 * (2 * 4 * n * n * (2 * L - 1) + 2 * L * n * V)
        each = dict(sgd=2, adam=9 if self.beta1 else 7)[self.opt]
        table = sum(p.numel() for p in self.table)
        step = each * (sum(p.numel() for p in self.weights) - table)
        step += each * self.K * 4 * n * L if self.lazy else each * table + 4 * n * V * L
        token = products + 60 * n * L + 4 * V + (2 * V if self.tokens.exclude else 0) + step / self.K
        return dict(flops_per_byte=token / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(weights=self.weights, m=self.m, v=self.v, updates=self.updates, h=self.h, c=self.c, at=self.at,
                    bytes=self.bytes, X=self.X, S=self.S, Cp=self.Cp, TC=self.TC, H=self.H, D=self.D,
                    logits=self.logits, stamp=self.stamp, tokens=self.tokens.state_dict(),
                    cannot=self.cannot)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ('weights', 'm', 'v', 'X', 'stamp'):
            for mine, theirs in zip(getattr(self, name), state[name], strict=True):
                mine.copy_(theirs)
        for name in ('h', 'c', 'bytes', 'S', 'Cp', 'TC', 'H', 'D'):
            getattr(self, name).copy_(state[name])
        self.logits = state['logits'].to(self.h.device).clone()
        self.updates, self.at = state['updates'], state['at']
        self.tokens.load_state_dict(state['tokens'])
        self.cannot = None if state['cannot'] is None else state['cannot'].to(self.h.device).clone()
