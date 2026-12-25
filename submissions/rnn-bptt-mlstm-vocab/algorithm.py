"""xLSTM (its mLSTM blocks, as in xLSTM 7B) on the tokens of rnn-eprop-vocab-cut, learned a window at a time.

The net is the reference `xLSTMLarge` (github.com/NX-AI/xlstm, xlstm/xlstm_large/model.py; Beck et al. 2024,
2025): blocks of x + mLSTM(norm(x)) then x + net(norm(x)), with the reference's step for the cell
(mlstm_kernels/torch/recurrent/native_step.py):

    m' = max(logsigmoid(f) + m, i)                 f, i: one number a head, from the input alone, capped at 15
    C' = exp(logsigmoid(f) + m - m') C + exp(i - m') k v^T          a matrix a head: keys by values
    n' = exp(logsigmoid(f) + m - m') n + exp(i - m') k
    h  = (q / sqrt(keys)) C' / (max(|(q / sqrt(keys)) . n'|, exp(-m')) + 1e-6)

h is normalized a head at a time, gated by sigmoid(o) and projected. Nothing of the state feeds the gates: the
recurrence is a number a head times the old state. Its start (gate weights 0, input gate bias -10, forget gate
bias from 3 to 6, the small and the depth-scaled normal elsewhere) is the reference's in Hugging Face transformers
(models/xlstm/modeling_xlstm.py). Not the reference's: the scores have a bias (the tokens' rule needs one).

`input_bias`: the input gate's bias at the start. -10 is xLSTM 7B's, chosen for sequences that begin from an empty
state (m = 0) and last a few thousand tokens. On a stream the state is never emptied: m settles at about the bias,
and h is divided by exp(-m), exp(10) at -10, until the gates have learned their way up. 0 is close to the first
xLSTM's start (a normal of width 0.1 around 0: xlstm/blocks/mlstm/cell.py), where m settles near 0.

Learning: every `horizon` tokens one step of AdamW on the window just read, the exact gradient of its loss by
autograd, the state the window started from taken as given (truncated backpropagation, as in the LSTM line). The
state carried on is the one made as the tokens were predicted. `settle`: lr / sqrt(1 + changes / settle), as in
`rnn-bptt-lstm-vocab-graph-sched`; 0 leaves the rate where it is.

Predicting: one step of the net a token. In a window the steps are not taken one by one: the h of all its tokens
come from one set of products (Block.together: the same numbers as the steps, checked). On a GPU both the step for
a token and the whole change of the weights (the window forward, back, the clipping, AdamW) are recorded once as
CUDA graphs and played back.

The tokens (class Tokens: the same text as in the other submissions of the comparison):

a new token ab starts where its halves were: its row of the table read is b's, its scores (the head's row and bias)
are a's, lowered by log(count(a) / count(ab)) with `share`;
with `exclude`, the scores of tokens that cannot come next under longest match are left a millionth of the probability
between them in what is given out (class Tokens), and none in the loss the weights are changed by. In the loss the
rule is applied wherever it was applied when the token was predicted, by the vocabulary as it now stands, and never
to the token that came (a token made since may exclude what was then free to come).

`rate`: the bytes a token is taken to have, for cost().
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


GATE_CAP: float = 15.0                                                     # the gates' numbers are kept within this
SCORE_CAP: float = 30.0                                                    # and the scores within this
NORM_EPS: float = 1e-6
State = tuple[Tensor, Tensor, Tensor]                                      # C, n, m of one block, or of all, stacked


def cap(x: Tensor, at: float) -> Tensor:
    """x kept within (-at, at), smoothly (the reference's soft_cap)."""
    return at * torch.tanh(x / at)


def rms(x: Tensor) -> Tensor:
    """x over the root of the mean of its squares along the last axis (the reference's RMSNorm, less its weight)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)


class Block(nn.Module):
    """x + mLSTM(norm(x)), then x + net(norm(x)): the reference's mLSTMBlock."""
    def __init__(self, width: int, heads: int, layers: int, input_bias: float) -> None:
        super().__init__()
        keys = width // 2                                                  # qk_dim_factor 0.5; values: width
        if keys % heads or width % heads:
            raise ValueError(f'heads ({heads}) must divide width / 2 ({keys})')
        self.heads: int = heads
        self.scale1, self.scale2 = nn.Parameter(torch.ones(width)), nn.Parameter(torch.ones(width))
        self.q, self.k = nn.Linear(width, keys, bias=False), nn.Linear(width, keys, bias=False)
        self.v, self.o = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.i, self.f = nn.Linear(width, heads), nn.Linear(width, heads)
        self.scale_h = nn.Parameter(torch.ones(width))                     # of the norm of h, a head at a time
        self.out = nn.Linear(width, width, bias=False)
        wide = 64 * math.ceil(width * 2.6667 / 64)                         # ffn_proj_factor, rounded up to 64s
        self.gate, self.up = nn.Linear(width, wide, bias=False), nn.Linear(width, wide, bias=False)
        self.down = nn.Linear(wide, width, bias=False)
        with torch.no_grad():                                              # the start: see the text at the top
            for linear in (self.q, self.k, self.v, self.o, self.gate, self.up):
                linear.weight.normal_(0.0, math.sqrt(2 / (5 * width)))
            self.out.weight.normal_(0.0, 2 / layers / math.sqrt(width))
            self.down.weight.normal_(0.0, 2 / layers / math.sqrt(wide))
            self.i.weight.zero_()
            self.f.weight.zero_()
            self.i.bias.fill_(input_bias)
            self.f.bias.copy_(torch.linspace(3.0, 6.0, heads))

    def forward(self, x: Tensor, state: State, steps: bool = True) -> tuple[Tensor, Optional[State]]:
        """x: (n, width), n tokens in the order they came. state: C (heads, keys / heads, width / heads),
        n (heads, keys / heads), m (heads, 1) before the first of them. Returns what goes up and, with `steps`,
        the state after. Without, the n are worked out at once (the same numbers; see `together`) and no state."""
        n, width = x.shape
        heads = self.heads
        z = rms(x) * self.scale1
        k, v = self.k(z).view(n, heads, -1), self.v(z).view(n, heads, -1)
        q = self.q(z).view(n, heads, -1) * k.shape[-1] ** -0.5
        i = cap(self.i(z), GATE_CAP).view(n, heads, 1)
        f = F.logsigmoid(cap(self.f(z), GATE_CAP)).view(n, heads, 1)
        after: Optional[State] = None
        if steps:
            C, N, M = state
            hs: list[Tensor] = []
            for t in range(n):                                             # the reference's step, a head a row
                m = torch.maximum(f[t] + M, i[t])
                keep, take = torch.exp(f[t] + M - m), torch.exp(i[t] - m)
                C = keep[:, :, None] * C + take[:, :, None] * (k[t][:, :, None] * v[t][:, None, :])
                N = keep * N + take * k[t]
                M = m
                above = (q[t][:, None, :] @ C).squeeze(1)                  # (heads, width / heads)
                below = torch.maximum((q[t] * N).sum(-1, keepdim=True).abs(), torch.exp(-m)) + 1e-6
                hs.append(above / below)
            h, after = torch.stack(hs), (C, N, M)                          # h: (n, heads, width / heads)
        else:
            h = self.together(q, k, v, i, f, state)
        h = h - h.mean(-1, keepdim=True)
        h = h * torch.rsqrt(h.var(-1, keepdim=True, correction=0) + NORM_EPS)
        x = x + self.out(torch.sigmoid(self.o(z)) * (h.reshape(n, width) * self.scale_h))
        z = rms(x) * self.scale2
        return x + self.down(F.silu(self.gate(z)) * self.up(z)), after

    @staticmethod
    def together(q: Tensor, k: Tensor, v: Tensor, i: Tensor, f: Tensor, state: State) -> Tensor:
        """The h of every step of a window without stepping: the steps above, written out. With a_t the sum of
        f up to t, the state at t holds input s <= t with weight exp(a_t - a_s + i_s - m_t) and the start state
        with exp(a_t + m_0 - m_t), and m_t = a_t + max(m_0, max over s <= t of (i_s - a_s)). So the weights are
        exp(b_s - top_t) and exp(m_0 - top_t), with b = i - a and top its running maximum, m_0 included."""
        C, N, M = state
        n = len(q)
        a = f.cumsum(0)                                                    # (n, heads, 1)
        b = i - a
        later = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)[:, :, None]   # s after t
        reach = b[None, :, :, 0].masked_fill(later, -math.inf)             # (t, s, heads): b_s for s <= t
        top = torch.maximum(reach.amax(1)[:, :, None], M)                  # (cummax cannot be recorded going back)
        weight = torch.exp(reach - top[:, None, :, 0])                     # (t, s, heads); 0 for s after t
        old = torch.exp(M - top)                                           # (n, heads, 1)
        match = torch.einsum('thd,shd->tsh', q, k) * weight                # q_t . k_s, weighted
        above = torch.einsum('tsh,shv->thv', match, v) + old * torch.einsum('thd,hdv->thv', q, C)
        dot = match.sum(1)[:, :, None] + old * torch.einsum('thd,hd->th', q, N)[:, :, None]
        return above / (torch.maximum(dot.abs(), torch.exp(-(a + top))) + 1e-6)


class Net(nn.Module):
    """The reference's xLSTMLarge: a table, the blocks, a norm, the scores (capped)."""
    def __init__(self, layers: int, width: int, heads: int, values: int = BYTES, input_bias: float = -10.0) -> None:
        super().__init__()
        self.byte = nn.Embedding(values, width)
        self.blocks = nn.ModuleList(Block(width, heads, layers, input_bias) for _ in range(layers))
        self.scale = nn.Parameter(torch.ones(width))
        self.head = nn.Linear(width, values)
        with torch.no_grad():
            self.byte.weight.normal_(0.0, math.sqrt(2 / (5 * width)))
            self.head.weight.normal_(0.0, math.sqrt(2 / (5 * width)))
            self.head.bias.zero_()

    def forward(self, tokens: Tensor, state: State, steps: bool = True) -> tuple[Tensor, Optional[State]]:
        """tokens: (n,) -> for each, the scores of the token after it, (n, values), and with `steps` the state
        after the last. state: every block's, stacked along a first axis."""
        x = self.byte(tokens)
        after: list[State] = []
        for i, block in enumerate(self.blocks):
            x, new = block(x, (state[0][i], state[1][i], state[2][i]), steps)
            if new is not None:
                after.append(new)
        scores = cap(self.head(rms(x) * self.scale), SCORE_CAP)
        if not steps:
            return scores, None
        return scores, (torch.stack([s[0] for s in after]), torch.stack([s[1] for s in after]),
                        torch.stack([s[2] for s in after]))


class Algorithm:
    """layers, width, heads: the net (keys: width / 2). horizon: the tokens of a window, and between changes of the
    weights. lr, beta1, beta2, weight_decay: AdamW's (the decay on the matrices of the blocks alone). warmup: the
    changes over which lr rises from 0. settle: the changes after which lr has fallen by sqrt(2); 0: it stays.
    clip: the gradient's largest norm. graph: on a GPU, record the step for one token and play it back."""
    def __init__(self, device: str, *, layers: int = 12, width: int = 256, heads: int = 4, horizon: int = 20,
                 lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.95, warmup: int = 750,
                 weight_decay: float = 0.1, settle: float = 0.0, clip: float = 0.5, graph: bool = True,
                 vocabulary: int = 256, grow: int = 256, merges: int = 4, longest: int = 16, rate: float = 1.0,
                 exclude: bool = False, share: bool = False, input_bias: float = -10.0) -> None:
        self.layers, self.width, self.heads, self.horizon = layers, width, heads, horizon
        self.lr, self.warmup, self.settle, self.clip = lr, warmup, settle, clip
        V = self.vocabulary = vocabulary
        self.rate = rate
        self.model = Net(layers, width, heads, V, input_bias).to(device)
        self.tokens = Tokens(device, V, grow, merges, longest, exclude, share)
        self.ruled: Tensor = torch.zeros(horizon + 1, dtype=torch.bool, device=device)   # was the rule applied to it?
        self.rule: bool = False                                            # is it, to the token that comes next?
        decayed = [p for name, p in self.model.named_parameters() if p.ndim == 2 and name.startswith('blocks')]
        others = [p for name, p in self.model.named_parameters() if not (p.ndim == 2 and name.startswith('blocks'))]
        on = graph and device.startswith('cuda')                           # are the steps recorded?
        self.pace: Tensor = torch.tensor(lr, device=device)                # the rate, where a recording reads it
        self.optimizer = torch.optim.AdamW([dict(params=decayed, weight_decay=weight_decay),
                                            dict(params=others, weight_decay=0.0)],
                                           lr=self.pace if on else lr, betas=(beta1, beta2), eps=1e-5, capturable=on)
        self.updates: int = 0
        # the last horizon + 1 tokens of the stream, and how many of them have come since the weights last changed
        self.stream: Tensor = torch.full((horizon + 1,), START, dtype=torch.long, device=device)
        self.filled: int = 0
        # The state after every token read (C, N, M: every block's, stacked), and as it was before the first token
        # of the window being gathered (begin). What the recordings read and write is always the same memory: the
        # token (tok), the state, the weights and the scores (logits); the window (inputs, targets, cannot: the
        # scores left out of its loss), begin, the rate (pace) and AdamW's own numbers. So none is ever put in
        # another's place.
        keys = width // 2 // heads
        self.C: Tensor = torch.zeros(layers, heads, keys, width // heads, device=device)
        self.N: Tensor = torch.zeros(layers, heads, keys, device=device)
        self.M: Tensor = torch.zeros(layers, heads, 1, device=device)
        self.begin: State = (self.C.clone(), self.N.clone(), self.M.clone())
        self.inputs: Tensor = torch.full((horizon,), START, dtype=torch.long, device=device)
        self.targets: Tensor = torch.full((horizon,), START, dtype=torch.long, device=device)
        self.cannot: Tensor = torch.zeros(horizon, V, dtype=torch.bool, device=device)
        self.logits: Tensor = torch.zeros(V, device=device)
        self.tok: Tensor = torch.zeros(1, dtype=torch.long, device=device)
        self.recorded: Optional[torch.cuda.CUDAGraph] = None               # the step for one token
        self.learned: Optional[torch.cuda.CUDAGraph] = None                # a change of the weights
        if on:
            with torch.no_grad():
                for _ in range(3):                                         # as PyTorch asks, before recording
                    self.one()
                self.recorded = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.recorded):
                    self.one()
                for kept in (self.C, self.N, self.M):                      # what those four steps left behind
                    kept.zero_()
            self.pace.zero_()                                              # at a rate of 0 the weights stay
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.optimizer.zero_grad(set_to_none=True)
                    self.step()
            torch.cuda.current_stream().wait_stream(side)
            self.optimizer.zero_grad(set_to_none=True)
            self.learned = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.learned):
                self.step()
            for kept in self.optimizer.state.values():                     # AdamW's means and counts: as at the start
                for part in kept.values():
                    if torch.is_tensor(part):
                        part.zero_()
        self.read(self.stream[-1])

    def one(self) -> None:
        """The token in tok, after those read: the state moved on in place, its scores into logits."""
        scores, (C, N, M) = self.model(self.tok, (self.C, self.N, self.M))
        self.C.copy_(C)
        self.N.copy_(N)
        self.M.copy_(M)
        self.logits.copy_(scores[0])

    @torch.no_grad()
    def read(self, token: Tensor) -> None:
        """Take in the token that came; leaves the prediction of the one after it."""
        self.tok.copy_(token)
        if self.recorded is not None:
            self.recorded.replay()
        else:
            self.one()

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
        if self.filled == self.horizon:                                    # the window: the tokens read since the last
            self.update()                                                  # change, each with the one after it
            self.filled = 0
        self.read(byte)
        if self.vocabulary > BYTES:
            self.logits.masked_fill_(~self.tokens.stands, -math.inf)
            if self.rule:
                self.tokens.lower(self.logits, value)
            return [(new, whole) for new, whole, _, _, _ in made] or None
        return None

    def update(self) -> None:
        """One step on the last `horizon` tokens, each predicted from the state those before it left, the first from
        `begin`. Then `begin` is the state as it stands: the one before the token that has just come."""
        self.inputs.copy_(self.stream[:-1])
        self.targets.copy_(self.stream[1:])
        rate = self.lr * min(1.0, (self.updates + 1) / self.warmup)
        if self.settle:
            rate /= math.sqrt(1 + self.updates / self.settle)
        if self.vocabulary > BYTES:
            self.cannot.copy_(~self.tokens.stands)                         # every row: the tokens not yet made
            if self.tokens.block is not None:
                ruled = self.tokens.block[self.inputs] & self.ruled[1:, None]
                ruled.scatter_(1, self.targets[:, None], False)
                self.cannot.logical_or_(ruled)
        if self.learned is not None:
            self.pace.fill_(rate)
            self.learned.replay()
        else:
            for group in self.optimizer.param_groups:
                group['lr'] = rate
            self.optimizer.zero_grad(set_to_none=True)
            self.step()
        for kept, now in zip(self.begin, (self.C, self.N, self.M)):
            kept.copy_(now)
        self.updates += 1

    def step(self) -> None:
        """The change itself, from the window as it stands in inputs, targets, cannot and begin."""
        scores = self.model(self.inputs, self.begin, steps=False)[0].masked_fill(self.cannot, -math.inf)
        F.cross_entropy(scores, self.targets).backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()

    def cost(self) -> dict[str, float]:
        """Multiplications and additions in the matrix products, per byte of the stream, a token taken to be `rate`
        bytes; the rest (norms, gates, softmax, AdamW's own arithmetic) is left out as small. A token goes through
        the net once to be predicted and once in its window, whose way back is taken as twice the way forward."""
        w, keys = self.width, self.width // 2
        wide = 64 * math.ceil(w * 2.6667 / 64)
        products = 2 * (2 * keys * w + 3 * w * w) + 2 * 3 * wide * w       # q, k; v, o, out; gate, up, down
        cell = 5 * keys * w / self.heads                                   # k v^T, the old C scaled, their sum; q C
        forward = self.layers * (products + cell) + 2 * w * self.vocabulary
        return dict(flops_per_byte=4 * forward / self.rate)

    def state_dict(self) -> dict[str, Any]:
        return dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), updates=self.updates,
                    stream=self.stream, filled=self.filled, C=self.C, N=self.N, M=self.M, begin=self.begin,
                    logits=self.logits, ruled=self.ruled, rule=self.rule, tokens=self.tokens.state_dict())

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state['model'])
        if self.learned is None:
            self.optimizer.load_state_dict(state['optimizer'])
        else:                                                              # into the memory the recording uses
            weights = [p for group in self.optimizer.param_groups for p in group['params']]
            for index, kept in state['optimizer']['state'].items():
                for name, part in kept.items():
                    if torch.is_tensor(part):
                        self.optimizer.state[weights[index]][name].copy_(part)
        self.updates, self.filled = state['updates'], state['filled']
        self.rule = state['rule']
        self.tokens.load_state_dict(state['tokens'])
        for kept, part in zip(self.begin, state['begin']):
            kept.copy_(part)
        for name in ('stream', 'C', 'N', 'M', 'logits', 'ruled'):
            getattr(self, name).copy_(state[name])                         # into the memory the recording uses
