# rnn-bptt-lstm-vocab-counts

**Parents:** `rnn-bptt-lstm-vocab` (the LSTM stack on the tokens of `rnn-eprop-vocab-cut`, with its rule) and
`rnn-bptt-lstm-fast` (each weight in a slow and a fast, decaying part). With `counts: 0` and `fast_lr: 0` it is
`rnn-bptt-lstm-vocab` to the bit; with `vocabulary: 256` it is `rnn-bptt-lstm-fast` to the bit.

**Idea.** Two things on the token LSTM. (1) The fast weights and the window of 20 of `rnn-bptt-lstm-fast`, brought
to tokens (a table row's fast part is decayed for the changes since the row was last read, before it is read).
(2) New here: **counts beside the net**. A net learns that token x follows tokens (a, b) by many small steps; a
count knows it after one sight, and never forgets it. So keep, in memory of a fixed size, how often each token has
followed the last k tokens, for k = 1 to `counts` (class `Counts`), and let each order add to the score of every
token it has seen in the present context

    trust[k, size] * log(1 + c / a[k])

where c is the count. That is the logarithm of the predictive probability of a Dirichlet-multinomial with
concentration a, up to a constant: the counts enter as experts in a product with the net, the form the scores
already have. `trust` (one number for each order and each size of the context's total count, by powers of two)
and log a (one number an order) are weights like the others: the same gradient of the same loss, the same Adam
step, the same rate. They start at 0, so the scores start as the net's own, and an order that does not help is
left near 0 by the gradient. Nothing in it knows what the stream is.

**What this is not.** It is not replay (no part of the stream is kept or read again; the tables hold counts) and
it changes nothing in the harness. But it is not a better learning rule either: it is a second, non-neural
predictor in the line of PPM and PAQ and of the maximum-entropy n-gram features trained beside a recurrent net in
Mikolov et al. 2011 (RNNME), mixed here by the net's own gradient. **The gain rests on memory that the benchmark's
axis does not charge**: the tables are read by look-up, which costs almost no arithmetic. Reported cost: a row of
V read and scored at order 1 and its part of the gradient (8 V a token) and 30 operations a slot for the higher
orders; at `counts: 4` that is 13 k FLOPs a byte, 0.5% of the smallest net here. Memory at `counts: 4`: 64 MB for
order 1 (V x V) and 113 MB for each higher order (2^20 places of 8 slots): about 400 MB, fixed for any length of
stream. Every result below is given with and without the counts, so that the two can be read apart.

**Chosen, not derived:** orders up to 4, 8 slots a context, 2^20 places, the sizes by powers of two (in
development, one trust an order instead cost 0.008 at 10 MB). The ablations below show the score is flat around
them (6 orders, 4 times the places); none was searched. A context lives in one of two places and a new one takes
the place with the smaller total; a token not among a context's slots takes the slot with the smallest count: so
what is lost is what was rare. The decay of the fast part (`fast_decay`) is the parent's hand-set constant.

**Hypothesis.** Counts help most where the net is small or the stream is young (the net has not had the steps to
learn what the counts already say), and add to the fast weights, which answer a different lack (the net's weights
cannot follow the page being read).

## Outcome

Enwik9, seed 0, 3 layers, 4096 tokens with `exclude` and `share`, bits a byte. "Plain" is the parent
`rnn-bptt-lstm-vocab` (window 10, no fast part, no counts). "All" = counts of orders 1 to 4, the fast part, a
window of 20. Runs still on the way are marked; their logs will be brought up to date.

| What | Config | FLOPs a byte | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| 64 cells: plain (the parent) | `c64` | 2.35 M | 1.8776 / 1.8796 / 1.8799 | 1.7783 | 1.7058 |
| 64 cells: counts | `p64-n4` | 2.36 M | 1.7534 | 1.6542 | 1.5813 |
| 64 cells: fast part, window 20 | `f64-h20-n0` | 2.37 M | 1.8218 | 1.6832 | 1.5821 |
| 64 cells: all | `f64-h20-n4` | 2.38 M | 1.7023 / 1.7015 / 1.7012 | 1.5734 | 1.4776 |
| 90 cells: plain (the parent) | `c90` | 3.42 M | 1.8413 / 1.8411 / 1.8409 | 1.7447 | 1.6748 |
| 90 cells: fast part, window 20 | `f90-h20-n0` | 3.45 M | 1.7889 | 1.6505 | (1.6356 at 35 MB, running) |
| 90 cells: all | `f90-h20-n4` | 3.46 M | 1.6862 | 1.5561 | 1.4600 |
| 180 cells: plain (the parent) | `c180` | 7.69 M | 1.7827 | 1.6883 | 1.6186 |
| 180 cells: fast part, window 20 | `f180-h20-n0` | 7.76 M | 1.7343 |  | (1.7190 at 11 MB, running) |
| 180 cells: all | `f180-h20-n4` | 7.78 M | 1.6609 | 1.5285 | 1.4293 |
| 256 cells: plain (the parent) | `c256` | 11.98 M | 1.7602 | 1.6658 | 1.5969 |
| 256 cells: fast part, window 20 | `f256-h20-n0` | 12.08 M | 1.7184 |  | (1.6898 at 13 MB, running) |
| 256 cells: all | `f256-h20-n4` | 12.10 M | 1.6573 | 1.5216 | (1.4401 at 79 MB, running) |
| 512 cells: fast part, window 20 | `f512-h20-n0` | 31.24 M | 1.6978 |  | (1.6676 at 13 MB, running) |
| 512 cells: all | `f512-h20-n4` | 31.25 M | 1.6473 |  | (1.6172 at 13 MB, running) |
| 512 cells, lr 5e-4: all | `f512-h20-lr5e-4-n4` | 31.25 M |  |  | (1.7231 at 7 MB, running) |
| 1024 cells, lr 5e-4: plain (`rnn-bptt-lstm-vocab-graph`) | `c1024-lr5e-4` | 90.05 M | 1.7131 | 1.5881 | 1.4996 |
| 1024 cells, lr 5e-4: counts | `p1024-lr5e-4-n4` | 90.06 M |  |  | (1.7010 at 8 MB, running) |
| 1024 cells, lr 5e-4: counts, window 20 | `p1024-h20-lr5e-4-n4` | 85.36 M |  |  | (1.6951 at 9 MB, running) |
| 1024 cells, lr 5e-4: all | `f1024-h20-lr5e-4-n4` | 90.79 M |  |  | (1.7296 at 7 MB, running) |

Read at 100 MB where runs have ended: at 64 cells the counts alone are worth 0.125 and the fast part with the
window of 20 0.124; together 0.228. 64 cells with all three (2.38 M FLOPs a byte) score under the plain 1024 cells
of `rnn-bptt-lstm-vocab-graph` (90 M FLOPs a byte), the repo's best 100 MB score before this. The counts' share falls as the net grows:
at 10 MB, with the fast part on, 0.120 at 64 cells, 0.103 at 90, 0.073 at 180, 0.060 at 256.

At lr 1e-3 the wide nets break down, with or without counts (as `rnn-bptt-lstm-vocab-graph` found): plain 1024 and 2048 cells here went
from 1.59 a stretch to 2.1 and 2.4 between 14.1 and 15.8 MB, both in the same stretch, and were stopped. The wide
rows above therefore use that submission's rate, 5e-4.

Babylm, seed 0:

| What | Config | FLOPs a byte | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| 64 cells: plain (the parent) | `c64` | 2.35 M | 1.2953 | 1.1838 | 1.1492 |
| 64 cells: fast part, window 20 | `f64-h20-n0` | 2.37 M | 1.2729 | 1.1466 | (1.1101 at 50 MB, running) |
| 64 cells: all | `f64-h20-n4` | 2.38 M | 1.2248 | 1.1107 | 1.0553 |
| 180 cells: plain (the parent) | `c180` | 7.69 M | 1.2459 | 1.1389 | 1.1052 |
| 180 cells: all | `f180-h20-n4` | 7.78 M | 1.1996 | 1.0825 | 1.0261 |
| 256 cells: plain (the parent) | `c256` | 11.98 M | 1.2344 | 1.1283 | 1.0953 |

Ablations at 64 cells (enwik9, 10 MB; the last row is three seeds):

| What | Config | FLOPs a byte | 10 MB |
|---|---|---|---|
| no counts | `c64` | 2.35 M | 1.8776 / 1.8796 / 1.8799 |
| orders 1 to 3 | `p64-n3` | 2.36 M | 1.7620 |
| orders 1 to 4 | `p64-n4` | 2.36 M | 1.7534 |
| orders 1 to 6 | `p64-n6` | 2.36 M | 1.7492 |
| orders 1 to 4, 2^16 places | `p64-n4-r64k` | 2.36 M | 1.7797 |
| orders 1 to 4, 2^22 places | `p64-n4-r4m` | 2.36 M | 1.7516 |
| all, seeds 0, 1, 2 | `f64-h20-n4` | 2.38 M | 1.7023 / 1.7015 / 1.7012 |

**Other streams** (not the benchmark's; 5 MB each, 64 cells, the configs `f64-h20-n0` / `f64-h20-n4` unchanged,
run outside the harness by the same code, one seed): text with its bytes shifted through 16 alphabets 1.500 /
1.414; source code 1.102 / 1.003; binary files 1.738 / 1.434. The gain is not particular to Wikipedia's text.

**Tried in development and dropped** (64 cells, enwik9, development code, no logs here). Direct rows of scores
picked by the last tokens and trained by the gradient (RNNME as published): ahead at 200 kB, behind the plain net
from 2 MB on (1.977 against 1.878 at 10 MB for order 1): a row read rarely takes few steps, and each of Adam's
steps is of one size. Counts do not have that fault. A longest-match expert (the token that followed the longest
earlier coming of the last tokens): 0.007 at 10 MB on top of the counts, not worth its code.

**Checks.** `counts: 0` gives the fast learner on tokens to the bit (98 log lines); that learner is
`rnn-bptt-lstm-fast` at `vocabulary: 256` and `rnn-bptt-lstm-vocab` at `fast_lr: 0`, both to the bit. The gate
(runs, determinism, resume, FLOPs) passes with counts on; the reported FLOPs are above the harness's own count
(it counts 0.93 of them). The count tables are kept in main memory on any device (they are read a number at a
time), so that a GPU run does not wait on them.

**Verdict.** The counts work, by a wide margin at small nets and a shrinking one at large; they add to the fast
weights. Whether memory-based gains are what the benchmark wants to count is for its owner to say: the two columns
are kept apart for that reason.
