# rnn-bptt-lstm-vocab

**Parents:** `rnn-bptt-lstm` (the learner: a stack of LSTM layers, exact backpropagation through short windows)
and `rnn-eprop-vocab-cut` (the tokens and the rule about which token can come next). With `vocabulary: 256` it is
`rnn-bptt-lstm` to the bit.

**Idea.** Give the best learner of the byte comparison the tokens the e-prop net has, and compare the three
learners (this one, e-prop, the transformer) on exactly the same tokens, so that the tokenizer is not what
decides. A new token starts where its halves were: its row in each layer's table is its second half's, its scores
are its first half's, lowered by log(count(a) / count(ab)). The table is stepped only on the rows read (Adam
without a first moment lets the rows not read be left alone: their second moments fade by beta2 to the number of
steps missed, worked out when a row is next read), so a token costs what a byte cost.

**Hypothesis.** Tokens help this learner as they helped e-prop (fewer steps a byte), and the order of the three
learners on bytes is their order on tokens.

**Outcome.** Both hold. Every run listed has ended; the tables are written from the logs.

## The three learners on the same tokens

Every run in this section reads the same stream of tokens: the vocabulary of `rnn-eprop-vocab-fast` (4096 tokens
grown online by merging the pairs that come most often, then left as they are), made by one piece of code, class
`Tokens`, whose text is the same, line for line, in the three submissions. Run over the same bytes, the three make
the same tokens at the same moments and are asked for the same predictions (checked over 1.5 MB: 3840 tokens made,
539 366 read, the same in all three). All three have the rule of `rnn-eprop-vocab-cut` on (`exclude`, `share`). So
what differs is the learner alone:

- **LSTM** (`rnn-bptt-lstm-vocab`): 3 dense LSTM layers, the exact gradient of windows of 10 tokens that do not
  overlap, Adam without a first moment. `rnn-bptt-lstm` with a token table; at 256 tokens that submission to the bit.
- **transformer** (`transformer-window-vocab`): `transformer-window`, a causal transformer over the last `context`
  tokens, one AdamW step every `stride` tokens; at 256 tokens that submission to the bit.
- **e-prop** (`rnn-eprop-vocab-cut`): one wide sparse recurrent layer, each unit's trace through its own state,
  AdamW every 16 tokens; with the rule off, `rnn-eprop-vocab-fast` to the bit.

Bits a byte, cumulative, seed 0 unless more are listed (then seeds 0 / 1 / 2). FLOPs a byte as each reports them,
all three counting a token as 2.5 bytes. A cell in brackets is a run that was stopped before 100 MB.

### enwik9

| Learner | Config | FLOPs | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| LSTM, backprop through 10 tokens | `c64` | 2.35 M | 1.878 / 1.880 / 1.880 | 1.778 | 1.706 |
| LSTM | `c90` | 3.42 M | 1.841 / 1.841 / 1.841 | 1.745 | 1.675 |
| LSTM | `c180` | 7.69 M | 1.783 | 1.688 | 1.619 |
| LSTM | `c256` | 11.98 M | 1.760 | 1.666 | 1.597 |
| transformer | `tiny-s64` | 1.62 M | 2.357 / 2.359 / 2.356 | 2.181 | 2.038 |
| transformer | `tiny-s16` | 4.42 M | 2.312 / 2.321 / 2.312 | 2.185 | 2.074 |
| transformer | `small-s128` | 6.04 M | 2.409 | 2.203 | 1.965 |
| transformer | `small-s32` | 16.48 M | 2.293 |  |  |
| e-prop | `h1k` | 1.97 M | 2.303 / 2.304 / 2.304 | 2.192 | 2.090 |
| e-prop | `h2k` | 2.56 M | 2.277 / 2.277 / 2.276 | 2.176 | 2.083 |
| e-prop, 4096 units | `v4k-4k-lr1e-4` | 7.27 M | 2.339 / 2.339 / 2.339 | 2.199 / 2.200 / 2.199 | 2.076 / 2.076 / 2.076 |
| e-prop, 4096 units, 512 rows | `v4k-4k-k512-lr1e-4` | 10.81 M | 2.302 | 2.160 | 2.038 |

### babylm

| Learner | Config | FLOPs | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| LSTM, backprop through 10 tokens | `c64` | 2.35 M | 1.295 | 1.184 | 1.149 |
| LSTM | `c90` | 3.42 M | 1.277 | 1.167 | 1.133 |
| LSTM | `c180` | 7.69 M | 1.246 | 1.139 | 1.105 |
| LSTM | `c256` | 11.98 M | 1.234 | 1.128 | 1.095 |
| transformer | `tiny-s64` | 1.62 M | 1.576 | 1.407 | 1.324 |
| transformer | `tiny-s16` | 4.42 M | 1.561 | 1.427 | 1.366 |
| transformer | `small-s128` | 6.04 M | 1.607 | 1.419 | 1.293 |
| e-prop | `h1k` | 1.97 M | 1.554 | 1.424 | 1.372 |
| e-prop | `h2k` | 2.56 M | 1.546 | 1.419 | 1.372 |
| e-prop, 4096 units | `v4k-4k-lr1e-4` | 7.27 M | 1.599 | 1.448 | 1.380 |
| e-prop, 4096 units, 512 rows | `v4k-4k-k512-lr1e-4` | 10.81 M | 1.573 | 1.422 | 1.355 |

**What it says.**

- *At equal tokens and like FLOPs the LSTM with exact gradients is far ahead of both.* At about 2 M FLOPs a byte
  and 10 MB of enwik9: 1.878 (2.35 M), against 2.303 for e-prop (1.97 M; 2.277 at 2.56 M) and 2.357 for the
  transformer (1.62 M; 2.312 at 4.42 M). Three seeds of each move by 0.002 (0.009 for one transformer config); the
  gaps are 0.4. Neither rival closes it by spending more: the transformer at 6 M and 16 M FLOPs and e-prop with
  4096 units at 7 M and 11 M are all behind the smallest LSTM at 10 MB.
- *It holds at 100 MB and on babylm, and narrows.* At 100 MB of enwik9: LSTM 1.706, transformer 2.038, e-prop
  2.090; of babylm: 1.149, 1.324, 1.372. The transformer learns slowly at first and keeps gaining: it passes
  e-prop between 10 and 31.6 MB, and its distance to the LSTM goes from 0.48 at 10 MB of enwik9 to 0.33 at
  100 MB, and from 0.28 to 0.18 on babylm. E-prop's distance to the LSTM goes from 0.43 to 0.38. Nothing here says
  where, or whether, the transformer and the LSTM cross; at 100 MB they have not.
- *More FLOPs help the transformer late, not early.* Its 4-layer config (6.04 M) is behind its 2-layer one
  until 31.6 MB and ends 100 MB of enwik9 at 1.965, ahead of every e-prop run here (2.038 at 10.8 M) and 0.26
  behind the smallest LSTM (1.706 at 2.35 M), 0.29 behind the LSTM at 3.42 M (1.675).
- *E-prop gains little from width; the LSTM gains from every doubling.* E-prop from 1024 to 2048 units: 0.026 at
  10 MB, 0.008 at 100 MB. The LSTM from 64 to 90 to 180 cells: 0.036, then 0.059 at 10 MB; 0.031, then 0.056 at
  100 MB, and 0.022 more from 180 to 256 (1.706, 1.675, 1.619, 1.597; babylm 1.149, 1.133, 1.105, 1.095).

### Each learner at its own rate, enwik9 at 10 MB

The comparison is at the best of the rates tried for each, a factor of about 3 to either side.

| Learner | Config | FLOPs | 10 MB |
|---|---|---|---|
| LSTM, lr 3e-4 | `c90-lr3e-4` | 3.42 M | 1.980 |
| LSTM, lr 1e-3 | `c90` | 3.42 M | 1.841 / 1.841 / 1.841 |
| LSTM, lr 3e-3 | `c90-lr3e-3` | 3.42 M | 1.842 |
| LSTM, window 5 | `c90-h5` | 3.78 M | 1.862 |
| LSTM, window 20 | `c90-h20` | 3.24 M | 1.856 |
| transformer, lr 1e-3 | `tiny-s64-lr1e-3` | 1.62 M | 2.367 |
| transformer, lr 2e-3 | `tiny-s64` | 1.62 M | 2.357 / 2.359 / 2.356 |
| transformer, lr 4e-3 | `tiny-s64-lr4e-3` | 1.62 M | 2.385 |
| e-prop, lr 3e-4 | `h1k` | 1.97 M | 2.303 / 2.304 / 2.304 |
| e-prop, lr 1e-3 | `h1k-lr1e-3` | 1.97 M | 2.318 |

### Tokens against bytes, for each learner

The byte runs are those of the parents (`rnn-bptt-lstm`, `transformer-window`, `rnn-eprop-fast`), at the nearest
FLOPs there are.

| Learner | Config | FLOPs | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| LSTM, bytes | `l2-90` | 1.12 M | 2.074 | 1.983 | 1.911 |
| LSTM, bytes | `l3-90` | 1.79 M | 1.989 / 1.985 / 1.990 | 1.907 / 1.900 / 1.906 | 1.841 / 1.835 / 1.841 |
| LSTM, bytes | `l3-128` | 3.19 M | 1.926 | 1.846 | 1.785 |
| LSTM, tokens | `c64` | 2.35 M | 1.878 / 1.880 / 1.880 | 1.778 | 1.706 |
| LSTM, tokens | `c90` | 3.42 M | 1.841 / 1.841 / 1.841 | 1.745 | 1.675 |
| transformer, bytes | `tiny-s64` | 1.35 M | 2.497 | 2.330 | 2.197 |
| transformer, tokens | `tiny-s64` | 1.62 M | 2.357 / 2.359 / 2.356 | 2.181 | 2.038 |
| transformer, bytes | `tiny-s16` | 3.68 M | 2.471 | 2.351 | (2.267 at 79 MB) |
| transformer, tokens | `tiny-s16` | 4.42 M | 2.312 / 2.321 / 2.312 | 2.185 | 2.074 |
| e-prop, bytes | `sparse1k-lr1e-4` | 2.41 M | 2.659 | 2.514 | 2.381 |
| e-prop, tokens | `h1k` | 1.97 M | 2.303 / 2.304 / 2.304 | 2.192 | 2.090 |
| e-prop, bytes, 4096 units | `sparse4k-lr1e-4` | 11.60 M | 2.392 | 2.294 | 2.212 |
| e-prop, tokens, 4096 units | `v4k-4k-lr1e-4` | 7.27 M | 2.339 / 2.339 / 2.339 | 2.199 / 2.200 / 2.199 | 2.076 / 2.076 / 2.076 |

Tokens help all three at like FLOPs. For an ideal predictor the cut of the stream changes nothing (the chain
rule); what it buys a real one is fewer steps a byte, so more net for the same FLOPs.

### The rule (`exclude`, `share`), in each learner

| Learner | Config | FLOPs | 10 MB | 31.6 MB | 100 MB |
|---|---|---|---|---|---|
| LSTM, rule on | `c90` | 3.42 M | 1.841 / 1.841 / 1.841 | 1.745 | 1.675 |
| LSTM, rule off | `c90-nocut` | 3.42 M | 1.870 |  |  |
| transformer, rule on | `tiny-s64` | 1.62 M | 2.357 / 2.359 / 2.356 | 2.181 | 2.038 |
| transformer, rule off | `tiny-s64-nocut` | 1.62 M | 2.412 |  |  |
| e-prop 4096 units, rule on | `v4k-4k-lr1e-4` | 7.27 M | 2.339 / 2.339 / 2.339 | 2.199 / 2.200 / 2.199 | 2.076 / 2.076 / 2.076 |
| e-prop 4096 units, rule on, no `share` | `v4k-4k-lr1e-4-x` | 7.27 M | 2.345 | 2.204 | 2.078 |
| e-prop 4096 units, rule off (parent) | `v4k-4k-lr1e-4` | 7.26 M | 2.394 | 2.236 | 2.099 |

The rule is the learner's business only in where it is applied; it lowers the bits of all three.

### Streams that are not the benchmark's

So that nothing here leans on enwik9: three other streams, 5 MB each, the three learners at about 2 M FLOPs with
the rule on and off. Not harness runs (the harness's loop over a file that is no dataset; CPU), so no logs here.
The streams: text that changes source every 4 MB (four sources of babylm), Python source, a slice of a compiled
library.

| Stream | LSTM `c64`: on / off | transformer `tiny-s64`: on / off | e-prop `h1k`: on / off |
|---|---|---|---|
| changing text | 1.517 / 1.546 | 1.826 / 1.866 | 1.792 / 1.838 |
| source code | 1.160 / 1.189 | 1.710 / 1.748 | 1.554 / 1.597 |
| binary | 1.745 / 1.769 | 2.529 / 2.555 | 2.343 / 2.379 |

The rule helps every learner on every stream (0.024 to 0.046), and the order of the learners is the same on all
three: the LSTM first by 0.28 to 0.60.

### What this does not show

- One seed past 10 MB, except where seeds are listed.
- FLOPs are as reported, at 2.5 bytes a token for all three. The vocabulary's tokens come to about 2.9 bytes on
  enwik9 once it is full, so all three report somewhat more than they spend, by the same factor.
- The transformer is the repo's `transformer-window` design at four sizes and three rates, not every transformer;
  the e-prop net at about 2 M FLOPs is the parent's net made smaller (1024 and 2048 units, 64 read, rank 128),
  with two rates tried.
- The comparison runs were made on CPU (the 4096-unit e-prop runs on an H100); the harness's numbers do not depend
  on the device beyond rounding.
