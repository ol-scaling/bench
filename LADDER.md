# The ladder

How an idea earns compute. Short runs for everything, long runs only for what has won a short one. The loop follows
this file; `LEDGER.md` records each step taken on it.

## Rungs

| Rung | Run | Goes up if |
|---|---|---|
| 1 | 10 MB of enwik9 | its projected gap to the control at 100 MB is a win (see below) |
| 2 | 100 MB of enwik9 | it beats its control at 100 MB by more than the threshold |
| 3 | 100 MB of babylm | the same there: the confirmation |
| 4 | 1 GB of enwik9, the whole of babylm | only the best one or two configs of a submission |

A run that fails its rung is stopped and marked `lose` in the ledger. A run already past its rung's length when the
verdict is `lose` is stopped too: the GPU is worth more to the next idea.

## Rung 1 judges the trend, not the score

Rung 1 asks one question: will this beat the control at 100 MB? The score at 10 MB answers it badly, because a
net with a lower learning rate or more capacity starts behind and catches up. So rung 1 projects the gap:

    gap = experiment - control, in bits a byte, at the same byte count
    projected gap at 100 MB = gap at 10 MB + 2 x (gap at 10 MB - gap at 3.16 MB)

(the gap moves about in a line against the log of the bytes read; 3.16 to 10 MB is half a decade and 10 to 100 MB
a whole one, hence the 2). It goes up if the projected gap is a win by more than the threshold.

Measured on the 17 recurrent runs that have reached 100 MB of enwik9, every ordered pair as experiment and control
(272 pairs, 130 of them wins at 100 MB):

| Rule at 10 MB | Wins at 100 MB it keeps | Of what it passes, wins |
|---|---|---|
| ahead by the threshold at 10 MB | 101 of 130 | 77% |
| not behind by 0.02 at 10 MB | 108 of 130 | 71% |
| ahead over 5 to 10 MB only | 109 of 130 | 84% |
| projected gap | 121 of 130 | 92% |

Where the experiment has the lower learning rate, the score at 10 MB throws away 25 of 76 wins; the projection, 1.
On babylm the same order holds (76 against 88 of 98). What this does not show: the 17 runs are the ones that were
let run, and the pairs share runs. The projection also overshoots for the slowest starters, so rung 2 still decides.
`local/ladder_rules.py` (not in the repo) redoes the table as runs land.

Redone 16 Dec with 29 runs (812 pairs, 390 wins): the score at 10 MB keeps 323 of 390 (83% of its passes win),
the projection 351 (88%), the loss over 5 to 10 MB only 348 (88%). So the projection still beats the score, by
less than the first 17 runs said, and no better than the plain loss over the last half of the rung. Three times it
has also named a size that did not come (-0.033, -0.073, and the stack against the plain nets). Use it to order
runs, not to promise a gap; a run that passes either the projection or the 5 to 10 MB loss goes up.

Redone 16 Dec, evening, with 49 runs (2352 pairs, 1144 wins): the score at 10 MB keeps 993 (87% of its passes
win), the projection 1004 (87%), the loss over 5 to 10 MB 1035 (90%). The loss over 5 to 10 MB is now the best
single rule; the projection is kept as the second way up.

Redone 17 Dec with 54 runs (2862 pairs, 1399 wins): the score at 10 MB keeps 1237 (89% of its passes win), the
projection 1247 (88%), the loss over 5 to 10 MB 1279 (92%). The same order. A miss of all three on 17 Dec: 4
layers with skip and norm, 0.036 behind at 10 MB and projected level, won at 100 MB by 0.018.

## The two datasets

They agree, so babylm stays a confirmation. Same config on both, recurrent nets: rank correlation 0.90 to 0.96 at
10 MB and at 100 MB. Of 131 pairs that enwik9 calls a win at 100 MB, babylm calls 123 a win, 5 level and 3 a loss,
each loss by under 0.01 and between two widths.

## The control

- The control is the best known config of the parent at the same FLOPs a byte (within 10%) at the length the rung
  judges: 100 MB for rungs 1 and 2. Its curve at 3.16 and 10 MB is what rung 1 projects against.
- A new idea runs rung 1 at the control's learning rate first; a higher one flatters the start and loses later
  (`sparse4k` at lr 1e-4 is 0.047 ahead of lr 5e-5 at 10 MB and 0.037 behind at 100 MB).
- Controls on enwik9, to be kept up to date here:

| Size | Control | At 3.16 MB | At 10 MB | At 100 MB |
|---|---|---|---|---|
| 1024 units, 2.4 M FLOPs | `rnn-eprop` `sparse1k` (lr 3e-4; lr 1e-4 ends level, 2.381) | 2.687 | 2.576 | 2.385 |
| 4096 units, 11.6 M FLOPs | `rnn-eprop-fast` `sparse4k` (lr 5e-5) | 2.647 | 2.439 | 2.174 |
| 8192 units, 31.1 M FLOPs | `rnn-eprop` `sparse8k` | 2.618 | 2.382 | 2.068 |
| 4096 units, on tokens, 7.3 M FLOPs | `rnn-eprop-vocab-fast` `v4k-4k-lr1e-4` | 2.577 | 2.394 | 2.099 |
| the same, 512 kept rows, 10.8 M FLOPs | `rnn-eprop-vocab-fast` `v4k-4k-k512-lr1e-4` | 2.542 | 2.350 | 2.059 |
| 4 layers of 1024, 5.7 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-lr6e-4-d1m` | 2.384 | 2.239 | 2.023 |
| 6 layers of 1024, 7.8 M FLOPs | `rnn-eprop-stack-decay` `l6-1k-lr6e-4-d1m` | 2.358 | 2.209 | 1.991 |
| 4 layers reading 64 and 64, 9.3 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m` | 2.347 | 2.168 | 1.964 |
| 8 layers of 1024, 9.9 M FLOPs | `rnn-eprop-stack-decay` `l8-1k-lr3e-4-d3m` | 2.457 | 2.215 | 1.964 |
| 4 layers, skip and norm, 5.8 M FLOPs | `rnn-eprop-stack-skip` `l4-1k-skip-norm` | 2.470 | 2.275 | 2.005 |
| 8 layers, skip and norm, 10.0 M FLOPs | `rnn-eprop-stack-skip` `l8-1k-skip-norm` | 2.375 | 2.187 | 1.948 |
| 4 layers reading 16 and 64, 6.6 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f16-fb64-lr3e-4-d1m` | 2.430 | 2.229 | 1.999 |
| 4 layers reading 32 and 64, 7.5 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f32-fb64-lr3e-4-d1m` | | | 1.983 |
| 4 layers reading 32 and 128, 11.0 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f32-fb128-lr3e-4-d1m` | 2.282 | 2.104 | 1.902 |
| 4 layers reading 32 and 256, 18.1 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f32-fb256-lr3e-4-d1m` | 2.179 | 2.015 | 1.825 |
| 4 layers on tokens, 64 and 64, 7.1 M FLOPs | `rnn-eprop-stack-vocab` `v4k-l4-1k-f64-lr6e-4` | 2.404 | 2.202 | 1.922 |
| 4 layers on tokens, 32 and 128, 7.8 M FLOPs | `rnn-eprop-stack-vocab` `v4k-l4-1k-f32-fb128-lr6e-4` | 2.352 | 2.160 | 1.890 |
| 4 layers on tokens, 32 and 128, BPTT over 16 tokens, 6.2 M FLOPs | `rnn-eprop-stack-vocab-bptt` `v4k-l4-1k-f32-fb128-e16-lr6e-4` | 2.421 | 2.195 | 1.898 |
| 4 layers on tokens, 32 and 128, BPTT over 32 tokens, 5.9 M FLOPs | `rnn-eprop-stack-vocab-bptt` `v4k-l4-1k-f32-fb128-e32-lr1e-3` | 2.427 | 2.184 | 1.866 |
| 4 layers on tokens, 32 and 256, BPTT over 16 tokens, 8.2 M FLOPs | `rnn-eprop-stack-vocab-bptt` `v4k-l4-1k-f32-fb256-e16-lr6e-4` | 2.385 | 2.174 | 1.885 |
| 4 layers, 64 and 64, BPTT over 16 bytes, 8.0 M FLOPs | `rnn-eprop-stack-bptt` `l4-1k-f64-e16` | 2.237 | 2.031 | 1.817 |
| 4 layers, 32 and 256, BPTT over 16 bytes, 14.0 M FLOPs | `rnn-eprop-stack-bptt` `l4-1k-f32-fb256-e16` | 2.123 | 1.952 | 1.761 |
| LSTM on tokens, 3 x 256 cells, 12.0 M FLOPs | `rnn-bptt-lstm-vocab` `c256` | 1.9125 | 1.7602 | 1.5969 |
| LSTM on tokens, 3 x 256, slow and fast weights, rate learned, 13.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-fast` `c256` | 1.8780 | 1.7104 | 1.5261 |
| LSTM on tokens, 3 x 256, slow and fast weights, rate fixed at 3e-3, 13.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-fast` `c256-fixed3e-3` | 1.9204 | 1.7223 | 1.5164 |
| LSTM on tokens, 3 x 256, clip 5, window 10, 12.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-h10` | 1.9122 | 1.7607 | 1.5952 |
| LSTM on tokens, 3 x 256, clip 5, window 20, 11.6 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-h20` | 1.9327 | 1.7593 | 1.5544 |
| LSTM on tokens, 3 x 256, fast weights at 3e-3, clip 5, window 20, 12.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-fast-h20` | 1.9457 | 1.7292 | 1.4723 |
| LSTM on tokens, 3 x 512, fast weights, clip 5, window 20, 31.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c512-fast-h20` | 1.8828 | 1.6899 | 1.4426 |
| LSTM on tokens, 6 x 256, fast weights at 3e-3, clip 5, window 20, 25.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-l6-fast-h20` | 1.9666 | 1.7287 | 1.4378 |
| LSTM on tokens, 3 x 1024, fast weights, clip 5, window 20, lr 5e-4, 92.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c1024-fast-h20-lr5e-4` | 1.9412 | 1.7075 | 1.4041 |
| LSTM on tokens, 3 x 1024, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 92.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-sched` `c1024-fast-h20-s6e4` | 1.8972 | 1.6791 | 1.3809 |
| LSTM on tokens, 3 x 1024, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 92.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-sched` `c1024-fast-h20-lr2e-3-s2e4` | 1.8727 | 1.6695 | 1.3895 |
| LSTM on tokens, 3 x 1024, layer normalization, fast weights, clip 5, window 20, lr 1e-3, 92.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-fast-h20-norm` | 1.9166 | 1.6922 | 1.3883 |
| LSTM on tokens, 3 x 1024, layer normalization, fast weights, clip 5, window 20, lr 5e-4, 92.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-fast-h20-lr5e-4-norm` | 1.9585 | 1.7075 | 1.3870 |
| LSTM on tokens, 3 x 1024, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 92.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-fast-h20-lr2e-3-s2e4-norm` | 1.8835 | 1.6627 | 1.3681 |
| The same with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 92.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts` `c1024-fast-h20-lr2e-3-s2e4-norm-n4` | 1.8437 | 1.6310 | 1.3491 |
| 6 x 768, `s6e4`, with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 124.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c768-l6-fast-h20-s6e4-n4` | 1.8560 | 1.6428 | 1.3456 (seed 1: 1.3471) |
| The same with four times the table places (about 1.4 GB of tables not in the FLOPs), 124.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c768-l6-fast-h20-s6e4-n4-r22` | 1.8554 | 1.6414 | 1.3394 |
| 3 x 1536, `lr2e-3-s2e4-norm`, with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 182.7 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c1536-fast-h20-lr2e-3-s2e4-norm-n4` | 1.8693 | 1.6401 | 1.3427 |
| LSTM on tokens, 4 x 1024, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 127.7 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-l4-fast-h20-lr2e-3-s2e4-norm` | 1.9183 | 1.6768 | 1.3684 (seed 1: 1.3616) |
| LSTM on tokens, 3 x 768, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 58.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c768-fast-h20-lr2e-3-s2e4-norm` | 1.8724 | 1.6614 | 1.3791 |
| The same with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 58.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c768-fast-h20-lr2e-3-s2e4-norm-n4` | 1.8341 | 1.6292 | 1.3577 |
| LSTM on tokens, 3 x 512, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 32.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm` | 1.8639 | 1.6648 | 1.3984 |
| The same with a vocabulary of 8192 tokens, 49.3 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm-v8k` | 1.9096 | 1.6847 | 1.4016 |
| The same with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 32.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c512-fast-h20-lr2e-3-s2e4-norm-n4` | 1.8254 | 1.6301 | 1.3694 |
| The same with a quarter of the table places (about 150 MB of tables not in the FLOPs), 32.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c512-fast-h20-lr2e-3-s2e4-norm-n4-r18` | 1.8276 | 1.6366 | 1.3799 |
| The same with four times the table places (about 1.4 GB of tables not in the FLOPs), 32.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c512-fast-h20-lr2e-3-s2e4-norm-n4-r22` | 1.8249 | 1.6279 | 1.3607 (seed 1: 1.3601) |
| LSTM on tokens, 3 x 1024, layer normalization, window 20, lr 1e-3, 90.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-norm` | 1.8889 | 1.6988 | 1.4633 |
| LSTM on tokens, 6 x 256, fast weights at 3e-3, clip 5, window 40, 23.6 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-l6-fast-h40` | 2.0562 | 1.7864 | 1.4370 |
| LSTM on tokens, 6 x 384, fast weights, clip 5, window 20, 43.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c384-l6-fast-h20` | 1.9937 | 1.7374 | 1.4266 |
| LSTM on tokens, 6 x 512, fast weights, clip 5, window 20, 66.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c512-l6-fast-h20` | 1.9167 | 1.6957 | 1.4134 |
| LSTM on tokens, 4 x 512, fast weights, clip 5, window 20, 43.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c512-l4-fast-h20` | 1.8912 | 1.6881 | 1.4311 |
| LSTM on tokens, 6 x 1024, fast weights, clip 5, window 20, lr 5e-4, 197.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c1024-l6-fast-h20-lr5e-4` | 1.9538 | 1.7063 | 1.3806 |
| LSTM on tokens, 6 x 1024, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 197.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-sched` `c1024-l6-fast-h20-lr2e-3-s2e4` | 1.9139 | 1.6975 | 1.3735 |
| LSTM on tokens, 6 x 1024, normalized, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 197.3 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1024-l6-fast-h20-lr2e-3-s2e4-norm` | 2.0076 | 1.7081 | 1.3714 |
| LSTM on tokens, 6 x 768, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 124.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-sched` `c768-l6-fast-h20-s6e4` | 1.9130 | 1.6836 | 1.3663 |
| LSTM on tokens, 8 x 768, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 167.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-sched` `c768-l8-fast-h20-s6e4` | 1.9555 | 1.7053 | 1.3700 |
| LSTM on tokens, 6 x 768, normalized, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 124.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c768-l6-fast-h20-lr2e-3-s2e4-norm` | 1.9341 | 1.6825 | 1.3719 |
| LSTM on tokens, 6 x 768, fast weights, clip 5, window 20, lr 5e-4, 124.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c768-l6-fast-h20-lr5e-4` | 1.9440 | 1.7032 | 1.3814 |
| LSTM on tokens, 3 x 640, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 44.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c640-fast-h20-lr2e-3-s2e4-norm` | 1.8841 | 1.6697 | 1.3883 (seed 1: 1.3886) |
| 3 x 512, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 44.7 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.8584 | 1.6561 | 1.3867 (seed 1: 1.3884, seed 2: 1.3894) |
| 3 x 512, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 57.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.8571 | 1.6547 | 1.3855 (seed 1: 1.3862, seed 2: 1.3873) |
| 3 x 512, `lr2e-3-s2e4-norm`, four cell steps a token from 0.6 MB on, 70.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-fast-h20-lr2e-3-s2e4-norm-p4-a2e5-sh8` | 1.8564 | 1.6540 | 1.3850 (seed 1: 1.3859, seed 2: 1.3870) |
| 3 x 512, `lr2e-3-s2e4-norm`, eight cell steps a token from 0.6 MB on, 120.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-fast-h20-lr2e-3-s2e4-norm-p8-a2e5-sh8` | 1.8564 | 1.6541 | 1.3845 (seed 1: 1.3854) |
| 3 x 1024, `lr2e-3-s2e4-norm`, two cell steps a token from 2.8 MB on, about 130 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1024-fast-h20-lr2e-3-s2e4-norm-p2-a1e6-sh8` | 1.8831 | 1.6581 | 1.3552 (seed 1: 1.3586) |
| 3 x 1024, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, about 130 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1024-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.8768 | 1.6525 | 1.3551 (seed 1: 1.3546) |
| 3 x 640, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, about 62 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c640-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.8793 | 1.6621 | 1.3778 (seed 1: 1.3768) |
| 4 x 1024, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 198.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1024-l4-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.9128 | 1.6676 | 1.3563 (seed 1: 1.3487) |
| 4 x 512, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 61.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-l4-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.8790 | 1.6611 | 1.3758 |
| 4 x 512, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 79.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-l4-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.8779 | 1.6592 | 1.3749 |
| 2 x 512, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 28.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-l2-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.8612 | 1.6665 | 1.4104 |
| LSTM on tokens, 6 x 512, `lr2e-3-s2e4-norm`, one step, 66.8 M FLOPs (second cluster) | `rnn-bptt-lstm-vocab-graph-norm` `c512-l6-fast-h20-lr2e-3-s2e4-norm` | 1.9134 | 1.6809 | 1.3810 |
| 3 x 1024, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 194.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1024-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.8757 | 1.6509 | 1.3518 |
| 3 x 1024, `lr2e-3-s2e4-norm`, four cell steps a token from 0.6 MB on, 244.6 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1024-fast-h20-lr2e-3-s2e4-norm-p4-a2e5-sh8` | 1.8752 | 1.6498 | 1.3510 (seed 1: 1.3517) |
| 3 x 2048, `s6e4-norm`, two cell steps a token from 0.6 MB on, 503.3 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c2048-fast-h20-s6e4-norm-p2-a2e5-sh8` | 1.9470 | 1.6734 | 1.3303 (seed 1: 1.3344) |
| The same with a window of 10 tokens (`s12e4`), 543.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c2048-fast-h10-s12e4-norm-p2-a2e5-sh8` | 1.8812 | 1.6451 | 1.3432 |
| 3 x 2048, `s6e4-norm`, three cell steps a token from 0.6 MB on, 705.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c2048-fast-h20-s6e4-norm-p3-a2e5-sh8` | 1.9456 | 1.6712 | 1.3268 (seed 1: 1.3311) |
| 4 x 2048, `s6e4-norm`, two cell steps a token from 0.6 MB on, 700.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c2048-l4-fast-h20-s6e4-norm-p2-a2e5-sh8` | 1.9997 | 1.6920 | 1.3290 |
| 6 x 512, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 94.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-l6-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.9396 | 1.6855 | 1.3722 |
| 6 x 512, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 122.7 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c512-l6-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.9381 | 1.6845 | 1.3711 |
| 3 x 1536, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, about 296 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1536-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.9008 | 1.6575 | 1.3400 (seed 1: 1.3398) |
| 3 x 1536, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 410.0 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1536-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.8997 | 1.6545 | 1.3364 |
| 4 x 1536, `lr2e-3-s2e4-norm`, two cell steps a token from 0.6 MB on, 411.3 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1536-l4-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` | 1.9354 | 1.6695 | 1.3360 (seed 1: 1.3339) |
| 4 x 1536, `lr2e-3-s2e4-norm`, three cell steps a token from 0.6 MB on, 570.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c1536-l4-fast-h20-lr2e-3-s2e4-norm-p3-a2e5-sh8` | 1.9340 | 1.6672 | 1.3332 |
| LSTM on tokens, 3 x 1536, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 182.7 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c1536-fast-h20-lr2e-3-s2e4-norm` | 1.9077 | 1.6675 | 1.3537 (seed 1: 1.3538) |
| LSTM on tokens, 3 x 2048, layer normalization, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 301.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c2048-fast-h20-s6e4-norm` | 1.9553 | 1.6860 | 1.3463 (seed 1: 1.3509) |
| LSTM on tokens, 3 x 3072, layer normalization, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 625.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c3072-fast-h20-s6e4-norm` | 2.0311 | 1.7149 | 1.3408 |
| LSTM on tokens, 3 x 4096, layer normalization, fast weights, clip 5, window 20, lr 1e-3 falling (settle 6e4), 1066 M FLOPs, seed 1 | `rnn-bptt-lstm-vocab-graph-norm` `c4096-fast-h20-s6e4-norm` | 2.1470 | 1.7513 | 1.3392 |
| 3 x 3072, `s6e4-norm`, two cell steps a token from 0.6 MB on, 1080.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c3072-fast-h20-s6e4-norm-p2-a2e5-sh8` | 2.0216 | 1.7016 | 1.3243 (seed 2: 1.3231) |
| 3 x 4096, `s6e4-norm`, two cell steps a token from 0.6 MB on, 1872.4 M FLOPs, seed 1 | `rnn-bptt-lstm-vocab-graph-norm-ponder-late` `c4096-fast-h20-s6e4-norm-p2-a2e5-sh8` | 2.1386 | 1.7361 | 1.3228 |
| The same with count tables of orders 1 to 4 beside it (400 MB of tables not in the FLOPs), 301.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm-counts-fast` `c2048-fast-h20-s6e4-norm-n4` | 1.9147 | 1.6573 | 1.3342 |
| LSTM on tokens, 3 x 2048, layer normalization, fast weights, clip 5, window 20, lr 2e-3 falling (settle 2e4), 301.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-norm` `c2048-fast-h20-lr2e-3-s2e4-norm` | 1.9411 | 1.6802 | 1.3502 |
| LSTM on tokens, 3 x 2048, fast weights, clip 5, window 20, lr 5e-4, 301.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c2048-fast-h20-lr5e-4` | 1.9591 | 1.7079 | 1.3963 |
| LSTM on tokens, 4 x 1024, fast weights, clip 5, window 20, lr 5e-4, 127.6 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c1024-l4-fast-h20-lr5e-4` | 1.9388 | 1.7024 | 1.3889 |
| LSTM on tokens, 3 x 768, fast weights, clip 5, window 20, lr 5e-4, 58.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c768-fast-h20-lr5e-4` | 1.9329 | 1.7101 | 1.4191 |
| LSTM on tokens, 12 x 512, fast weights, clip 5, window 20, 136.4 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c512-l12-fast-h20` | 1.9787 | 1.7242 | 1.4279 |
| LSTM on tokens, 4 x 256, fast weights at 3e-3, clip 5, window 20, 16.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-l4-fast-h20` | 1.9495 | 1.7222 | 1.4554 |
| LSTM on tokens, 12 x 256, fast weights at 3e-3, clip 5, window 20, 50.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-l12-fast-h20` | 2.0558 | 1.7616 | 1.4268 |
| LSTM on tokens, 3 x 512, fast weights, clip 5, window 40, 29.9 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c512-fast-h40` | 1.9502 | 1.7291 | 1.4454 |
| LSTM on tokens, 3 x 256, fast weights at 3e-3, clip 5, window 40, 11.5 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-fast-h40` | 2.0018 | 1.7671 | 1.4706 |
| LSTM on tokens, 3 x 256, clip 5, window 10, traces alone, 20.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-trace` `c256-rtrl` | 1.9291 | 1.7720 | 1.5965 |
| LSTM on tokens, 3 x 256, clip 5, window 20 with traces, 16.3 M FLOPs | `rnn-bptt-lstm-vocab-graph-trace` `c256-trace-h20` | 1.9298 | 1.7526 | 1.5394 |
| LSTM on tokens, 3 x 256, clip 5, window 10 with traces, 20.8 M FLOPs | `rnn-bptt-lstm-vocab-graph-trace` `c256-trace` | 1.9039 | 1.7468 | 1.5714 |
| LSTM on tokens, 3 x 512, fast weights, clip 5, window 10, 36.1 M FLOPs | `rnn-bptt-lstm-vocab-graph-clip` `c512-fast-clip5` | 1.8612 | 1.6867 | 1.4938 |
| LSTM on tokens, 3 x 256, clip 5, window 40, 11.2 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-h40` | 1.9802 | 1.7838 | 1.5424 |
| LSTM on tokens, 3 x 256, clip 5, window 20, a change every 10, 14.6 M FLOPs | `rnn-bptt-lstm-vocab-graph-overlap` `c256-h20-s10` | 1.9014 | 1.7457 | 1.5722 |
| LSTM on tokens, 3 x 1024, fast weights, clip 5, window 10, lr 1e-3 | `rnn-bptt-lstm-vocab-graph-clip` `c1024-fast-clip5` | 1.8647 | 1.6808 | 1.4868 |
| LSTM on tokens, 3 x 1024, lr 5e-4, 90 M FLOPs | `rnn-bptt-lstm-vocab-graph` `c1024-lr5e-4` | 1.9001 | 1.7131 | 1.4996 |
| LSTM on tokens, 3 x 512 cells, 31.0 M FLOPs (its last 11 MB at 1.71: partly broken down) | `rnn-bptt-lstm-vocab-graph` `c512` | 1.8797 | 1.7238 | 1.5892 |
| 4 layers, 32 and 128, BPTT over 16 bytes, 8.9 M FLOPs | `rnn-eprop-stack-bptt` `l4-1k-f32-fb128-e16` | 2.191 | 2.001 | 1.800 |
| 4 layers on tokens, 32 and 128, BPTT over 64 tokens, 5.8 M FLOPs | `rnn-eprop-stack-vocab-bptt` `v4k-l4-1k-f32-fb128-e64-lr1e-3` | 2.481 | 2.216 | 1.867 |
| 4 layers reading 32 and 512, 32.3 M FLOPs | `rnn-eprop-stack-decay` `l4-1k-f32-fb512-lr3e-4-d1m` | 2.129 | 1.978 | 1.791 |
| 4 layers, 64 and 64, skip and norm, 9.4 M FLOPs | `rnn-eprop-stack-skip` `l4-1k-f64-skip-norm` | 2.326 | 2.152 | 1.940 |
| 6 layers reading 32 and 128, 16.7 M FLOPs | `rnn-eprop-stack-decay` `l6-1k-f32-fb128-lr3e-4-d1m` | 2.210 | 2.032 | 1.840 |
| 6 layers reading 64 and 64, 13.5 M FLOPs | `rnn-eprop-stack-decay` `l6-1k-f64-lr3e-4-d1m` | 2.319 | 2.118 | 1.910 |

## The threshold

0.005 bits a byte. Three seeds of `sparse4k` give 2.439, 2.440, 2.440 at 10 MB and 2.173 to 2.175 at 100 MB; two
seeds of a gated config differ by 0.001 at 10 MB. So seeds move a score by about 0.001, and 0.005 is five times
that. A difference under the threshold is `level`, not a win: drop, or rerun with a second seed if it matters.

At 1024 units seeds move more: three seeds of `sparse1k` give 2.565, 2.571, 2.576 at 10 MB. There, a difference
under 0.02 needs a second seed before it counts.

## The GPUs

- No GPU of ours stands idle. The queue always holds more lines than there are GPUs free: the next idea's batch
  first, then second seeds and controls at the next rung as backlog. A freed GPU takes the first line.
- A run may be started with rung 2's length. It is judged at 10 MB as rung 1 and stopped there if it loses; if it
  passes it runs on without a restart.
- A new submission is built on the fastest version of its parent (the recorded, `-fast` ones), never the slow one.
- At least two thirds of the GPUs on rungs 1 and 2; at most a third on rungs 3 and 4.
- A new idea starts with at most 4 configs on rung 1. More only after one of them has won.
- enwik9 first. babylm is rung 3 and nothing else.

## What a verdict needs

The two numbers at the same byte count, the FLOPs a byte of both, the seeds, and the rung. Written in the ledger
before anything is promoted.
