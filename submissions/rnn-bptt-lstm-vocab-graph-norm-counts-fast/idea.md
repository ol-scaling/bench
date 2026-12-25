# rnn-bptt-lstm-vocab-graph-norm-counts-fast

**Parent:** `rnn-bptt-lstm-vocab-graph-norm-counts` (the normalized token LSTM stack with count tables of
orders 1 to 4 beside it).

**Idea.** The same method, run faster. Nothing new is computed. In the parent a token with counts took about
1.15 ms more than one without (measured on a shared GPU at 3 x 1024: 2.49 ms without, 3.63 ms with): 0.36 ms
counting, 0.13 ms reading, 0.85 ms putting the experts' scores together on the GPU in some twenty small
operations. Here:

- the tables of the orders over 1 are flat typed views of plain bytes, read and written a number at a time
  (the tensors that the state saves are views of the same memory);
- the experts' scores are put together on the CPU, from copies of trust and a that are refreshed at each change
  of the weights, and go to the device with what was read in one piece: one transfer, one addition and one
  assignment a token on the GPU.

**Hypothesis.** The counts' extra time falls from about 1.15 ms a token to under 0.4 ms, and the scores are the
parent's up to rounding.

**Control.** The parent, same configs: `c1024-fast-h20-lr2e-3-s2e4-norm-n4` (1.8437, 1.6310 at 3.16, 10 MB).

**Configs.** The parent's: `c1024-fast-h20-lr2e-3-s2e4-norm-n4`, `c768-fast-h20-lr2e-3-s2e4-norm-n4`,
`c512-fast-h20-lr2e-3-s2e4-norm-n4`.

**Checks.** On the CPU against the parent, 6000 tokens, 32 cells, the whole recipe: with `counts` 0 and 1 the
losses are the parent's to the bit; with `counts` 4 the tables are equal entry by entry, and in double
precision the losses differ by at most 4e-6 and trust and log a by 2e-9 (the experts' sum is taken in another
order; in single precision the same rounding grows to 0.013% of the summed loss). A state saved and loaded
gives the same scores. cost() is the parent's.

Added 23 Dec: `c768-l6-fast-h20-s6e4-n4`, counts on the line's best net (`-sched` `c768-l6-fast-h20-s6e4`,
6 x 768 without normalization: 1.9130, 1.6836, 1.3663); and, to see which orders the gain comes from,
`c768-fast-h20-lr2e-3-s2e4-norm-n2` (orders 1 and 2) and `-n6` (orders 1 to 6) beside `-n4`.

Added 23 Dec, later: `c2048-fast-h20-s6e4-norm-n4`, counts beside the widest net (control `-norm`
`c2048-fast-h20-s6e4-norm`: 1.9553, 1.6860). And the tables' memory, which the FLOPs do not count: at the
default 2^20 places an order the tables hold about 400 MB (340 MB for orders 2 to 4, 67 MB for order 1).
`c512-fast-h20-lr2e-3-s2e4-norm-n4-r18` has 2^18 places (about 150 MB in all) and `-r16` 2^16 (about 90 MB),
against `c512-fast-h20-lr2e-3-s2e4-norm-n4` (1.8254, 1.6301, 1.3694) and no counts (1.8639, 1.6648, 1.3984).
Fewer places means more contexts thrown out; the question is how much of the gain the memory buys.

## Outcome

Speed, 3 x 1024 on a shared GPU: 2.36 ms a token without counts, 3.63 with the parent's counting, 2.95 here: the
counts' extra time fell from about 1.27 ms to 0.59 ms.

23 Dec, rung 1 (enwik9, seed 0), 3 x 768, 58.8 M FLOPs (the tables' 400 MB are not in that number):

| MB | with counts (`-n4`) | without | lead |
|---|---|---|---|
| 1 | 2.0746 | 2.1233 | +0.049 |
| 3.16 | 1.8341 | 1.8724 | +0.038 |
| 10 | 1.6292 | 1.6614 | +0.032 |
| 22.4 | 1.5158 | 1.5438 | +0.028 |

Projected +0.020 at 100 MB: passed, the run goes on.

23 Dec, rung 2: 3 x 768 with counts ends 100 MB at 1.3577 against 1.3791 without (+0.021, the projection was
+0.020), at the same 58.8 M FLOPs and with 400 MB of tables that the FLOPs do not count. It is under every net
without counts that has finished 100 MB (the best, 6 x 768 at 124.0 M FLOPs, has 1.3663). Seed 1 at 3.16 / 10 MB:
1.8378 / 1.6318 against 1.8749 / 1.6633. babylm is queued for both.

The orders, 3 x 768 at 3.16 / 10 MB: orders 1 to 2 1.8498 / 1.6474 (fails against no counts, projected -0.003),
orders 1 to 4 1.8341 / 1.6292, orders 1 to 6 1.8315 / 1.6261 (+0.003 on orders 1 to 4, projected +0.004, under
the bar). Orders 1 to 4 stay.

24 Dec, by width at 100 MB (seed 0; every score with counts carries about 400 MB of tables that the FLOPs do
not count):

| net | FLOPs | with counts | without | lead |
|---|---|---|---|---|
| 3 x 512 | 32.0 M | 1.3694 | 1.3984 | +0.029 |
| 3 x 768 | 58.8 M | 1.3577 | 1.3791 | +0.021 |
| 3 x 1024 (run in the parent, `-norm-counts`) | 92.9 M | 1.3491 | 1.3681 | +0.019 |

The lead shrinks as the net grows, slowly. The best net without counts, 3 x 2048 (`s6e4-norm`, 301.5 M), ends
at 1.3463, so counts on 3 x 1024 come within 0.003 of it at a third of the FLOPs. Counts beside 3 x 2048 at
3.16 / 10 MB: 1.9147 / 1.6573 against 1.9553 / 1.6860 (+0.041, +0.029, projected +0.0049, a hair under the
bar; kept running, +0.022 at 22.4 MB). Counts on 6 x 768 (`s6e4`), 3.16 / 10 MB 1.8560 / 1.6428 against 1.9130 /
1.6836; seed 1 1.8692 / 1.6512 against 1.9087 / 1.6839 (projected +0.019). Counts beside 3 x 1536
(`c1536-fast-h20-lr2e-3-s2e4-norm-n4`) start on 24 Dec.

The tables' size, 3 x 512 at 3.16 / 10 MB (the usual 2^20 places an order: 1.8254 / 1.6301; no counts:
1.8639 / 1.6648): a sixteenth of the places (`-r16`, about 90 MB) 1.8360 / 1.6469 fails
against no counts and was stopped; a quarter (`-r18`, about 150 MB) 1.8276 / 1.6366 passes, and is 0.010 behind
the usual tables at 50 MB; four times the places (`-r22`, about 1.4 GB) 1.8249 / 1.6279, projected +0.0056 on the
usual tables, just over the bar.
