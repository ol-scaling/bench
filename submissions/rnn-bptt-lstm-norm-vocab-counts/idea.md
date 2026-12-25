# rnn-bptt-lstm-norm-vocab-counts

**Parents:** `rnn-bptt-lstm-norm` (the normalised, bounded, dense LSTM with a slow and a fast part to each weight)
and `rnn-bptt-lstm-vocab-counts` (that learner without the normalisation, on the tokens of `rnn-eprop-vocab-cut`
with their rule, with counts beside the net). The code is the union of the two and nothing else. Checked to the
bit over 200 kB: with `norm`, `bound`, `dense` off it is `rnn-bptt-lstm-vocab-counts`; with `vocabulary: 256` it is
`rnn-bptt-lstm-norm`, with and without `decay`. The gradient agrees with autograd to 1e-14 with everything on
(float64, 8 cells, 3 layers); the harness gate passes (runs, determinism, resume; reported / counted FLOPs 0.82 for `a64-n4` over 200 kB, within the gate).

**Question.** Are the pieces additive: tokens with the rule, counts, the fast part with a window of 20, and the
normalised net? And does the normalisation let the token learner be made wide at a rate of 1e-3, where
`rnn-bptt-lstm-vocab-counts` broke down from 512 cells?

**Result: enwik9, 100 MB.** 3 layers, lr 1e-3, a window of 20 tokens, seed 0, one run each. Bits a byte.

| Cells | FLOPs a byte | Without counts (`aN-n0`) | With counts (`aN-n4`) | Counts are worth |
|---|---|---|---|---|
| 64 | 2.43 M | 1.5794 | 1.4739 | 0.105 |
| 90 | 3.56 M | not run | 1.4545 | |
| 180 | 8.15 M | 1.4803 | 1.4207 | 0.060 |
| 256 | 12.84 M | not run | 1.4065 | |
| 512 | 34.14 M | 1.4163 | 1.3839 | 0.032 |
| 1024 | 102.24 M | 1.3988 | 1.3705 | 0.028 |

At 10 MB / 31.6 MB with counts: 64 cells 1.6932 / 1.5689; 180 cells 1.6556 / 1.5247; 512 cells 1.6459 / 1.5016;
1024 cells 1.6552 / 1.4980. Without: 64 cells 1.8089 / 1.6799; 1024 cells 1.7055 / 1.5354.
babylm, 100 MB, 64 cells with counts: 1.0492 (without the normalisation 1.0553).

**Reading.**

- Additive at every width. Against `rnn-bptt-lstm-vocab-counts` at the same cells with everything on (1.4776,
  1.4600, 1.4293, 1.4247 at 64, 90, 180, 256) the normalisation adds 0.004 to 0.018; it adds more as the net
  widens.
- No run broke down at 1e-3, with or without counts. Without the normalisation the 512-cell net at 1e-3 broke
  (without counts) or went through a bad stretch (with), and 1024 cells with a window of 20 broke even at 5e-4.
- What the counts add falls as the net widens: 0.105, 0.060, 0.032, 0.028. A wider net learns more of what the
  counts hold. They are still worth more than doubling the cells at every width here (1024 cells without counts
  1.3988; 512 cells with 1.3839, at a third of the FLOPs).

**What the counts cost that the FLOPs axis does not show.** About 400 MB of tables (64 MB for order 1, 113 MB for
each higher order), read and written 8 V + 30 slots x 3 numbers a token, which is in the reported FLOPs. Every row
above without counts is the same learner with the tables off, so both columns are to be read.

**Not the lowest score of the repo.** `rnn-bptt-lstm-vocab-graph-norm` at 3 x 1024 with a falling rate from 2e-3
ends 100 MB at 1.3681 / 1.3672 without counts, and `rnn-bptt-lstm-vocab-graph-norm-counts` carries this
submission's class `Counts` on that learner. This submission is the join of the two parents on recorded code, with
its own controls.

**Chosen, not derived.** The sizes of the tables (2^20 places of 8 slots, orders 1 to 4), as in the parent, where
the ablations are; `fast_decay` 2e-2 and the window of 20, from `rnn-bptt-lstm-fast`. One seed a size: the parent's
three seeds at 64 cells lay within 0.0011 of each other.
