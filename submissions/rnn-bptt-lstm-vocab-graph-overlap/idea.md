# rnn-bptt-lstm-vocab-graph-overlap

**Parent:** `rnn-bptt-lstm-vocab-graph-clip` (the recorded LSTM on tokens, with the clipping).

**Idea.** In the parent one number, `horizon`, sets two things: how often the weights change (once a window) and
how far a loss is carried back (to the window's first token: between 0 and horizon - 1 tokens, by where the
token falls; 4.5 on average at 10). Here they are two numbers. The weights change every `stride` tokens, by the
gradient of the losses of those `stride` newest tokens alone, carried back through the last `horizon` tokens:
every loss reaches between horizon - stride and horizon - 1 tokens back. Each token's loss is still counted
once: nothing is learned from twice (that would be replay). This is truncated backpropagation through time with
its two lengths apart, BPTT(h; h') of Williams and Peng 1990, written from that description.

The window is a ring of `horizon` places; the pass back goes round it from the newest, one recording for each
place the ring can start at. What the older tokens left behind is used as it stands, so the gradient through
them is that of weights up to horizon / stride - 1 changes old. The pass back and W's gradient cost
horizon / stride times the parent's; the products with the scores' weights, which are most of the cost at 4096
tokens, are not repeated.

**What is known.** On bytes (`rnn-bptt-lstm`, 90 cells) a window of 20 is level with 10 at 10 MB and 0.030 ahead
at 100 MB. On tokens (`rnn-bptt-lstm-vocab`, 90 cells, 10 MB) windows of 5, 10, 20 give 1.862, 1.841, 1.856:
there a longer window also means fewer changes. Changing on one window in two costs 0.16 bits at 10 MB on bytes.

**Hypothesis.** Credit and the count of changes both matter, and the parent trades one for the other. With the
changes kept at one in 10 tokens and the credit doubled (`c256-h20-s10`) the score is 0.01 to 0.03 under the
control at 10 to 30 MB, the gain growing with the data read. It fails if it is under 0.005 at 10 MB and not
growing by the ladder's projection. At matched FLOPs it has to beat what width buys: 256 to 512 cells is 2.6
times the FLOPs for 0.036.

**Control.** `c256-h10`: the parent's rule (stride = horizon = 10) at 256 cells with `clip` 5, 12.5 M FLOPs
(`rnn-bptt-lstm-vocab-graph` `c256` without clipping: 1.9116 at 3.16 MB, 1.7602 at 10 MB).

**Configs.** 256 cells, 3 layers, lr 1e-3, `clip` 5, no fast weights.

- `c256-h20-s10`: 14.6 M FLOPs. Credit 10 to 19 back, a change every 10 tokens.
- `c256-h20`: 11.6 M. Windows of 20 that do not overlap: credit 0 to 19, a change every 20 tokens.
- `c256-h20-s5`: 20.7 M. Credit 15 to 19 back, a change every 5 tokens.

**Checks.** With `stride` 0 or equal to `horizon`: the parent's losses to the bit, with and without the fast
part and the clipping (6000 tokens). The overlapped gradient against autograd (weights held still, the size of
every weight's gradient read from the mean squares after one change): horizon 12 with stride 4 at two places of
the ring, 20 with 10, and 8 with 8: the worst difference is 5e-7 of the largest gradient.

## Outcome

Enwik9, seed 0, 256 cells (19 Dec), bits a byte, and the lead over the control in brackets.

| Config | FLOPs | 3.16 MB | 10 MB | 20 MB | 31.6 MB |
|---|---|---|---|---|---|
| `c256-h10` (control) | 12.5 M | 1.9122 | 1.7607 | 1.6979 | 1.6673 |
| `c256-h20-s10` | 14.6 M | 1.9014 (0.011) | 1.7457 (0.015) | 1.6794 (0.019) | 1.6467 (0.021) |
| `c256-h20` | 11.6 M | 1.9327 (-0.021) | 1.7593 (0.001) | 1.6840 (0.014) | 1.6455 (0.022) |
| `c256-h20-s5` | 20.7 M | 1.8954 (0.017) | 1.7621 (-0.001) | stopped | |

The hypothesis holds for `c256-h20-s10` (0.015 at 10 MB, growing). But the window of 20 without overlap, behind
at first, is level with it by 31.6 MB at 0.8 of its FLOPs and under the control's: past 10 MB the gain is the
longer reach, and the overlap buys only the first megabytes. A change every 5 tokens is ahead for 3 MB and
behind from 10 MB on (stopped, failing the projection): more changes through older states do not pay. Both
windows of 20 run on to 100 MB.

Rung 2, 100 MB: `c256-h10` 1.5952, `c256-h20` **1.5544** (ahead by 0.041, at 11.6 M FLOPs against 12.5 M): the
longer window wins and its lead grows with the data. The overlapped run ends at 1.5722 (ahead by 0.023, flat
since 50 MB): dominated by the plain window of 20, at more FLOPs. A window of 40 (`c256-h40`) starts 0.068
behind, is level at 20 MB and 0.049 ahead at 89 MB, past the window of 20. Under the fast weights the window of
20 (`c256-fast-h20`) is at 1.4999 by 70.8 MB, 0.037 ahead of the fast weights at a window of 10. Running, as
configs here: the windows of 20 and 40 under the fast weights at 256 and 512 cells, 1024 cells at half rate
with a window of 20, and 6 and 12 layers (`c256-l6-fast-h20`, `c256-l12-fast-h20`).
