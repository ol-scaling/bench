# rnn-bptt-lstm-vocab-graph-mult

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded LSTM on tokens with the fast weights, the clipping
and the window apart from the step).

**Idea.** The multiplicative LSTM (Krause, Lu, Murray and Renals 2016, "Multiplicative LSTM for sequence
modelling"; read first). In the parent a token adds a row to the four parts of every cell: it shifts them the
same way whatever the state. Here, with `mult`, a layer's own outputs a token ago reach its cells as
m = r * (h Wm), where r is n numbers the token brings (n more columns of the layer's table) and Wm is n by n:
each token has its own transition from state to state. The paper's m = (Wmx x) * (Wmh h) with a one-hot x is
exactly a row times h Wm, and its gates and new value read x and m, as here. The paper reports it ahead of the
LSTM on enwik8 at equal weights (1.24 bits a character with 46 M weights; 1.08 with dynamic evaluation, which is
learning while predicting, as everything here does).

Not from the paper: the rows start at 1 and Wm as the identity, so the net starts as the parent's function and
departs from it by the gradient (the paper starts both at random). The scaling row has its fast part and its
steps as the table's rows have; Wm as the other matrices.

**The scaling rows' rate.** The first run (`mult_rate` 1, the code before this knob; 1.1 MB, not kept) was
unstable: the loss leapt again and again (6.2 bits a byte over one stretch at 0.5 MB) and stood 1.0 behind the
control at 1 MB. The cause, measured on a small net: a table row seen after a long gap takes a step near
lr / sqrt(1 - beta2) = 100 lr whatever its gradient's size, because its mean square has faded; single steps of
0.94 on a factor that starts at 1, and rows down to -0.48. Added to a part that is harmless (the parent lives
with it); on a factor it is not. So the scaling columns' steps are `mult_rate` times the other columns': 0.1
in the configs (largest single step 0.13 on the same small net), 0.03 as a second setting.

**Cost.** One n by n product a layer, three ways: 4 % more FLOPs at 256 cells and 3 layers (12.7 M against
12.2 M), 7 % at 512.

**Hypothesis.** Ahead of the parent at the same cells and layers by 0.01 or more at 10 MB and by 0.02 or more
at 100 MB: the gain the paper found at equal weights, less what the additive rows and the fast weights already
give (a fast row is itself a token's own change to the transition). A null is possible for that reason.

**Controls.** `rnn-bptt-lstm-vocab-graph-overlap` at the same configs but for `mult`: `c256-fast-h20` (12.2 M
FLOPs: 1.9457 at 3.16 MB, 1.7292 at 10 MB, 1.4723 at 100 MB), `c256-l6-fast-h20` (25.1 M: 1.9666, 1.7287,
1.4378), `c512-fast-h20` (31.9 M: 1.8828, 1.6899, 1.4426).

**Configs.** Fast weights, window 20, clip 5, lr 1e-3, `mult_rate` 0.1: `c256-mult` (12.7 M), `c256-l6-mult`
(26.1 M), `c512-mult` (34.1 M); `c256-mult-r0.03` with `mult_rate` 0.03.

**Checks.** Without `mult`: the parent's losses to the bit, plain and with the fast weights, the clipping and a
step of 5 in a window of 10 (3 layers, 4000 tokens). With it and the weights held still: the parent's losses
exactly (it starts as the same function). The gradient against autograd on a net written as the paper's, the
rows and Wm first moved from their start (1 layer with a window of 5, 3 with 6; the size of every weight's
gradient read from the mean squares after one change with the weights held still): 7e-7 of the largest at
worst, the scaling rows and Wm included.

## Outcome

Enwik9, seed 0, 20 Dec. Unstable as built, with the rows' rate cut too:

| Config | 3.16 MB | 10 MB | Stopped at |
|---|---|---|---|
| the control, `c256-fast-h20` | 1.9457 | 1.7292 | |
| `c256-mult` (`mult_rate` 0.1) | 3.5059 | 3.8088 | 11.2 MB |
| `c256-mult-r0.03` | 5.4811 | | 5.6 MB |

The smaller the rows' rate the worse, so the rows' large steps were not the cause, or not alone. On a small net
(64 cells, 2 layers, 120 kB) nothing breaks down, with or without the rows or Wm held still, but Wm's largest
singular value grows from 1 to between 2.4 and 9.3 as its off-diagonal entries drift. Suspected, not shown: Wm,
a matrix in series with the recurrence, stepped at the same size for every entry. `c256-l6-mult` and
`c512-mult` were not run. Followed up in `rnn-bptt-lstm-vocab-graph-mult-wm` (a rate for Wm): Wm was the cause;
with it slowed or still the net is sound and level with the control. Closed.

