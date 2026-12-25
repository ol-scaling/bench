# rnn-bptt-lstm-vocab-graph-norm-gain

**Parent:** `rnn-bptt-lstm-vocab-graph-norm` (the recorded token LSTM stack with layer normalization on what goes
into the gates; with `gain` 1, the default, this is the parent to the bit).

**Idea.** The parent's normalization keeps wide nets sound at the full rate, and pays at the start: at 1 MB it is
0.08 behind at 3 layers of 1024, 0.17 behind at 6 layers of 768 and 0.30 behind at 6 layers of 1024, and at 6
layers of 768 it is still 0.010 behind at 20 MB. With the gains at 1 what goes into every gate and tanh has
spread 1 from the first token, where a good part of the cells sit off the middle and pass little gradient; the
net without normalization starts with small sums. Cooijmans et al. 2016 ("Recurrent Batch Normalization",
section 4) found the same for batch normalization in an LSTM and start the gain at 0.1 (0.01 was unstable for
them). Here `gain` is that start, for all four parts of every layer. Nothing else changes.

**Hypothesis.** With `gain` 0.1 the first MB of 6 layers of 768 is within 0.05 of the net without normalization
(the parent: 0.17 behind), and at 10 MB it is level or ahead (the parent: 0.010 behind), with the soundness
kept. If the start stays as slow, the gain is not what holds it back (the normalization's own gradient, or the
gains' rate, are what is left).

**Control.** `rnn-bptt-lstm-vocab-graph-norm` `c768-l6-fast-h20-norm` (1e-3, gain 1: 2.4036, 1.9742, 1.7128 at
1, 3.16, 10 MB) and `c1024-fast-h20-norm` (2.2342, 1.9166, 1.6922); the half rate without normalization,
`rnn-bptt-lstm-vocab-graph-overlap` `c768-l6-fast-h20-lr5e-4` (2.2309, 1.9440, 1.7032; 1.3814 at 100 MB, 124.0 M
FLOPs) and `c1024-fast-h20-lr5e-4` (1.9412, 1.7075; 1.4041). The FLOPs are the parent's.

**Configs.** `c768-l6-fast-h20-norm-g0.1`, `c768-l6-fast-h20-norm-g0.3`, `c1024-fast-h20-norm-g0.1`.

**Checks.** With `gain` 1: the parent's losses to the bit (plain and with the fast weights), and without `norm`
too. With `gain` 0.1: the gradient of a first change (2 and 3 layers) equals autograd's on the same net written
with `torch.nn.functional.layer_norm`, to 1e-15 in double precision, for every weight. Type-checked.

## Outcome

Open (22 Dec, enwik9, seed 0). First points of `c768-l6-fast-h20-norm-g0.1` (124 M FLOPs), with the leads over
the parent (gains from 1) and over the half rate without normalization:

| MB | Score | Over gains from 1 | Over the half rate |
|---|---|---|---|
| 1 | 2.0659 | 0.338 | 0.165 |
| 3.16 | 1.8615 | 0.113 | 0.083 |
| 8.9 | 1.6917 | 0.042 | 0.033 |

The first MB's part of the hypothesis holds with room: the start is not 0.05 behind the net without
normalization but 0.165 ahead of it. The lead shrinks as the run goes, as every fast start's has. Added on the
strength of this, config files only: the falling rate of `-sched` on top (`settle` 6e4, the winner there),
`c768-l6-fast-h20-norm-g0.1-s6e4` and `c1024-fast-h20-norm-g0.1-s6e4`.

22 Dec, 12:35. The second part of the hypothesis fails for `c768-l6-fast-h20-norm-g0.1`: 1.6753 at 10 MB
(0.028 ahead of the half rate without normalization), 1.5529 at 25 MB (0.001 ahead, and 0.012 ahead of gains
from 1, from 0.038). The run joins the gains-from-1 curve, which sits 0.011 behind the half rate: where the
gains start changes the first MB, not where the net ends up. Stopped at 25 MB. Still running: 3 x 1024 with
gains from 0.1 (1.6911 at 8.9 MB, 0.037 ahead of the half rate), gains from 0.3, and the two with the falling
rate.

22 Dec, 21:15. The same at 3 x 1024: `c1024-fast-h20-norm-g0.1` 1.6747 at 10 MB, level with gains from 1 by
28 MB (1.5418 against 1.5434): stopped. Gains from 0.3 on 6 x 768: 1.8843, 1.6813 at 3.16, 10 MB, between the
two: stopped at 11 MB. So without the falling rate the gains' start buys the first 20 MB and nothing after.
With the falling rate (`settle` 6e4), rung 1 against the `-sched` controls of the same shape:

| config | 3.16 MB | 10 MB | lead at 3.16, 10 MB | projected |
|---|---|---|---|---|
| `c1024-fast-h20-norm-g0.1-s6e4` | 1.8582 | 1.6629 | +0.039, +0.016 | -0.030 |
| the same, seed 1 | 1.8623 | 1.6648 | +0.028, +0.010 | -0.026 |
| `c768-l6-fast-h20-norm-g0.1-s6e4` | 1.8551 | 1.6603 | +0.058, +0.023 | -0.046 |

The projection fails by the rule, as it does for every fast start (the lead is largest at the start by
design); they are kept while ahead of their controls: 3 x 1024 is 1.4247 at 63 MB, 6 x 768 1.4585 at 45 MB.
At equal bytes both are 0.005 to 0.009 behind `-norm` `c1024-fast-h20-lr2e-3-s2e4-norm` (gains from 1, the
rate falling from 2e-3), which is the recipe to beat.

23 Dec, 01:35. `c1024-fast-h20-norm-g0.1-s6e4` ends 100 MB at 1.3756 against its control's 1.3809 (+0.005)
and 1.3681 for the recipe to beat (-0.008). `c768-l6-fast-h20-norm-g0.1-s6e4` was stopped at 50 MB, level
with its control (1.4449 against 1.4439).
