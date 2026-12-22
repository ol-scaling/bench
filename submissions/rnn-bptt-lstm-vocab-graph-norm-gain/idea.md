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
