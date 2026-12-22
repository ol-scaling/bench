# rnn-bptt-lstm-vocab-graph-skip

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded LSTM on tokens with the fast weights, the clipping
and the window apart from the step).

**Idea.** A skip round each layer above the first. With `skip`, what a layer hands to the one over it is its
outputs added to what it was itself handed, so layer l reads the sum of the outputs of all the layers under it.
These are the residual connections between LSTM layers of Wu et al. 2016 (Google's translation system), which
reports that plain stacks "work well up to 4 layers, barely with 6 layers, and very poorly beyond 8"; Kim et
al. 2017 (residual LSTM) report 10 plain layers worse than 3 and 10 residual ones the best. No weight is added;
the work is n additions a layer more each way. The scores read every layer, as in the parent, so the losses
already reach each layer directly; what the skip adds is a path between layers that no gate or W stands in.

**Why now.** Depth pays on this line (6 layers of 256 cells end 100 MB at 1.4378, 3 at 1.4723) but slows the
start and then stops paying: 12 layers are 0.089 behind 6 at 3.16 MB, 0.033 at 10 MB, and only 0.009 ahead at
79 MB for twice the FLOPs. IDEAS.md asks for exactly this detail before a scaling result is taken as it stands.

**Hypothesis.** With the skip the deep stacks start sooner: 12 layers at least 0.03 ahead of the plain 12 at
3.16 MB and 0.01 at 10 MB; 6 layers level with the plain 6 or a little ahead (within 0.01). If the 12 layers
then lead the 6 by 0.02 or more at 100 MB, depth has more to give than the plain stack showed. On the stack line
(`rnn-eprop-stack-bptt-skip`) a skip with a norm was level with the plain stack at 4 layers: a null here too is
likely enough at 6.

**Controls.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-l6-fast-h20` (25.1 M FLOPs: 1.9666 at 3.16 MB, 1.7287
at 10 MB, 1.4378 at 100 MB) and `c256-l12-fast-h20` (50.8 M: 2.0558, 1.7616); the same configs but for `skip`.

**Configs.** 256 cells, fast weights at 3e-3, window 20, clip 5, lr 1e-3: `c256-l6-skip`, `c256-l12-skip`.

**Checks.** Without `skip`: the parent's losses to the bit, plain and with the fast weights, the clipping and a
step of 5 in a window of 10 (4 layers, 4000 tokens). With 2 layers `skip` changes nothing, to the bit. With it,
the gradient against autograd on a net written with the sums (3 layers with a window of 5, 5 with 6; the size
of every weight's gradient read from the mean squares after one change with the weights held still): 2e-6 of
the largest at worst.

## Outcome

Rung 1, enwik9, seed 0, 12 layers of 256 cells (50.8 M FLOPs). Bits per byte, and the skip's lead:

| MB | skip | plain | lead |
|---|---|---|---|
| 1 | | | +0.136 |
| 3.16 | 1.9941 | 2.0558 | +0.062 |
| 10 | 1.7346 | 1.7616 | +0.027 |
| 12.6 | | | +0.023 |

The deep stack does start sooner, by more than guessed. But the lead falls, and by the ladder's rule it projects
to 0.042 behind at 100 MB: fails, stopped at 12.6 MB. The fall was slowing (0.004 over the last 2.6 MB), so the
rule may be too hard on it here; 6 layers with the skip (`c256-l6-skip`) and 6 of 512 (`c512-l6-skip`) run
next, at half the cost, and say whether the lead survives.

6 layers of 256 cells (25.1 M): 1.9543 and 1.7195 against the plain 1.9666 and 1.7287: ahead by 0.018 at 1 MB,
0.012 at 3.16 MB, 0.009 at 10 MB: projected 0.003 ahead, under the 0.005 the ladder asks: level, stopped at
10 MB. As guessed for 6 layers.

6 layers of 512 cells (`c512-l6-skip`, 66.8 M): 1.8877 and 1.6803 against the plain 1.9167 and 1.6957: ahead by
0.029 at 3.16 MB, 0.015 at 10 MB, 0.010 at 15.8 MB: projected 0.012 behind: fails, stopped at 17 MB.

So the skip gives a sooner start at every size tried and nothing that lasts: closed. The plain stack's slow
start is not what holds depth back at 100 MB.

