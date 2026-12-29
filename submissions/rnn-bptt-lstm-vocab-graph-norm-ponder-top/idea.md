# rnn-bptt-lstm-vocab-graph-norm-ponder-top

**Parent:** `rnn-bptt-lstm-vocab-graph-norm-ponder-late` (the normalized token LSTM stack, a second step of the
whole stack on each token from 0.6 MB on), config `c512-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8`.

**Why.** Asked for by the user on 28 Dec. In the parent's loop a layer on its second step reads its own outputs
of the first step and the layer below's of the second. Nothing goes from the top of the stack back to the
bottom, so the second step cannot use what the top layer made of the token on the first. And the checkpoints
show (ledger, 28 Dec 13:15) that the parent's second step never writes to the cell state: it only makes the
outputs again. So the loop as it stands is a small correction of the outputs, not more depth.

**Idea.** With `feedback`, on a later step of a token the bottom layer also reads the top layer's outputs of the
step before, through a matrix of its own, `down` (n by 4n), added to the bottom layer's four parts before they
are normalized. Two steps of 3 layers are then a path of 6 layers with shared weights. `down` starts at 0, so at
the take-over the net is the parent's; its mean squares start as those of the bottom layer's W. Everything else
is the parent's, to the bit without `feedback`.

**Hypothesis.** If the loop is held back by having no way from the top to the bottom, the runs with `feedback`
are ahead of the parent's at 10 MB and at 100 MB, and a third step, which adds 0.001 in the parent, adds more
here. If the gain of the loop is all in making the outputs again, they are level.

**Control,** enwik9, seed 0: the parent `c512-fast-h20-lr2e-3-s2e4-norm-p2-a2e5-sh8` (44.7 M FLOPs), 1.3867 at
100 MB; one step (`rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm`, 32.0 M) 1.6648 at 10 MB and
1.3984 at 100 MB; the parent with three steps (57.4 M) 1.3855.

**Configs,** all 3 x 512 from 0.6 MB: `...-p2-a2e5-sh8-fb` (the control's settings with `feedback`),
`...-p2-a2e5-sh2-fb` (the later step's flags start at 2, so the cell can be written to; beside the parent's
`-sh2`), `...-p3-a2e5-sh8-fb` (three steps). `...-p2-a2e5-sh8` (no `feedback`) is there for the check against
the parent alone.

**Checks.** Without `feedback` the scores are the parent's to the bit (CPU, 500 tokens, take-over at token 100).
With it they are the parent's until the first change of the weights after the take-over and differ from then
on. The gradient of every weight against autograd, in double precision, one window from a zero state with the
flags, gains and `down` set at random: 3 layers of 6 cells with 2 steps, 2 layers of 5 with 3 steps, 1 layer of
4 with 2 steps, each within 4e-15 of autograd's (relative to the largest entry). A state saved and loaded after
the take-over gives the same scores. `harness.check`: see the ledger.

## Outcome

Rung 1 (28 Dec), enwik9, against the parent at the same bytes, 3.16 and 10 MB:

- `p2-a2e5-sh8-fb`: -0.0001, -0.0001 (1.8583, 1.6560); -0.0004 at 14 MB. Level. Runs on to 100 MB.
- `p2-a2e5-sh2-fb`: +0.0031, +0.0022. Behind, as the parent's `sh2` is. Stopped at 14 MB.
- `p3-a2e5-sh8-fb` against the parent's three steps: -0.0007, -0.0008 (1.8564, 1.6539). Stopped at 10 MB.

No config passes the rung (0.005). So far the way back from the top layer adds nothing to the loop.

At 100 MB (29 Dec), `p2-a2e5-sh8-fb`, seed 0: 1.3850 against 1.3867 for the parent's loop on 3 x 512. A gain
of 0.0017, inside the spread between seeds (about 0.004): level. Not taken further.
