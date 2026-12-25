# rnn-bptt-lstm-vocab-graph-norm-ponder-late

**Parent:** `rnn-bptt-lstm-vocab-graph-norm-ponder` (the recorded token LSTM stack with `ponder` thinking steps
a token), and through it `rnn-bptt-lstm-vocab-graph-norm`, config `c512-fast-h20-lr2e-3-s2e4-norm`.

**Why.** Discussed with the user on 25 Dec. The thinking steps were all judged at 10 MB of babylm and were behind
on 3 layers. But at 10 MB the net is short of data, not of size: wider nets pass 3 x 512 only between 10 and
22 MB (enwik9: 3 x 1024 1.6627 against 1.6648 at 10 MB, 1.5404 against 1.5535 at 22 MB, 1.3681 against 1.3984 at
100 MB). A loop adds computation a token and no weights, so if it is worth anything as capacity it is where the
small net is held back by its size: late. The user: a net has first to predict one token at a time well before
thought can be spent; and showing that doubling the compute buys something late would be of interest by itself.

**Idea.** The parent's net with `ponder` 1 for the first `after` tokens: the control, to the bit. At the first
change of the weights after that, a net with `ponder` 2 takes over with the first one's weights, Adam's mean
squares, fast parts, tokens and state. So that the take-over does not upset what was learned, the second step's
flag starts at `shut` on the forget part and -`shut` on the in part: the step leaves the cell state nearly as
it was and only makes the outputs again. Adam then opens it as far as it helps. For that the flag is added
after the layer normalization here (in the parent it is added before, where a constant over a part's cells is
taken out again by the normalizing).

**Hypothesis.** If the small net is short of computation late, the runs with a late start are ahead of the
control at 100 MB by more than nothing; if as much as width buys at the same FLOPs, they reach about 1.38. If the
second step only makes the path of the gradient longer, they are level or behind, as the steps from the start
were on babylm.

**Control,** enwik9, seed 0: `rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm` (32.0 M FLOPs):
1.6648, 1.5535, 1.5169, 1.4631, 1.3984 at 10, 22.4, 31.6, 50.1, 100 MB. For the FLOPs: 3 x 1024 (92.9 M) 1.3681
at 100 MB; with 2 steps the net costs 44.7 M, where a line between the two sizes gives about 1.39 (1.38 if the
gain of width came with its first FLOPs).

**Configs,** all 3 x 512 with 2 steps: `...-p2-a4e6-sh4` (after 4 M tokens, about 10 MB, shut 4),
`...-p2-a8e6-sh4` (about 20 MB), `...-p2-a4e6-sh0` (about 10 MB, the flag at 0: the take-over not softened) and
`...-p2-a0-sh0` (the steps from the first token). The FLOPs reported are those with the steps on, 44.7 M, from
the first byte: more than was done in the runs with a late start.

**Checks.** Before the take-over the scores are the parent's with `ponder` 1 to the bit (CPU, 304 tokens); a
run stopped and carried on gives the same scores, before the take-over and after it; the flag's step against a
finite difference of the window's loss: 23 of 24 signs. `harness.check`: see the ledger.

## Outcome

Pending.
