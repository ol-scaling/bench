# rnn-bptt-lstm-vocab-graph-norm-ponder-each

**Parent:** `rnn-bptt-lstm-vocab-graph-norm-ponder` (a fixed count of thinking steps a token; the scores and
the loss after the last step only).

**Why.** The user's question of 24 Dec: with a fixed count of loops, is the same target given to every loop? In
the parent it is not: only the last step is scored. On babylm the parent's 3-layer runs start slower than the
net without thinking (0.024 behind at 1 MB with 2 steps), less so when the window is held at 20 steps in all.

**Idea.** With `each` w the scores are read after every step of a token and each is pulled toward the token
that came, the steps before the last with weight w. The prediction is still the last step's. Then:
- the first step is trained as the plain net is, so thinking should not cost the start;
- every step's state is a prediction that can stand by itself, which is what a varying count of steps, or a
  learned gate over the steps, would need next;
- the last step has only to improve on the one before.

PonderNet's loss (Banino et al. 2021) is the expected loss over the steps under a learned halting distribution;
this is that with fixed weights. The cost: the scores' work is done `ponder` times a token.

**Hypothesis.** With the target on every step the thinking runs start no slower than their controls without
thinking and end 10 MB of babylm ahead of them. If they are level with the parent, the missing targets were not
what held the thinking back.

**Controls,** babylm, 10 MB, the same window and count of steps: `-ponder` `c512-fast-h10-...-p2` and `-p1`,
`c512-fast-h20-...-p2` (1.5084, 1.3518, 1.2089 at 1, 3.16, 10 MB) and the plain net (1.4846, 1.3361, 1.2012),
`c512-fast-h5-...-p4` and `-p1`.

**Configs.** `c512-fast-h10-lr2e-3-s2e4-norm-p2-e1` (64 M FLOPs), `c512-fast-h20-lr2e-3-s2e4-norm-p2-e1`,
`c512-fast-h5-lr2e-3-s2e4-norm-p4-e1`: the parent's configs with `each` 1.

**Checks.** `each` 0 gives the parent's weights to the bit (ponder 2); the step's sign against a finite
difference of the window's loss with every step's term in it (ponder 3, each 0.7): 46 of 48; `harness.check` on
CPU: runs, determinism, resume ok, FLOPs counted 2.03 times the reported (as with every token submission).

## Outcome

Closed at rung 1 (babylm, 10 MB, 3 x 512, seed 0, steps from the first token; 25 Dec). With the target on every
step (`each` 1) the score is a little behind the parent's, where the last step alone is scored:

| window, steps | every step scored | last step scored | no thinking |
|---|---|---|---|
| 10, 2 | 1.1913 | 1.1894 | 1.1855 |
| 20, 2 | 1.2120 | 1.2089 | 1.2012 |
| 5, 4 | 1.1962 | 1.1988 | 1.1857 |

Behind by 0.002 to 0.003 with two steps, ahead by 0.003 with four, and behind the net without thinking in all
three. Not tried: enwik9, and the steps switched on late with shut gates (`-ponder-late`), which is where the
steps came to pay.
