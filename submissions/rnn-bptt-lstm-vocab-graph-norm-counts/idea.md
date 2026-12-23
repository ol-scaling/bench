# rnn-bptt-lstm-vocab-graph-norm-counts

**Parent:** `rnn-bptt-lstm-vocab-graph-norm` (the recorded token LSTM stack with the fast weights, the clipping,
the falling rate and layer normalization). The counts are those of `rnn-bptt-lstm-vocab-counts`, its class
`Counts` taken as it is.

**Idea.** The two lines of work put together. `rnn-bptt-lstm-vocab-counts` keeps how often each token has
followed the last 1 to 4 tokens and adds trust * log(1 + c / a) to the scores, trust and a learned by the loss
(a product of experts with the net; Mikolov et al. 2011 is the nearest published form, a net trained beside an
n-gram model). There the counts are worth 0.105 bits a byte at 64 cells, 0.066 at 256 and 0.049 at 1024 plain
cells, and 512 cells with them end 100 MB at 1.3905 (31 M FLOPs); its wide nets broke down, at 5e-4 too. This
line's recipe (normalization, the rate falling from 2e-3) is what keeps the wide nets sound: 3 x 1024 ends at
1.3681. Here the counts are added to that recipe.

The counting and reading run outside the recorded work, a token at a time on the CPU; the net's passes are the
parent's, untouched. The memory, about 400 MB, is not counted by FLOPs: every score here is to be read beside
the same config without counts.

**Hypothesis.** The counts' gain keeps shrinking with the net's quality but stays positive: 0.02 to 0.04 at
100 MB on 3 x 1024 (so 1.33 to 1.35), more early (0.04 or more at 10 MB), and more on the smaller nets. If the
gain is under 0.01 at 100 MB the net has learned what the counts hold, and they are a start-up aid only.

**Controls.** The same configs without `counts`, in the parent: `c1024-fast-h20-lr2e-3-s2e4-norm` (92.9 M
FLOPs: 1.8835, 1.6627 at 3.16, 10 MB; 1.3681 at 100 MB), `c768-fast-h20-lr2e-3-s2e4-norm` (58.8 M: 1.8724,
1.6614; running), `c512-fast-h20-lr2e-3-s2e4-norm` (running). And `rnn-bptt-lstm-vocab-counts`
`f512-h20-lr5e-4-n4` (1.3905).

**Configs.** The controls' with `counts: 4`: `c1024-fast-h20-lr2e-3-s2e4-norm-n4`,
`c768-fast-h20-lr2e-3-s2e4-norm-n4`, `c512-fast-h20-lr2e-3-s2e4-norm-n4`.

**Checks.** With `counts` 0: the parent's losses to the bit, plain and with the whole recipe. With `counts` 4:
the gradient of trust and of log a over a window equals autograd's to 1e-15 in double precision (the net's scores
held fixed, the experts written again from what the window read); a state saved and loaded gives the same
scores. Trust and log a take Adam's step at the rate of the moment, without a fast part and outside the
clipping (the parent submission gave them both).

## Outcome

23 Dec, rung 1 (enwik9, seed 0, 3 x 1024, 92.9 M FLOPs; the tables' 400 MB are not in that number):

| MB | with counts | without | lead |
|---|---|---|---|
| 1 | 2.1054 | 2.1572 | +0.052 |
| 3.16 | 1.8437 | 1.8835 | +0.040 |
| 10 | 1.6310 | 1.6627 | +0.032 |

Projected +0.016 at 100 MB: passed, the run goes on. The lead shrinks as the net learns, as the hypothesis said.
The run goes at about 62 KB a minute against 110 without counts; `rnn-bptt-lstm-vocab-graph-norm-counts-fast`
is the same method with the counting made faster, and the 768 and 512 cell runs are made there.
