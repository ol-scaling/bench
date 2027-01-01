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

In progress (26 Dec). enwik9, seed 0 unless said, against the one-step control `rnn-bptt-lstm-vocab-graph-norm`
`c512-fast-h20-lr2e-3-s2e4-norm` (32.0 M FLOPs a byte; 1.3984 at 100 MB). Two steps cost 44.7 M.

- At 100 MB: `p2-a4e6-sh4` (second step from about 11 MB) 1.3928, seed 1 1.3934 against the control's seed 1 at
  1.3989; `p2-a4e6-sh8` 1.3928; `p2-a8e6-sh4` (from about 22 MB) 1.3958; `p2-a0-sh0` (from the first byte, not
  softened) 1.3970.
- Two steps are the sweet spot: three, four and six steps are within 0.001 of two at equal places.
- The take-over costs 0.01 to 0.02 a byte on its first slice, is paid back within about 10 MB of text, and from
  there the run is ahead of the control by more on every slice (`p2-a4e6-sh4`: -0.0095 a byte on 79-89 MB).
- A second seed of `p2-a4e6-sh4` against the control's second seed shows the same.
- The softened start matters: without it (`sh0`) the take-over costs three times as much.
- Earlier is better, down to about 0.6 MB: `p2-a1e6-sh8` (from about 2.8 MB) 1.3889 at 100 MB, seed 1 1.3897
  (0.0094 and 0.0092 ahead of the control's two seeds); `p2-a2e5-sh8` (from about 0.6 MB) 1.4299 at 63.1 MB
  against the control's 1.4413; `p2-a2e4-sh8` (from about 60 KB) no better than that, stopped at 17.8 MB.
- Three steps from 11 MB (`p3-a4e6-sh4`, 57.4 M) 1.3920 at 100 MB: 0.0008 better than two for 28% more FLOPs.
- More steps cost more at the take-over (first slice: 0.017 two, 0.019 three, 0.025 four, 0.032 six); three steps
  are level with two at 50 MB.
- Not shown yet: that this beats the same FLOPs spent on width. Between 3 x 512 (32.0 M, 1.3984) and 3 x 1024
  (92.9 M, 1.3681) a straight line in log FLOPs gives about 1.389 at 44.7 M, which the take-over at 2.8 MB
  equals. The measured control 3 x 640 (44.5 M) ends at 1.3883 (seed 1: 1.3886): level with the take-over at
  2.8 MB (1.3889, 1.3897) within the spread of seeds. At 3 x 512 the loop is as good as width at the same FLOPs,
  not better.
- Three steps from 2.8 MB (`p3-a1e6-sh8`, 57.4 M) 1.3877; from 11 MB with `sh8` 1.3918.
- babylm, 100 MB: `p2-a1e6-sh8` 1.0118 against the control's 1.0176.
- The take-over at 0.6 MB (`p2-a2e5-sh8`) ends at 1.3867 at 100 MB, seed 1 1.3884 (controls 1.3984, 1.3989):
  over two seeds level with 3 x 640 (1.3883, 1.3886). Four steps from 11 MB 1.3920, the same as three.
- On 3 x 1024 (control 1.3681 at 92.9 M) the loop costs about 130 M (an estimate) and ends at 1.3609 taking over
  at 11 MB and at 1.3552 taking over at 2.8 MB, seed 0. The same FLOPs spent otherwise: 4 x 1024 (127.7 M)
  1.3684, 6 x 768 (124.1 M) 1.3719, and the line between 3 x 1024 and 3 x 1536 (182.7 M, 1.3537) about 1.361.
  Here the loop is ahead of depth and of width at equal FLOPs, on one seed.
- On wider stacks the gain over the same width without the loop does not shrink. At 100 MB, taking over at
  0.6 MB: 3 x 640 1.3778 against 1.3883 (seed 1: 1.3768 against 1.3886); 3 x 1024 1.3551 against 1.3681
  (seed 1: 1.3546 against 1.3672); the take-over at 2.8 MB gave 1.3552 and, on seed 1, 1.3586, so 0.6 MB is the
  steadier start. 3 x 1536 1.3400 against 1.3537 (seed 1: 1.3398 against 1.3538), below the best one-step
  score (3 x 2048, 1.3463) at about the same cost (296 M against 301.5 M). 3 x 2048 1.3303 against 1.3463
  (503.3 M against 301.5 M), the best score of the line. Three steps on 3 x 1024 (194.0 M): 1.3518, 0.0033
  better than two. In flight (28 Dec 04:25): 3 x 2048 seed 1 0.016 ahead at 79.4 MB, 3 x 3072 at 35.5 MB.
  3 x 3072 with two steps (30 Dec): 1.3243 against 1.3408 for one step (1080.2 M against 625.9 M); seed 2: 1.3231.
- Where the loop starts, at 10 MB on 3 x 512, lead over the control. enwik9: from the first byte (softened)
  0.0030, from 60 KB 0.0081, from 0.6 MB 0.0087. babylm: 0.0038, 0.0038, 0.0047. So a short delay matters on
  enwik9 and hardly on babylm. babylm at 100 MB from 0.6 MB: 1.0105 against 1.0176; on 3 x 1024,
  0.9967 against 1.0045.
- A third step adds little: on 3 x 512 at 100 MB 1.3855 against 1.3867 for two steps (57.4 M against 44.7 M).
- Layers by steps at width 512, enwik9, bits per byte at 31.6 MB, the loop from 0.6 MB (27 Dec):

  | layers | one step | two steps | three steps |
  |---|---|---|---|
  | 1 | 1.6098 | 1.5886 | 1.5816 |
  | 2 | 1.5377 | 1.5236 | 1.5204 |
  | 3 | 1.5169 | 1.5064 | 1.5050 |
  | 4 | 1.5107 (seed 1: 1.5113) | 1.5023 (seed 1: 1.5020) | 1.5009 |
  | 6 | 1.5187 | 1.5095 | 1.5083 |

  The second step's gain falls with depth (0.021, 0.014, 0.011, 0.008, 0.009) and the third step's with it (0.007,
  0.003, 0.001, 0.001). At equal layer passes the stack with more layers of its own is ahead up to 4 layers
  (2 layers against 1 x 2: 0.051; 4 layers against 2 x 2: 0.013) and behind at 6 (3 x 2 ahead of 6 layers by
  0.012, down from 0.036 at 10 MB). At width 1024 the fourth layer does not pay by 32 MB: 4 x 1024 with two steps
  1.4944 against 1.4879 for 3 x 1024 with two steps.
- The grid at 100 MB, enwik9, so far (28 Dec): 4 x 512 with three steps 1.3749 (79.2 M),
  against 1.3868 for 4 x 512 one step, 1.3758 for two steps (61.4 M) and 1.3867 for 3 x 512 two steps;
  2 x 512 with two steps 1.4104 (28.0 M), behind 3 x 512 one step (1.3984, 32.0 M); 6 x 512 one step 1.3810
  (66.8 M), now ahead of 4 x 512 one step, so depth past four layers pays later than 32 MB; 6 x 512 with two
  steps 1.3722 (94.8 M) and with three steps 1.3711 (122.7 M), the best at width 512; 4 x 512 with two steps,
  seed 1: 1.3766 against 1.3891 for one step; 3 x 1024 with three steps, seed 1: 1.3520.
  The loop on 3 x 2048, seed 1: 1.3344 against 1.3509. 6 x 512 with two steps, seed 1: 1.3698.
  6 x 512 with three steps, seed 1: 1.3696 (seed 0: 1.3711), so no gain from a third step at six layers.
- The number of steps (30 Dec). On 3 x 512 at 31.6 MB: one step 1.5169, two 1.5064, three 1.5050, four 1.5045,
  eight 1.5042, sixteen 1.5048 (1 Jan, 223.0 M FLOPs); 32 steps level with four at 3.16 MB. On 3 x 1024 at
  31.6 MB, means of two seeds: two 1.4879, three 1.4854, four 1.4848. On 3 x 2048 at 31.6 MB: two 1.4814, three
  1.4783, four 1.4786. Steps past three add nothing, within the seeds' spread. Read off the checkpoints: with
  `shut` 8 the later steps' flags stay where they start (forget gate 0.99, in gate 0.001, after 100 MB too),
  so a later step leaves the cell memory alone and changes only the out gate; the outputs still move by 0.3
  to 0.6 a step, so the state has not settled. The later steps re-read one memory and cannot write to it.
  Letting them write from the start does not help (31 Dec): at 10 MB eight steps read 1.6591 with `shut` 4 and
  1.6711 with `shut` 2 against 1.6541 with `shut` 8; four steps with `shut` 2 read 1.6628 against 1.6540. In
  those checkpoints the in gates' flags have moved further shut than they started (from -2 to about -2.5,
  from -4 to about -4.3) and the forget flags have not moved: training closes the later steps' writes.
  The loop on 3 x 1536, seed 2 (second cluster): 1.3422. The loop on 3 x 2048, seed 2 (second cluster): 1.3318.
  3 x 1536 with three steps (410.0 M): 1.3364 against 1.3400 for two steps.
  3 x 2048 with three steps (705.2 M): 1.3268 against 1.3303 for two steps, the best score so far (30 Dec).
  At 100 MB (31 Dec): 3 x 4096 with two steps, seed 1 (1872.4 M): 1.3228 against 1.3392 for one step; level
  with 3 x 3072 with two steps (1.3243 / 1.3231), so width past 3072 adds nothing with the loop either.
  3 x 512 with four steps (70.1 M): 1.3850 against 1.3855 for three and 1.3867 for two. 3 x 1536 with three
  steps, seed 1: 1.3372. The loop on 4 x 1024, seed 2: 1.3523.
  At 31.6 MB (31 Dec): 3 x 3072 with three steps 1.4842 / 1.4830 (seeds 0, 1) against 1.4879 / 1.4869 for two;
  3 x 512 on seed 1: one step 1.5188, two 1.5091, three 1.5075, four 1.5071, eight 1.5064.
  The window of 10 with two steps on 3 x 2048: 1.4766 / 1.4776 at 31.6 MB against 1.4814 / 1.4884 / 1.4831 for
  the window of 20. That lead is early only: on 3 x 2048 (seed 0) the window of 10 is 0.066 ahead at 3.2 MB,
  0.005 at 31.6 MB, level at 42 MB and 0.011 behind at 89 MB; on 3 x 3072 its lead falls the same way (0.109 at
  3.2 MB, 0.014 at 31.6 MB, 0.011 at 35.5 MB). The window of 10 is closed.
  The loop on 4 x 1024, seed 1: 1.3487 (seed 0: 1.3563), the widest spread between two seeds so far.
  The loop on 4 x 1536 (411.3 M): 1.3360 against 1.3400 for 3 x 1536; a fourth layer and a third step cost and
  gain the same there (three steps on 3 x 1536: 410.0 M, 1.3364). Seed 1 on 4 x 1536 (31 Dec): 1.3339, so the
  mean of two seeds is 1.3350 against 1.3407 for 3 x 1536 (three seeds): the fourth layer adds 0.006.
  Three steps on 4 x 1536 (1 Jan, 570.4 M), seed 0: 1.3332, so the third step adds 0.0028 on four layers as it
  does on three. Eight steps on 3 x 512 at 100 MB (1 Jan, 120.9 M): 1.3845 against 1.3850 for four.
- What the later step does (28 Dec, from the checkpoints): with `shut` 8 or 4 its flags stay where they start
  through 100 MB (forget about +8, in about -8 on every layer; no cell's in part above -2), so the later step
  never writes to the cell state. It only reads the state again, with the layer below already moved on, and
  gives a new output. A third such step has little left to add. With `shut` 0 from the first byte the flags end
  open and the score is worse (1.3970). From 0.6 MB on 3 x 512, against `shut` 8 at the same bytes: `shut` 2
  is 0.0039 behind at 10 MB and 0.0028 at 25 MB, `shut` 0 0.0113 and 0.0082; both stopped at 25 MB. A second
  step that can write to the cell does not beat one that cannot.
- babylm at 100 MB, the loop on 3 x 1536 (28 Dec): 0.9897 against 0.9974 for one step (296.3 M FLOPs).
  The loop on 3 x 2048 (29 Dec): 0.9834 against 0.9924 for one step.
- The same grid on babylm at 31.6 MB (28 Dec), the same picture: 4 layers best, a third step adds 0.001 to 0.004.

  | layers | one step | two steps | three steps |
  |---|---|---|---|
  | 1 | 1.1267 | 1.1151 | 1.1108 |
  | 2 | 1.0859 | 1.0775 | 1.0755 |
  | 3 | 1.0748 | 1.0687 | 1.0671 |
  | 4 | 1.0732 | 1.0678 | 1.0664 |
  | 6 | 1.0759 | 1.0699 | 1.0695 |

- The steps by width at 100 MB (enwik9, 3 layers, means over the seeds run, 31 Dec). The gain of the second
  step grows with the width; the third's is 0.002 to 0.004 at every width (at 2048 it read 0.0054 on one seed and
  0.0032 with the second, 1 Jan: seed 1 three steps 1.3311 against 1.3344 for two; seed 0 1.3268 against 1.3303):

  | cells | one step | two | three | four | gain of the 2nd | of the 3rd |
  |---|---|---|---|---|---|---|
  | 512 | 1.3987 | 1.3882 | 1.3863 | 1.3855 | 0.0105 | 0.0019 |
  | 640 | 1.3885 | 1.3773 | | | 0.0112 | |
  | 1024 | 1.3673 | 1.3549 | 1.3519 | | 0.0124 | 0.0030 |
  | 1536 | 1.3538 | 1.3407 | 1.3368 | | 0.0131 | 0.0039 |
  | 2048 | 1.3486 | 1.3322 | 1.3290 | | 0.0164 | 0.0032 |
  | 3072 | 1.3408 | 1.3237 | | | 0.0171 | |
  | 4096 | 1.3392 | 1.3228 | | | 0.0164 | |

  Seeds: three for two steps at 512, 1536, 2048 and three steps at 512; two for most others; one for 3072 and
  4096 one step. Two seeds of one setting differ by up to 0.005. At equal work the steps and the
  width trade about evenly (3 x 1024 two steps, 143 M FLOPs: 1.3549; 3 x 1536 one step, 183 M: 1.3538).

- Prior work with the same pattern on transformers: Miles (2026), "Weight-tied looped depth for data-constrained
  pretraining": a second pass over the stack pays on a fixed small corpus, a third hardly.
