# rnn-bptt-lstm-vocab-graph-loop

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded LSTM on tokens with the fast weights, the clipping
and the window apart from the step).

**Idea.** Loops: one layer gone round several times a token, instead of several layers. With `tie`, layers 1 and
up of the parent's stack share their weights (table, W, bias); each turn keeps its own state and reads the turn
before, and the scores read every turn. The work a token is the untied stack's; the weights are fewer (two
layers' worth, whatever the depth). This is the sharing across the depth of a step of the recurrent highway
network (Zilly et al. 2017) and across layers of the universal transformer (Dehghani et al. 2019) and ALBERT
(Lan et al. 2020). What is reported there: at equal weights the tied net does as well or better, at equal depth
and width it loses some. Nothing was found on a tied stack of LSTM layers learning online.

**Why now.** Depth has just been shown to pay on this line: 6 untied layers of 256 cells (25.1 M FLOPs) are
0.034 ahead of 3 at 89 MB and level with 512 cells (31.9 M); 12 are level with 6 by 50 MB. But deep stacks start
slowly (12 layers: 0.110 behind 3 at 3.16 MB), and the stream is read once: weights that are shared get every
turn's gradient, so they may learn sooner.

**Hypothesis.** At equal FLOPs the tied stack is ahead of the untied one early (by 0.01 or more at 3.16 MB with 6
layers, more with 12) and behind it late (by 0.01 to 0.03 at 100 MB), crossing between 10 and 50 MB. If it is
level or ahead at 100 MB, loops are the cheaper depth (in weights and memory) and go wider.

**Controls.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-l6-fast-h20` (25.1 M: 1.9666 at 3.16 MB, 1.7287 at
10 MB) and `c256-l12-fast-h20` (50.8 M: 2.0558, 1.7616); the same configs but for `tie`.

**Configs.** 256 cells, fast weights at 3e-3, window 20, clip 5, lr 1e-3: `c256-l6-tie` (25.1 M), `c256-l12-tie`
(50.8 M).

**Checks.** Without `tie`: the parent's losses to the bit, plain and with the fast weights, the clipping and a
step of 5 in a window of 10 (4 layers, 4000 tokens). With it: the copies of the tied layer equal to the bit after
4000 tokens; the gradient against autograd on a net written with one shared layer (3 layers with a window of 5,
4 with 6; the size of every weight's gradient read from the mean squares after one change with the weights held
still): 6e-7 of the largest at worst.

## Outcome

Rung 1, enwik9, seed 0, 6 layers of 256 cells (25.1 M FLOPs). Bits per byte, and the tied stack's lead:

| MB | tied | untied | lead |
|---|---|---|---|
| 1 | | | +0.032 |
| 3.16 | 1.9632 | 1.9666 | +0.004 |
| 10 | 1.7421 | 1.7287 | -0.014 |
| 11.2 | | | -0.015 |

Projected 0.048 behind at 100 MB: fails, stopped at 11.2 MB. The direction is as guessed (the shared weights
learn sooner and then hold the stack back), but the crossing is at 5 MB, not between 10 and 50. With 12 layers
the early lead is larger and falls as fast: 1.9925 and 1.7607 against the untied 2.0558 and 1.7616 (ahead by
0.19 at 1 MB, 0.063 at 3.16 MB, 0.001 at 10 MB, behind by 0.008 at 12.6 MB): projected 0.124 behind: fails,
stopped. And 12 tied layers are behind 6 tied (0.018 at 11 MB).

So at equal work a token, tying the layers loses on this stream: what it saves is weights, which are not what
is short here. Not tried: the tied stack made wider at the untied one's count of weights.

22 Dec, 21:15. Taken up again at the widths where a 6-layer stack does start slowly, configs only:
`c768-l6-tie-lr5e-4` (124.0 M FLOPs) and `c1024-l6-tie-lr5e-4` (197.2 M), the controls' configs but for `tie`;
controls `rnn-bptt-lstm-vocab-graph-overlap` `c768-l6-fast-h20-lr5e-4` (1.9440, 1.7032 at 3.16, 10 MB; 1.3814
at 100 MB) and `c1024-l6-fast-h20-lr5e-4` (1.9538, 1.7063; 1.3806). Hypothesis: the crossing (5 MB at 256
cells) moves later with width. First numbers, the tied stack's lead at 0.5, 1, 2, 3.16 MB: 768 cells +0.099,
+0.041, +0.008, -0.004; 1024 cells +0.226, +0.107, +0.043 (at 2 MB). At 768 cells the crossing is no later
than at 256.

22 Dec, 22:30. Rung 1, 768 cells: tied 1.9483, 1.7252 at 3.16, 10 MB against the untied 1.9440, 1.7032:
-0.004, -0.022, projected 0.057 behind: fails, stopped. The crossing is near 3 MB: width moves it sooner, not
later. 1024 cells: +0.006 at 5 MB, verdict at 10 MB.

22 Dec, 23:30. Rung 1, 1024 cells: tied 1.9340, 1.7128 against the untied 1.9538, 1.7063: +0.020, -0.007,
projected 0.059 behind: fails, stopped at 11 MB. Closed: at 256, 768 and 1024 cells the tied stack is ahead
for the first 3 to 7 MB and behind after, at equal FLOPs.

