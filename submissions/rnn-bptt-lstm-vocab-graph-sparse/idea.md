# rnn-bptt-lstm-vocab-graph-sparse

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded token LSTM stack: Adam without a first moment, the
fast weights, the clipping, windows of 20 tokens).

**Idea.** Every net of this line is dense: a cell reads every output of its own layer and of the layer under
it, so a layer's work grows with the square of its cells, and width is bought dearly (1024 cells cost 2.9 times
512). Here a cell reads a fixed random `fanin` of its own layer's outputs and as many of the layer under it,
chosen once; its four parts share the inputs and have their own weights. The work of the recurrent part is then
cells times fan-in: four times the cells at a quarter of the fan-in for the same work. This is IDEAS.md's "do
initial sparse connections affect things", on the line that now leads, and the plainest form of it: nothing is
pruned or rewired. The sparse training literature finds large sparse nets ahead of small dense ones at equal
weights, mostly with pruning or rewiring (for recurrent nets: Liu et al. 2021, "Selfish sparse RNN training",
where random regrowth does best); the static random net is their baseline, and is what is tried first here.

What stays dense: the table (a token's row for each cell) and the scores' weights (every cell of every layer
to every token). At 4096 tokens the scores' three products are 24576 a cell and layer each token, as much as a
fan-in of about 600 costs in 3 layers, so they bound what sparsity can save: 2048 cells at a fan-in of 128 cost 84 M FLOPs a
byte, of which 60 M are the scores'.

**Hypothesis.** At matched FLOPs the wider sparse net is ahead at 100 MB, as width has been ahead of depth late:
1024 cells at a fan-in of 256 (49.4 M) ahead of 4 dense layers of 512 (43.5 M, 1.4311), and 2048 cells at 128
(84.3 M) ahead of 3 dense layers of 1024 (92.8 M, 1.4041). Wide nets start slowly, so behind at 3.16 MB and
closing by 10 MB is what a pass looks like. If sparse nets break down late as wide dense ones do, the bound on
the cells' memories (`-cell`) is the next thing to add.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap`: `c512-l4-fast-h20` (43.5 M: 1.8912, 1.6881, 1.4311),
`c512-fast-h20` (31.9 M: 1.8828, 1.6899, 1.4426), `c1024-fast-h20-lr5e-4` (92.8 M: 1.9412, 1.7075, 1.4041).

**Configs.** `c1024-f256-fast-h20-lr5e-4` (49.4 M; the rate of the dense 1024 cells), `c1024-f256-fast-h20`
(1e-3, the rate of 512 cells: a sparse cell's input is no larger than a dense 512's),
`c2048-f128-fast-h20-lr5e-4` (84.3 M).

**Checks.** With `fanin` 0: the parent's losses to the bit, with and without the fast weights. With fan-ins of
3 to 16 on 3 layers of 16 cells, windows of 8, 12 and 20, strides of 4, 8 and 10: every weight's gradient within
7e-7 of autograd's through the sparse net. No cell reads a place twice. Type-checked. The gate passes on CPU
and GPU but for the FLOPs count (1.96 times on CPU; the dense nets count 1.8 to 1.9).

## Outcome

Fails rung 1 at the configs tried (21 Dec, enwik9, seed 0; scores at 3.16 and 10 MB). `c1024-f256-fast-h20`
(1e-3, 49.4 M FLOPs) 1.8986, 1.6952: 0.007 behind 4 dense layers of 512 (43.5 M) at both, projected 0.007
behind. The same at 5e-4 1.9311, 1.7211: 0.040, 0.033 behind. `c2048-f128-fast-h20-lr5e-4` (84.3 M) 1.9909,
1.7652: 0.050, 0.058 behind 3 dense layers of 1024 (92.8 M). All stopped by 12.6 MB, so nothing is known past
that; wide nets start slowly, and the first was neither closing nor falling back. `c1024-f128-fast-h20` (42.2 M)
1.9185, 1.7132: 0.027, 0.025 behind the same 4 layers, so the smaller fan-in is the worse.
`c1024-f512-fast-h20` (63.9 M) was stopped at 20 minutes for its GPU. Closed for graphs fixed at random. Not
tried: rewiring
during the run, a graph that is not uniform at random, and a cheaper layer for the scores, which is most of a
wide sparse net's cost.
