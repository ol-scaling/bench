# rnn-bptt-lstm-vocab-graph-trace-fast

**Parent:** `rnn-bptt-lstm-vocab-graph-trace` (the recorded token LSTM with each weight's effect on its cell's
memory carried forward in a trace, for credit beyond the window), which refuses the fast weights.

**Idea.** Both together. The trace was the one change besides the fast weights, the clipping and the window
that gained at 100 MB on its own (256 plain cells, window 20: 1.5394 against 1.5544), and it was never run
with the fast weights, which every run since has. With traces the whole table is stepped at every change, so
the table's fast part is kept as a matrix's is: every row decays and takes its step at every change, and no row
is behind when read. Nothing else changes.

**Hypothesis.** The two gains add in part: at 256 cells, 3 layers, 0.005 to 0.015 ahead of the fast weights
alone at 100 MB (the trace's 0.015 was won where nothing else reached past the window; the fast weights do not
reach past it either, so most of it should stay). At rung 1 the trace was ahead early at 256 plain cells, so a
lead at 10 MB that holds is what to look for.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-fast-h20` (12.2 M FLOPs: 1.9457, 1.7292, 1.4723), and at
matched FLOPs `c256-l4-fast-h20` (16.5 M: 1.9495, 1.7222, 1.4554). For 6 layers `c256-l6-fast-h20` (25.1 M:
1.9666, 1.7287, 1.4378).

**Configs.** The controls' with `trace: true`: `c256-trace-fast-h20` (18.3 M: the whole
table's fast part is stepped too), `c256-l6-trace-fast-h20`.

**Checks.** Without traces, with the fast weights: `-overlap`'s losses to the bit. With traces, without the fast
weights: the parent's to the bit. With both and a fast rate of 1e-12: the parent's within 2e-6. With both: every
row's stamp is the present change. The traces' gradient was checked against autograd in the parent.

## Outcome

Pending.
