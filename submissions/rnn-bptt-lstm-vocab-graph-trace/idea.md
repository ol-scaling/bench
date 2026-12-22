# rnn-bptt-lstm-vocab-graph-trace

**Parent:** `rnn-bptt-lstm-vocab-graph-clip` (the recorded LSTM on tokens, with the clipping).

**The question** (the user's, 19 Dec): does real-time recurrent learning work on the LSTM that now leads, or
should it be given up? The repo's forward-trace learners (`rnn-eprop`, `rnn-snap` and their stacks) were all on
plain or gated recurrent units and ended far behind this LSTM under backpropagation.

**Idea.** Real-time recurrent learning keeps the derivative of the state by every weight and moves it forward,
so no pass back is needed and credit has no horizon; whole, it is cells times weights numbers. The cut an LSTM
invites is its first learning rule (Hochreiter and Schmidhuber 1997: errors carried along the cell's memory
alone; a diagonal approximation of real-time recurrent learning, of the family of e-prop, Bellec et al. 2020,
and SnAp-1, Menick et al. 2021): one trace a weight, the derivative of its own cell's memory by it,

    trace <- forget gate * trace + (what the weight does to the memory now)

and the gradient is the loss's pull on the memory times the trace. On windows this is: a pass back along the
memory within the window, plus the trace at the window's start times the window's pull on the memory there.
Two settings are built, in one file with the parent:

- `recurrent: false` with `trace: true`: the cut-down real-time recurrent learning and nothing else. Credit
  without limit along the memory, none through the recurrent weights. `horizon` is only how often weights change.
- `recurrent: true` with `trace: true`: the parent's exact gradient within the window, plus the trace term: the
  parent with credit along the memory beyond the window.

**Hypothesis.** The cut-down rule alone (`c256-rtrl`) is behind the parent at 10 MB by more than 0.03: the parent
at a window of 10 already carries credit along the memory and the recurrent weights for up to 9 tokens, and what
the rule adds (memory beyond the window) is worth less than what it drops (the recurrent weights). The traces on
top of the parent (`c256-trace`) are level or ahead by up to 0.01. If `c256-rtrl` is within 0.01 of the parent,
real-time learning is alive on this net and worth its own line; if `c256-trace` is ahead by 0.01 or more, the
traces go on top of everything.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-h10` (the parent's rule, 256 cells, `clip` 5, 12.5 M
FLOPs): 1.9122 at 3.16 MB, 1.7607 at 10 MB.

**Configs.** 256 cells, 3 layers, lr 1e-3, `clip` 5.

- `c256-rtrl`: 20.8 M FLOPs. The cut-down rule, a change every 10 tokens.
- `c256-rtrl-h5`: 29.9 M. The same, a change every 5 tokens.
- `c256-trace`: 20.8 M. The parent's window gradient plus the traces.
- `c256-memory-only`: 12.5 M. Neither: the pass back along the memory alone within the window, no traces. What
  the traces add to it, and what the recurrent weights' credit is worth, are read against this.

The traces cost: one more product a layer, and the table stepped whole (every row has a trace), which is most of
the 8 M added at 4096 tokens. That could be made cheaper; not done before the idea has shown anything.

**Checks.** With `trace: false`, `recurrent: true`: the parent's losses to the bit, with and without the fast
part and the clipping (5000 tokens). The traced gradient against autograd, weights held still, over the whole
history of 200 tokens (the size of every weight's gradient, read from the mean squares after one change). One
layer, `recurrent` false, windows of 5 and 8, against autograd with the outputs fed back cut: every weight to
7e-7 of the largest. One layer, `recurrent` true, against autograd with them cut before the window only: 5e-7.
Two layers: the top layer and the scores' weights to 5e-7; the lower layer differs by 0.14 to 0.22 of its
largest gradient. That is the term left out: what the lower layer did before the window, through the upper
layer's memory. Keeping it needs a trace for every pair of an upper cell and a lower weight.

## Outcome

Rung 1 (19 Dec), enwik9, seed 0, against the control's 1.9122 at 3.16 MB and 1.7607 at 10 MB.

| Config | FLOPs | 3.16 MB | 10 MB | Lead at 3.16, 10, 14.1 MB |
|---|---|---|---|---|
| `c256-rtrl` | 20.8 M | 1.9291 | 1.7720 | -0.017, -0.011, -0.009 |
| `c256-trace` | 20.8 M | 1.9039 | 1.7468 | 0.008, 0.014, 0.016 |

The hypothesis was wrong about the rule alone: with no pass back through time it is 0.011 behind backpropagation
at 10 MB, not more than 0.03, and closing. It was right about the traces on top (ahead, growing), which pass
rung 1. Both cost 1.67 times the control as written; the control with that many FLOPs would be wider. Still to
come: `c256-memory-only` (what the traces add to the pass along the memory), and the runs past 30 MB.

Later the same day. `c256-memory-only` (no traces, no recurrent credit) is behind the control by 0.025 at every
point from 3 to 18 MB (1.9370, 1.7854), stopped. So the traces are worth 0.013 over it at 10 MB and more with
data: `c256-rtrl` is behind the control by 0.007 at 20 MB, 0.004 at 31.6 MB and 0.001 at 56 MB (1.6293 against
1.6281). `c256-trace` is ahead by 0.021 at 31.6 MB and 0.023 at 56 MB (1.6051), no longer growing; a window of
20 without traces is ahead by 0.030 there at 0.56 of the FLOPs.

Rung 2, 100 MB (control `c256-h10` 1.5952): `c256-rtrl` **1.5965**, behind by 0.001; `c256-trace` **1.5714**,
ahead by 0.024. So on this LSTM the cut-down real-time rule, with no pass back through time, ends level with
backpropagation over 10 tokens: it works. It does not yet pay: it costs 1.67 times the FLOPs as written, and a
longer window (20: 1.5544, 40: 1.5424) gains more for less. Whether the traces still add on a window of 20 is
`c256-trace-h20` (16.3 M), against `c256-h20`.

Wider (21 Dec), the traces alone against backpropagation over 10 tokens with the clipping (`-clip` `c512-clip5`,
32.4 M: 1.8783, 1.7229; `c1024-clip5`, 94.1 M: 1.8637, 1.7000), enwik9, seed 0:

| Config | FLOPs | 3.16 MB | 10 MB | Lead at 3.16, 10 MB, later |
|---|---|---|---|---|
| `c512-rtrl` | 51.5 M | 1.8937 | 1.7342 | -0.015, -0.011, -0.006 at 28 MB |
| `c1024-rtrl` | 142.4 M | 1.8731 | 1.7089 | -0.010, -0.009, -0.009 at 14 MB |

At 512 cells as at 256: behind early and closing; it runs on to 100 MB. At 1024 cells the gap is smaller but does
not close; it fails rung 1 and was stopped at 14 MB. `c256-rtrl` runs to 1 GB.

22 Dec: `c512-rtrl` finished 100 MB at 1.5626, sound to the end. It drew level with `c512-clip5` at 56 MB and
that control broke down between 71 and 79 MB, so the traces alone are sound where backpropagation over 10
tokens at the same rate is not. The score is far behind the best 512 cells (`-overlap` `c512-fast-h20`, 31.9 M
FLOPs: 1.4426): sound, and not a gain.
