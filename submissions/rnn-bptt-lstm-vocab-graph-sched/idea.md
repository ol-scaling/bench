# rnn-bptt-lstm-vocab-graph-sched

**Parent:** `rnn-bptt-lstm-vocab-graph-wd` (the recorded token LSTM stack with the fast weights, the clipping
and the optional decay; with `decay` 0, as here, it is `rnn-bptt-lstm-vocab-graph-overlap`).

**Idea.** Every run of the line has one rate from the first byte to the last. At 1024 cells the two ends want
different rates: with the fast weights 1e-3 is 0.042 ahead of 5e-4 at 3.16 MB and 0.019 at 10 MB, and behind
from somewhere between 14 and 35 MB on; the wider the net the slower its start, and the half rate that keeps
it sound makes the start slower still. The score counts every byte, so the start is paid for in full: 6 layers
of 1024 score 1.71 over their first 10 MB and about 1.27 on new text near 100 MB. Here the rate falls as the
run goes, lr / sqrt(1 + N / settle) at change N: the schedule of online gradient descent (Zinkevich 2003). A
rate that falls also slows the weights' random walk that the breakdown follows (ledger, 21 Dec 09:40): its
squared size grows with the sum of the squared rates, which is logarithmic in N here and linear at a fixed rate.

**Hypothesis.** A run that starts at 1e-3 and has fallen to 5e-4 by 10 MB keeps most of the full rate's lead
at 10 MB (more than half of 0.019 over the half rate) and does not fall behind the half rate later, as the
full rate does. If the full rate's early lead is lost again whenever the rate comes down, the lead was never
worth having and the schedule only moves the crossing.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap` `c1024-fast-h20` (1e-3, 92.8 M FLOPs: 1.8992, 1.6888, stopped
sound at 35 MB, by then behind the half rate) and `c1024-fast-h20-lr5e-4` (1.9412, 1.7075, 1.4041). The FLOPs
are the controls'.

**Configs.** A change is 20 tokens, about 56 bytes, so 10 MB is 1.8e5 changes and 100 MB 1.8e6.
`c1024-fast-h20-s6e4`: 1e-3, settle 6e4 (5e-4 at 10 MB, 1.8e-4 at 100 MB). `c1024-fast-h20-s2e5`: 1e-3, settle
2e5 (7.3e-4 at 10 MB, 3.2e-4 at 100 MB). `c1024-fast-h20-lr2e-3-s2e4`: 2e-3, settle 2e4 (6.4e-4 at 10 MB,
2.1e-4 at 100 MB). First to 10 MB, to see whether the start is kept; what is ahead there runs on to 100 MB.

**Checks.** With `settle` 0: the parent's losses to the bit, plain, with the fast weights, and with the decay.
The rate after 600 changes is the formula's, with and without a floor. One change at change 40 from a state
the run reached: every weight and fast part equal to the parent's change at the rate the formula gives, and
the fast rate unchanged by the schedule. Type-checked. The gate passes on CPU and GPU but for the FLOPs count
(1.90 and 1.69 times).

## Outcome

Pending.
