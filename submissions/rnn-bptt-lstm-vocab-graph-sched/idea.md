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

Open; the start is kept (21 Dec, enwik9, seed 0). At 3.16 and 10 MB, with the leads over the half rate and
over the full rate:

| Config | 3.16 MB | 10 MB | Over the half rate | Over the full rate |
|---|---|---|---|---|
| `c1024-fast-h20-lr2e-3-s2e4` | 1.8727 | 1.6695 | 0.069, 0.038 | 0.027, 0.019 |
| `c1024-fast-h20-s6e4` | 1.8972 | 1.6791 | 0.044, 0.029 | 0.002, 0.010 |
| `c1024-fast-h20-s2e5` | 1.8946 | 1.6809 | 0.047, 0.027 | 0.005, 0.008 |
| `c1024-fast-h20-lr4e-3-s5e3` | 1.8783 | 1.6727 | 0.063, 0.035 | 0.021, 0.016 |

The hypothesis asked for more than half of the full rate's 0.019 over the half rate at 10 MB: all four have
more than all of it. The lead per byte shrinks after (the ladder's projection against the half rate is behind
for all four), but in bits it still grows at 25 MB for the two that run on: 1.5423 from 2e-3 and 1.5426 from
1e-3 (`s6e4`), both 0.023 ahead of the half rate. `s2e5` (the slowest fall) was losing bits to the half rate by
11 MB and `lr4e-3-s5e3` was behind the start from 2e-3 at every point: both stopped. The bar at 100 MB is the
half rate's 1.4041. On 6 layers of 1024: `c1024-l6-fast-h20-lr2e-3-s2e4`, queued.

Rung 2 passed (22 Dec, enwik9, 100 MB, seed 0, 92.8 M FLOPs), both sound to the end:

| Config | 100 MB | Over the half rate (1.4041) |
|---|---|---|
| `c1024-fast-h20-s6e4` | 1.3809 | 0.023 |
| `c1024-fast-h20-lr2e-3-s2e4` | 1.3895 | 0.015 |

The start from 1e-3 with the slower fall wins: the faster start from 2e-3 is ahead until 25 MB and behind
after. 1.3809 from 3 layers is level with 6 layers of 1024 at the half rate (1.3806, 197.2 M FLOPs) at less
than half the FLOPs. Earned: babylm (rung 3) and a second seed for `s6e4`, and the same schedule on 6 layers
(`c768-l6-fast-h20-s6e4`). On 6 layers from 2e-3 the lead is smaller so far: 6 x 1024 +0.006 at 35 MB, 6 x 768
+0.051 at 5 MB.

22 Dec, 14:35. Rung 3: `c1024-fast-h20-s6e4` on babylm ends 100 MB at 1.0064 against 1.0093 for the half rate
(seed 0 against seed 1): confirmed, +0.003 where enwik9 gave +0.023. On 6 x 768 the run from 2e-3 lost its
lead by 25 MB and was stopped; `c768-l6-fast-h20-s6e4` is +0.014 at 45 MB. Seed 1 of `s6e4` on enwik9 is level
with seed 0 at 63 MB.

23 Dec, 00:30. Rung 2, enwik9 100 MB, seed 0:

| config | FLOPs | 100 MB | half rate | lead |
|---|---|---|---|---|
| `c768-l6-fast-h20-s6e4` (6 x 768) | 124.0 M | 1.3663 | 1.3814 | +0.015 |
| `c1024-l6-fast-h20-lr2e-3-s2e4` (6 x 1024) | 197.2 M | 1.3735 | 1.3806 | +0.007 |
| `c1024-fast-h20-s6e4` (3 x 1024), seed 1 | 92.8 M | 1.3812 | | seed 0: 1.3809 |

6 x 768 with the rate falling from 1e-3 is the best of the line, 0.002 ahead of 3 x 1024 with normalization
and the rate falling from 2e-3 (`-norm`, 1.3681, 92.9 M). Earned: babylm (bar 1.0035, 6 x 768 at half rate)
and a second seed.
