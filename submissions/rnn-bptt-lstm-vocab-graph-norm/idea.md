# rnn-bptt-lstm-vocab-graph-norm

**Parent:** `rnn-bptt-lstm-vocab-graph-sched` (the recorded token LSTM stack with the fast weights, the clipping,
the optional decay and the optional falling rate; with `settle` 0 and `decay` 0, as here, it is
`rnn-bptt-lstm-vocab-graph-overlap`).

**Idea.** The wide nets break down: the weights walk away from where they started by about `lr` a change (their
root mean square is lr * sqrt(changes) in the checkpoints, ledger 21 Dec 09:40), what goes into the gates grows
with them, and the gates end up flat. The half rate puts this off and costs the start; the decay holds the
weights' size and costs 0.01. Layer normalization (Ba, Kiros and Hinton 2016) takes the size out instead: what
goes into each of a layer's four parts (forget, in, out, new), before the bias, is brought to mean 0 and variance
1 over the layer's cells, then multiplied by a gain for each cell (1 at the start) and given the bias. Each of
the four parts is normalized apart; the cell state is left as it is; the scores' weights are not normalized.
The gradient goes back through the normalization exactly.

Then only the direction of W and of the table's rows counts. As they grow, a step of the same length turns them
less: the rate falls by itself as the run goes (Arora, Li and Lyu 2019, "auto rate-tuning"; under Adam's steps
of fixed length the turn a change makes is about lr over the weights' size, so with the walk it falls like
1 / sqrt(changes), the schedule of `-sched` without its two numbers).

**Hypothesis.** With `norm` 1024 cells at 1e-3 stay sound past the places the controls broke or fell behind
(plain: 28 to 32 MB; with the fast weights: behind the half rate from 14 to 35 MB on), keep the full rate's
start (within 0.01 of the control at 3.16 and 10 MB), and at 100 MB are ahead of the half rate (1.4041). If the
breakdown comes anyway, it is not the size of what goes into the gates (the scores' weights and the cell state
are what is left).

**Control.** `rnn-bptt-lstm-vocab-graph` `c1024` (plain, 10 tokens, 1e-3: 1.8679, 1.7013, broke by 31.6 MB);
`rnn-bptt-lstm-vocab-graph-overlap` `c1024-fast-h20` (1e-3, 92.8 M FLOPs: 1.8992, 1.6888) and
`c1024-fast-h20-lr5e-4` (1.9412, 1.7075, 1.4041). The normalization adds under 1% to the FLOPs.

**Configs.** `c1024-norm` (plain, 1e-3), `c1024-fast-h20-norm` (1e-3), `c1024-fast-h20-lr5e-4-norm`.

**Checks.** With `norm` false: the parent's losses to the bit, plain, with the fast weights, and with the falling
rate. With `norm`: the gradient of a first change (2 and 3 layers, weights, gains and biases moved off their
start) equals autograd's on the same net written with `torch.nn.functional.layer_norm`, to 1e-14 in double
precision, for every weight (the table's rows read, W, the biases, the gains, the scores' weights). Type-checked.

## Outcome

Open; rung 1 passed (22 Dec, enwik9, seed 0, 92.9 M FLOPs). Leads over the control named:

| Config | 1 MB | 3.16 MB | 10 MB | Control | Lead at 1, 3.16, 10 MB, later |
|---|---|---|---|---|---|
| `c1024-fast-h20-norm` | 2.2342 | 1.9166 | 1.6922 | `c1024-fast-h20` (1e-3) | -0.083, -0.017, -0.003 |
| | | | | `c1024-fast-h20-lr5e-4` | -0.014, +0.025, +0.015, +0.010 at 25 MB |
| `c1024-norm` | 2.1562 | 1.8889 | 1.6988 | `c1024` (plain, 1e-3) | -0.084, -0.021, +0.003, +0.023 at 22 MB |
| `c1024-fast-h20-lr5e-4-norm` | 2.3216 | 1.9585 | 1.7075 | `c1024-fast-h20-lr5e-4` | -0.101, -0.017, 0.000, +0.003 at 20 MB |

The start is slower (0.08 to 0.10 behind at 1 MB) and made up by 10 MB; the projections (+0.024, +0.050,
+0.035) pass. Still ahead of them: the places the controls broke (plain: 28 to 32 MB) and 100 MB (bar 1.4041).
Next, started or queued: 6 layers (`c768-l6-fast-h20-norm`, `c1024-l6-fast-h20-norm`, at 1e-3), and whether the
normalization lets a higher rate through (`c1024-fast-h20-lr2e-3-norm`, and with the falling rate of `-sched`,
`c1024-fast-h20-lr2e-3-s2e4-norm`).

22 Dec, later. Plain `c1024-norm` is sound at 40 MB (1.5426); its control broke down between 28 and 32 MB. With
the fast weights at 1e-3: 1.4916 at 40 MB, 0.010 over the half rate; on the half rate, 0.006 over at 35 MB.
6 layers of 768 (`c768-l6-fast-h20-norm`, 1e-3, against the half rate's 1.9440, 1.7032): 1.9742, 1.7128, leads
-0.030, -0.010, projection +0.032, passes. The first MB is slower still with depth (-0.17 at 6 x 768, -0.30 at
6 x 1024).

22 Dec, 05:30. A higher rate:

| Config | 3.16 MB | 10 MB | Control | Lead at 3.16, 10 MB, later |
|---|---|---|---|---|
| `c1024-fast-h20-lr2e-3-s2e4-norm` | 1.8835 | 1.6627 | `-sched` `c1024-fast-h20-lr2e-3-s2e4` | -0.011, +0.007, +0.012 at 18 MB |
| `c1024-fast-h20-lr2e-3-norm` | 1.8947 | 1.6842 | `c1024-fast-h20-norm` | +0.022, +0.008, +0.005 at 14 MB |

With the falling rate from 2e-3 the normalization passes (projection +0.042) and is 0.045 over the half rate at
10 MB. The fixed 2e-3 stays sound to 14 MB but its lead over 1e-3 is going (projection -0.020): stopped. The
6 x 768 run holds 0.010 behind the half rate from 10 to 20 MB instead of closing; the slow start is taken up in
`rnn-bptt-lstm-vocab-graph-norm-gain`.

22 Dec, 11:30. Rung 2 passed at 3 x 1024 (enwik9, 100 MB, seed 0):

| Config | FLOPs | 100 MB | Control | Lead |
|---|---|---|---|---|
| `c1024-fast-h20-norm` (1e-3) | 92.9 M | 1.3883 | half rate, no normalization: 1.4041 | +0.016 |
| `c1024-fast-h20-lr5e-4-norm` (5e-4) | 92.9 M | 1.3870 | the same without normalization: 1.4041 | +0.017 |
| `c1024-norm` (plain, 1e-3) | 90.1 M | 1.4633 | `c1024` broke down between 28 and 32 MB | sound to the end |

The normalization lets 3 x 1024 run at 1e-3 to 100 MB, with or without fast weights. It is 0.007 behind the
falling rate without normalization (`-sched` `c1024-fast-h20-s6e4`, 1.3809). Earned: babylm at 100 MB and a
second seed.

22 Dec, 13:30. Width, a config only: `c2048-fast-h20-s6e4-norm` (3 x 2048, normalization, 1e-3 falling with
settle 6e4). Control: `-overlap` `c2048-fast-h20-lr5e-4` (1.9591, 1.7079, 1.3963 at 3.16, 10, 100 MB,
301.4 M FLOPs), which gained 0.008 over 1024 cells for 3.2 times the FLOPs. The question is whether that was
the half rate it had to run at, or the width.

22 Dec, 16:35. Rung 2, the normalization under the falling rate: `c1024-fast-h20-lr2e-3-s2e4-norm` ends 100 MB
at **1.3681** (92.9 M FLOPs, seed 0). The same without normalization: 1.3895 (+0.021). The half rate: 1.4041
(+0.036). The best falling rate without normalization (`s6e4`): 1.3809 (+0.013). It is the best 100 MB score
of the LSTM line at any size so far; 6 x 1024 at the half rate has 1.3806 for 2.1 times the FLOPs. The two
remedies add: the normalization keeps the high starting rate sound, the fall keeps the late steps small.
Earned: 1 GB, and the recipe on 4 x 1024 and 6 x 768 (`c1024-l4-fast-h20-lr2e-3-s2e4-norm`,
`c768-l6-fast-h20-lr2e-3-s2e4-norm`). Seed 1 and babylm are running.

22 Dec, 17:25. Rung 1 at 3 x 2048: `c2048-fast-h20-s6e4-norm` 1.9553, 1.6860 at 3.16, 10 MB against 1.9591,
1.7079 for `c2048-fast-h20-lr5e-4`: +0.004, +0.022, projected +0.058, passed. Added: the winner's recipe at
that width, `c2048-fast-h20-lr2e-3-s2e4-norm`.

23 Dec, rung 2 (enwik9, 100 MB). The recipe (normalization, 2e-3 falling with settle 2e4) by width, 3 layers:
512 cells 1.3984 (32.0 M FLOPs; half rate without normalization 1.4426), 768 cells 1.3791 (58.8 M; 1.4191),
1024 cells 1.3681, 1.3672, 1.3665 over three seeds (92.9 M; 1.4041). 4 x 1024: 1.3684 (127.7 M), level with 3
layers. 6 x 768: 1.3719 (124.1 M), behind the same stack without normalization at 1e-3 falling (1.3663,
1.3673): at 6 layers the normalization does not pay. Two other schedules on 3 x 768 (4e-3 with settle 5e3,
2e-3 with settle 6e4) failed rung 1.

23 Dec, 3 x 2048, `c2048-fast-h20-s6e4-norm` (301.5 M FLOPs, seed 0): 1.3463 at 100 MB, against 1.3963 for the
half rate without normalization (+0.050) and 1.3681 for 3 x 1024 under the recipe. The lowest score of a net
without counts. Seed 1 runs (0.016 behind seed 0 at 10 MB); babylm is queued.
