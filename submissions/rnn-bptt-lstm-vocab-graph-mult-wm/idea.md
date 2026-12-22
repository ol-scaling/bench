# rnn-bptt-lstm-vocab-graph-mult-wm

**Parent:** `rnn-bptt-lstm-vocab-graph-mult` (the multiplicative LSTM on the recorded token LSTM), which was
unstable at 256 cells: 3.81 bits a byte at 10 MB against the control's 1.73, worse with the scaling rows slowed.

**Idea.** Find the part at fault. `wm_rate` is the steps of Wm (the n by n matrix between a layer's outputs and
the token's scaling) in multiples of the other matrices' steps. At 0 Wm stays the identity, and what is left is
the token's scaling alone, m = r * h: each token its own gain on each output of the layer, with no matrix added
to the recurrence. At 1 this is the parent to the bit.

**Hypothesis.** Wm is at fault: with `wm_rate` 0 the run is sound and within 0.01 of the control at 10 MB
either way (the scaling alone may give a little or nothing); with 0.1 it is sound or breaks down later than the
parent did. If `wm_rate` 0 is unstable too, the fault is in the scaling rows or in the code, and the gradient
checks (which passed) missed it.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-fast-h20` (12.2 M FLOPs: 1.9457 at 3.16 MB, 1.7292 at
10 MB, 1.4723 at 100 MB).

**Configs.** 256 cells, 3 layers, fast weights at 3e-3, window 20, clip 5, `mult_rate` 0.1: `c256-wm0`
(`wm_rate` 0), `c256-wm0.1`. 12.7 M FLOPs as counted (Wm's products are counted though at 0 they could be left
out).

**Checks.** `wm_rate` 1: the parent's losses to the bit, with the fast weights and the clipping (3 layers, 4000
tokens). `wm_rate` 0: Wm the identity to the bit after 4000 tokens, and its fast part zero.

## Outcome

Rung 1, enwik9, seed 0, 12.7 M FLOPs. Bits per byte, and the lead over the control:

| Config | 3.16 MB | 10 MB | Lead at 1, 3.16, 10, 14 MB |
|---|---|---|---|
| the control, `c256-fast-h20` | 1.9457 | 1.7292 | |
| `c256-wm0` (Wm the identity) | 1.9391 | 1.7242 | 0.013, 0.007, 0.005, 0.005 |
| `c256-wm0.1` | 1.9445 | 1.7304 | 0.005, 0.001, -0.001, -0.002 |
| the parent, `-mult` `c256-mult` (`wm_rate` 1) | 3.5059 | 3.8088 | unstable |

Both are sound, so the hypothesis held: Wm stepped at the full rate was what broke the parent. And neither
passes: the token's scaling alone projects to 0.002 ahead at 100 MB (level), with Wm learning slowly to 0.006
behind. Both stopped at 14 MB; the multiplicative LSTM is closed on this line. Likely why, not tested: each
token already has its own additive row in every layer, with a fast part, which is most of what a
token-dependent transition buys over an LSTM fed one-hot characters.

