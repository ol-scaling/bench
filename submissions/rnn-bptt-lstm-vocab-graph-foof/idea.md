# rnn-bptt-lstm-vocab-graph-foof

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded token LSTM stack: Adam without a first moment, the
fast weights, the clipping, windows of 20 tokens).

**Idea.** A second-order step that a stream of single tokens can afford. Every optimizer so far divides each
weight's gradient by its own running size (Adam): nothing knows that a layer's inputs are correlated. FOOF
(Benzing 2022, "Gradient descent on neurons and its link to approximate second-order optimization", eq. 6)
multiplies a weight matrix's gradient by the inverse of (damping I + the second moments of the layer's inputs),
on the inputs' side alone; the paper finds it ahead of SGD and Adam and often of K-FAC, whose gain it traces to
this factor. Here that is done to W of every layer before Adam's division, which stays (the paper combines it
with momentum, not with Adam: this combination is ours). The second moments are a running mean over the
window's tokens (0.999 a change; the paper says 0.95 and 0.999 gave much the same), inverted once in 100
changes (the paper: once in 1 to 500 steps). The damping is in units of an input's mean square.

Why this and not more. A window's gradient of W is a product of 20 rows by 20 rows, so multiplying on the
inputs' side costs 20 rows through one matrix. A full rotation of the gradient (Shampoo, SOAP, K-FAC with both
sides and Adam inside) costs products of whole matrices at every change, about 25 times the whole of the
parent's work at 256 cells: not affordable at one token a step. Kalman filters over the weights (Ollivier 2018:
the extended Kalman filter is the online natural gradient) need the same matrices.

**Hypothesis.** The inputs of W are the outputs of LSTM cells, correlated and of unequal size; whitening them
speeds the early learning most (second-order methods gain most per step early), and may fade later as Adam's
did not. At 256 cells, 3 layers: ahead at 3.16 and 10 MB by 0.01 or more for 17% more FLOPs. It has to beat a
fourth layer (35% more FLOPs, 0.007 ahead at 10 MB and 0.017 at 100 MB) to be worth carrying to larger nets.

**Control.** `rnn-bptt-lstm-vocab-graph-overlap` `c256-fast-h20` (12.2 M FLOPs: 1.9457, 1.7292, 1.4723), and at
matched FLOPs `c256-l4-fast-h20` (16.5 M: 1.9495, 1.7222, 1.4554).

**Configs.** The control's with `white`: `c256-foof-w1` (damping 1, 14.3 M), `c256-foof-w0.1`.

**Checks.** With `white` 0: the parent's losses to the bit. With `white` 1e9 (P is I to 1e-9): the parent's
within 1e-6 over the first 500 tokens. P times (sigma + white a I) is a (1 + white) I within 4e-6 at damping 1,
0.1 and 0.01. (X P)' DP equals P (X' DP) within 1e-12. Type-checked. The gradient itself is the parent's.

## Outcome

Fails rung 1 as built (20 Dec, enwik9, seed 0). Damping 1: 0.003 ahead of the control at 1 MB, then behind by
0.003 at 3.16 MB and 0.008 at 10 MB (1.9491, 1.7367 against 1.9457, 1.7292), for 17% more FLOPs. Damping 0.1:
behind by 0.010, 0.019, 0.020 at 1, 3.16, 7.9 MB. Both stopped. More whitening is worse. Damping 10 (close to no
whitening): ahead by 0.010, 0.003, 0.001, 0.000 at 1, 3.16, 10, 17.8 MB: level, stopped. The order holds up to
the parent, so the idea is closed as built: under Adam, whitening W's gradient by its inputs gains over the
first megabyte only and costs later. Not tried: the whitening without Adam's division after it (the
paper's form), and another learning rate.
