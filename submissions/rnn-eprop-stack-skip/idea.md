# rnn-eprop-stack-skip

**Parent:** `rnn-eprop-stack-decay`. The same net, rule and falling rate; with `skip` and `norm` off it is the
parent to the bit.

**Idea.** Under the falling rate depth pays up to 8 layers (2.215 at 10 MB against 2.261 for 4, on the same
schedule) and then stops: 12 layers are at 2.949 at 3.16 MB where 8 are at 2.457. Each layer reads only 32 units
of the one below, through a tanh and a gate, so what the top layer sees of the byte has been through every
layer under it, and the error it sends down has been through every layer too. The usual cure is a path round
each layer. Here a layer hands up, in place of its state h,

    y = norm(h + y of the layer below)

which is the wiring of Zucchet et al.'s layers (arXiv 2305.15947; read in their code, `online_lru/layers.py`:
`inputs + layer(inputs)`, then a layer norm, the norm after the sum by default). Ours has no learned gain in the
norm and no extra nonlinearity after the layer. A layer keeps its own h through time and its traces are of h; y
is made anew at each byte and the error goes down through it at the current byte, exactly.

**Hypothesis.** With the path round each layer, 12 layers train and beat 8; at 8 layers it is no worse than the
parent. The norm is tested apart from the sum: without it y grows with depth (it is a sum of states).

**Control.** `rnn-eprop-stack-decay` at the same layers, units, fan-ins (32 and 32) and schedule. Enwik9:

| Config | Control | Control at 3.16 MB | at 10 MB |
|---|---|---|---|
| `l12-1k-skip-norm` | `l12-1k-lr3e-4-d3m` | 2.949 | stopped at 7.9 MB, 2.58 |
| `l8-1k-skip-norm` | `l8-1k-lr3e-4-d3m` | 2.457 | 2.215 |
| `l8-1k-skip` | `l8-1k-lr3e-4-d3m` | 2.457 | 2.215 |
| `l4-1k-skip-norm` | `l4-1k-lr6e-4-d1m` | 2.384 | 2.239 |

The sum and the norm cost about 12 operations a unit a layer, under 1% of the net's FLOPs.

**Checked.** One byte's gradient in every weight, from a random state, agrees with autograd to 4e-16 for each of
the four settings of the two switches. With both off the scores over 2000 bytes are the parent's to the bit.
`harness.check` passes on CPU and GPU.

**Outcome.** At 10 MB of enwik9 (16 Dec, seed 0; the loss over 5 to 10 MB alone in the last column):

| Config | FLOPs | 3.16 MB | 10 MB | 5 to 10 MB | Its control | Verdict |
|---|---|---|---|---|---|---|
| `l12-1k-skip-norm` | 14.3 M | 2.350 | 2.163 | 2.056 | 2.949 at 3.16 MB | 12 layers now train |
| `l8-1k-skip-norm` | 10.0 M | 2.375 | 2.187 | 2.078 | 2.457, 2.215, 2.082 | a faster start, then level |
| `l8-1k-skip` | 10.0 M | 2.460 | 2.242 | 2.115 | 2.457, 2.215, 2.082 | lose, stopped |
| `l4-1k-skip-norm` | 5.8 M | 2.470 | 2.275 | 2.160 | 2.384, 2.239, 2.154 | behind, closing |

The first half of the hypothesis holds: with the sum and the norm 12 layers train, and they are ahead of 8
(2.056 against 2.078 over 5 to 10 MB). The sum alone does nothing; it is the norm that helps. At 8 layers the
gain is at the start (0.082 at 3.16 MB) and is gone by 10 MB. But depth is not the best use of the FLOPs here:
6 plain layers that each read 64 units of their own layer and 64 below (`rnn-eprop-stack-decay`
`l6-1k-f64-lr3e-4-d1m`, 13.5 M) are at 2.118 at 10 MB, 0.045 ahead of the 12 layers. Not yet known: 100 MB.

At 100 MB (17 Dec, seed 0): `l4-1k-skip-norm` ends at 2.005, against 2.023 for the plain 4 layers
(`rnn-eprop-stack-decay` `l4-1k-lr6e-4-d1m`, 5.7 M): ahead by 0.018, after being 0.036 behind at 10 MB and level
at 32 MB. So "behind, closing" became a win, and the verdict at 10 MB would have dropped it. Its babylm run is
queued. `l8-1k-skip-norm` is at 2.005 at 50 MB (plain 8 layers, seed 1: 2.023). `l12-1k-skip-norm` was stopped
at 22 MB, 0.041 behind 6 plain layers reading 64 and 64 at about the same FLOPs.
