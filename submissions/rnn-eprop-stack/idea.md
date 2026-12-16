# rnn-eprop-stack

**Parent:** `rnn-eprop-gate-fast`. With `layers: 1` this is the parent to the bit (`l1-1k-f32`, 30 kB of enwik9 on
a CPU: 3.9457 bits a byte, the parent's score).

**Idea.** More compute a byte by depth and not by width. Layers of gated units on top of one another: layer 0 reads
the byte and itself a byte ago, as the parent; a unit of a layer above reads `fan_below` units of the layer under
it as they are now and `fan_in` units of its own layer as they were a byte ago. The rule keeps time and depth
apart, as Zucchet et al. (2023, arXiv 2305.15947) do: through time, each weight keeps the parent's trace through
the one unit it feeds; through the layers, the gradient of the current byte's loss is passed down at the current
byte, layer by layer, and a weight's gradient is its trace times that. Nothing is stored that the parent does not
store, a layer each.

What the rule leaves out: within a layer, what a unit does to other units' later states (as the parent); across
layers, what a unit does to a later byte's loss through the memory of the layer above.

**Hypothesis.** At the same FLOPs a byte, two or four layers of 1024 units beat one gated layer made wider or given
more to read. The gated cell gained 0.165 at 1024 units and almost nothing at 4096 and above, so width is not
where its compute is best spent.

**Control.** `rnn-eprop-gate-fast` at the same FLOPs a byte (within 10%) and the same learning rate, 3e-4:

| Config | FLOPs a byte | Control | FLOPs a byte |
|---|---|---|---|
| `l2-1k-f32-top`: 2 layers, scores from the top | 3.64 M | `g1k-f96` | 3.51 M |
| `l2-1k-f32`: 2 layers, scores from both | 5.34 M | `g2k-f32` | 5.18 M |
| `l4-1k-f32-top`: 4 layers, scores from the top | 5.74 M | `g1k-f256` | 5.80 M |
| `l4-1k-f32`: 4 layers, scores from all | 10.85 M | `g4k-f32-lr3e-4` | 10.36 M |

Reading the scores from a layer costs three products of 1024 x 256 a byte, more than the layer itself, which is why
the two ways of reading are both tried.

**Checked (15 Dec 2026).** For one byte, from states and gates set at random, the gradients of all the weights of
a three-layer net equal autograd's to 1e-17, with the scores read from all layers and from the top. The gate passes
on a CPU for `l1-1k-f32`, `l4-1k-f32` and `l2-1k-f32-top` (runs, determinism, resume, FLOPs counted 1.03 to 1.04
times the report).

**Against the paper** (read 15 Dec 2026: arXiv 2305.15947 v2 and its code,
`NicolasZucchet/Online-learning-LR-dependencies`). The same: the error a layer receives is the current byte's only, passed down at the current byte (their section
3.2: "we approximate the error signal each layer receives by delta_t^l ~ d L_t / d h_t^l ... the only source of
approximation"), exact for the top layer and biased under it; the loss is read from the top layer only. Different
here:

- their unit remembers only itself (a complex diagonal linear unit), so its trace is exact; ours also reads other
  units of its layer a byte ago, and the trace leaves that path out, as the parent does;
- each of their layers is a block: layer norm, the recurrent units, a gated linear unit, and a skip connection
  round it. Ours has none of the three;
- they sum the gradient over a sequence and a batch before a step; ours steps every `every` bytes of one stream.

They report that the passed-down error agrees less with backprop through time as layers are added, and that the
score still improves to 4 layers. Recurrent Trace Units (arXiv 2409.01449) names several layers as an open limit.

**Outcome so far (15 Dec 2026).** enwik9, bits a byte, stack / control at the same byte count:

| Config | Control | At 3.16 MB | At 10 MB | Latest |
|---|---|---|---|---|
| `l2-1k-f32-top` | `g1k-f96` | 2.563 / 2.556 | 2.405 / 2.449 (seed 1: 2.402 / 2.455) | 20 MB: 2.326 / 2.385 |
| `l2-1k-f32` | `g2k-f32` | 2.593 / 2.601 | 2.436 / 2.451 (seed 1: 2.441 / 2.458) | 16 MB: 2.389 / 2.407 |
| `l4-1k-f32-top` | `g1k-f256` | 2.447 / 2.493 | | 7 MB: 2.321 / 2.466 |
| `l4-1k-f32` | `g4k-f32-lr3e-4` | 2.589 / 2.607 | | 5 MB: 2.523 / 2.539 |

Depth helps where the scores are read from the top only, and more with 4 layers than with 2; reading the scores
from every layer leaves little of it.

**At 100 MB (16 Dec 2026).** `l2-1k-f32-top` 2.159, `g1k-f96` 2.205: 0.046 better than one layer at the same FLOPs,
and better than the plain 4096-unit net (2.174) at a third of its FLOPs.

**What goes wrong at a constant rate.** At lr 3e-4 the deeper stacks slow down or stop: `l4-1k-f32` (scores from
all layers) diverged at 29.9 MB, `l4-1k-f32-top-lr6e-4` and `l4-1k-f64-top` stood still from about 10 and 22 MB,
and `l4-1k-f32-top`, 0.17 ahead of the plain 8192-unit net at 3 MB, is passed by it at 50 MB. `rnn-eprop-stack-decay`
is the same net with a rate that falls as it reads.
