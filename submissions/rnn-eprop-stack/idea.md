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

**Outcome.** Not yet.
