# rnn-eprop-stack-loop

**Parent:** `rnn-eprop-stack-decay`. The same net, rule and falling rate; with `tie` and `inject` off it is the
parent to the bit.

**Idea.** A looped net: the layers above layer 0 are one layer, applied `layers - 1` times to each byte
(`tie`). The byte goes once through layer 0 and then round the same weights; each turn keeps its own state from
byte to byte, and so its own traces, and a weight's gradient is the sum over its turns. The compute a byte is the
stack's; the weights are those of two layers. And a second switch, `inject`: every layer above layer 0 reads the
byte too, through tables that start at 0.

Read before building (papers, and code where given; the list is in IDEAS.md):

- Looped nets put the input in again at every turn, and do not train without it (DEQ, arXiv 1909.01377; Yang et
  al., 2311.12424; TRM, 2510.04871; Schwethelm et al., 2604.21106). Hence `inject`. Here a turn already reads
  the turn under it at the current byte, so it is not cut off from the input as theirs would be; the switch says
  whether it matters.
- The gradient goes through every turn of the current step (cutting it to the last turn cost TRM 31 points).
  The stack already does that, exactly.
- 2 to 4 turns to begin with; Ouro (2510.25741) was unstable at 8.
- At equal compute a looped language model loses to an untied stack, by 0.03 to 0.12 nats, and wins at equal
  weights (2604.21106, 2602.16490). Adaptive computation time gave nothing on Hutter-prize bytes (Graves,
  1603.08983). Nothing was found on several turns a step under RTRL or e-prop.

**Hypothesis.** By the literature the looped net lands between the stack and two layers: worse than 4 untied
layers at the same FLOPs, better than 2 layers with the same weights. This benchmark counts FLOPs, not weights,
so for the loop to be worth having here it has to do better than the literature says and match the untied stack.
`inject` on the untied stack is a separate question: whether the upper layers want the byte itself.

**Control.** All at 1024 units, fan-in 32, the falling rate 6e-4 with decay 1 MB, enwik9:

| Arm | Config | FLOPs/byte | 10 MB | 100 MB |
|---|---|---|---|---|
| untied, 4 layers (equal compute) | `rnn-eprop-stack-decay` `l4-1k-lr6e-4-d1m` | 5.7 M | 2.239 | 2.023 |
| untied, 2 layers (equal weights) | `rnn-eprop-stack-decay` `l2-1k-lr6e-4-d1m` | 3.6 M | 2.376 | 2.149 |
| tied, 3 turns | `l4-1k-tie` | 5.6 M | | |
| tied, 3 turns, the byte put in | `l4-1k-tie-inject` | 6.4 M | | |
| untied, the byte put in | `l4-1k-inject` | 6.4 M | | |
| tied, 7 turns, the byte put in (d3m) | `l8-1k-tie-inject` | about 11 M | | |

Putting the byte in costs the tables' traces, about 0.7 M FLOPs a byte at 4 layers.

The last is against `rnn-eprop-stack-decay` `l8-1k-lr3e-4-d3m` (2.215 at 10 MB).

**Checked.** One byte's gradient in every weight, from a random state, agrees with autograd to 3e-16 for each of
the four settings of the two switches. With both off the scores over 2000 bytes are the parent's to the bit.
`harness.check` passes on CPU and GPU.

**Outcome.** As the literature has it, so far. Enwik9, seed 0:

| Arm | 3.16 MB | 10 MB |
|---|---|---|
| untied, 4 layers | 2.384 | 2.239 |
| untied, 2 layers | 2.512 | 2.376 |
| `l4-1k-tie` | 2.491 | 2.339 |
| `l4-1k-tie-inject` | 2.508 | 2.353 |
| `l4-1k-inject` | 2.389 | 2.239 |

The looped net loses to the stack at equal compute by 0.100 and beats two layers of the same weights by 0.037.
Putting the byte in does nothing, tied or untied: a turn here already reads the turn under it at the current
byte. Both `inject` arms stopped, and `l8-1k-tie-inject` (2.601 at 3.16 MB). Still running: `l4-1k-tie` to
100 MB, `l4-1k-tie-lr3e-4` (the tied weights get the sum of three turns' gradients, so a lower rate may suit
them), `l8-1k-tie`.

Later: `l4-1k-tie-lr3e-4` 2.380 at 10 MB, behind the tied net at 6e-4 (2.339); `l8-1k-tie` 2.402 at 10 MB,
behind 8 untied layers (2.215) and behind 3 tied turns: more turns of the same weights do worse. Both stopped.
`l4-1k-tie` at 40 MB: 2.183, the stack 2.099. The hypothesis from the literature holds: between two layers and
the stack, and so of no use where FLOPs are what is counted.
