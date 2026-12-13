# rnn-snap

**Parent:** rnn-eprop. Ported from the earlier code (`PatrickHua/online-rnn-bench`, `algorithms/snap.py`).

**Idea.** The parent's net, a one-layer tanh recurrent net whose units each read a fixed random `fan_in` of the
others, trained by SnAp-2 (Menick et al., 2020). RTRL's sensitivity of every unit to every weight is kept only where
the weight reaches the unit within two steps: on the unit the weight feeds, as in e-prop (which is SnAp-1), and on
the units that read that unit. So each weight keeps about 1 + fan_in numbers in place of one, and credit crosses one
connection in place of none. The weights change every `every` bytes by one AdamW step.

**Hypothesis.** At the same net SnAp-2 should score below e-prop (fewer bits), being less biased, and cost about
fan_in times as much per byte in the traces. The question is whether that buys more than e-prop gets from spending
the same FLOPs on a wider net. The cost grows with units x fan_in^2, so the nets here read few units each.

**Settings.** `sparse1k-f8` is the earlier code's one config (1024 units reading 8, a change every byte, lr 1e-3).
`sparse4k-f16` is wider; its learning rate is a guess and not tuned.

**Control.** rnn-eprop's `sparse1k-f8` is the same net with the same settings (1024 x 8, a change every byte, lr
1e-3): the two differ in the rule alone, and a seed gives both the same weights and the same pattern.

**Speed.** The two sums over S are products with a sparse matrix. On a GPU a byte takes about 2 ms at 1024 x 8 with
a change every byte (e-prop on that net: 1.5 ms), so 10 MB is within reach and 100 MB is two days.

**Outcome.** Not run yet beyond the gate.
