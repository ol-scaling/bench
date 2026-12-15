# rnn-eprop-gate

**Parent:** `rnn-eprop`.

**Idea.** Give each unit of the sparse recurrent net a gate that says how much of its state it keeps:
`h = f h_before + (1 - f) z`, with `z` the parent's tanh unit and `f` a sigmoid of the same inputs through weights
of its own. The smallest gated cell. E-prop is kept as it is: a trace per weight, through the one unit the weight
feeds.

**Hypothesis.** E-prop reaches back only as far as a unit's own state lasts. In the parent that is by chance: a
unit carries its state over only if it reads itself. With a gate every unit carries its state over, by an amount
the net learns, so the traces last longer and the rule should credit further back. At the same cost a byte (half
the fan-in, since the recurrent part is done twice) the gated net should score better than the parent.

**Control.** `rnn-eprop` `sparse1k` (1024 units, fan-in 64, lr 3e-4) against `g1k-f32` (1024 units, fan-in 32, the
same lr): nearly the same FLOPs a byte. `g1k-f32-b2` starts the gates' bias at 2, so a unit keeps 0.88 of its state
at first.

**Outcome.** Not run yet.
