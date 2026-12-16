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

**Outcome (15 Dec 2026).** The gate passes (CPU `g1k-f32` 30 kB, GPU `g4k-f64` 40 kB: runs, determinism, resume,
FLOPs counted 0.98 to 0.99 times the report). Bits a byte at 10 MB, 1024 units:

| | enwik9 | babylm |
|---|---|---|
| `rnn-eprop` `sparse1k` (the control) | 2.576 | 1.751 |
| `g1k-f32` | 2.500 | 1.713 |
| `g1k-f32-b2` | 2.551 | 1.763 |

The gated net starts behind, crosses the control near 2 MB and pulls away: 0.002 behind at 1.8 MB of enwik9, 0.030
ahead at 3.5 MB, 0.077 at 10 MB. Carried on with the recorded code (`rnn-eprop-gate-fast`) it is 0.126 ahead at
35 MB and 0.140 at 50 MB (2.292 against 2.432). A bias of 2 is worse than 0 throughout.

At 4096 units the picture is different (runs of `rnn-eprop-gate-fast` on enwik9, against `rnn-eprop` `sparse4k`,
which is at lr 5e-5): at the control's learning rate the gated net is behind; at lr 1e-4 it is level or 0.01 ahead to
35 MB; fan-in 128 at lr 5e-5 is 0.02 ahead at 32 MB. Less fan-in loses steadily (32: 0.04 behind, 16: 0.10 behind), so
the reads of other units matter and a unit's own carry is not enough. Two seeds of one config differ by about 0.001
at 10 MB. Not yet known: 100 MB at 4096 units, and wider.
