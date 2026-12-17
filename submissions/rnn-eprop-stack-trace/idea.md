# rnn-eprop-stack-trace

**Parent:** `rnn-eprop-stack-decay`. The same net, rule and falling rate; with `keep` at 1 it is the parent to the
bit.

**Idea.** An ablation, not a new method: how much of the score comes from the traces? Each weight carries a trace
of what it did to its unit's state at earlier bytes, moved on by `trace <- a * trace + (its effect now)`, with a
the effect of the unit's state on its own next state. Here a is multiplied by `keep`. At 1 it is the parent; at
0 there is no trace, and a weight is credited only with what it did at the byte being scored, the state before it
taken as given (backprop through one step); between, the past is forgotten faster than the net forgets it. The
work done and the memory held are the same at every setting, so the settings are compared at equal FLOPs.

**What is known** (read 16 Dec 2026, from a digest of the papers, not the raw tables):

- Merin, "Immediate Derivatives Suffice for Online Recurrent Adaptation" (arXiv 2603.28750): claims the
  immediate derivative alone matches RTRL. The evidence is small nets (20 to 128 units), trained offline first
  and then adapted online to a shift, on sine, Lorenz and a brain-recording task; no language data, no SnAp or
  e-prop. Its decay sweep on sine gives 100, 99, 100 and 90% recovery at decay 0, 0.1, 0.5 and 0.95, each at
  its own best learning rate; the best rate falls as the trace grows (1e-3 at 0, 1e-4 at 0.95).
- Elsayed, Pham and Mahmood, "Streaming Recurrent Memory" (arXiv 2610.34833): trains by backprop through one
  step, and reports that this gradient is well aligned with the full one for a unit's own decay and for the
  read, and near 0 or negative for what is written into the state.
- Earlier here: `rnn-bptt` `onestep256` (one step, a plain tanh net of 256) ends 10 MB of enwik9 at 3.559 against
  2.974 for the e-prop net of the same size (`rnn-eprop` `dense256`). That was an ungated net at one learning
  rate; this is the gated stack, where the gate itself holds the past.

**Hypothesis.** The traces matter here: `keep` 0 loses by more than 0.05 at 10 MB, since a byte stream has
structure over many bytes and the gates' weights can only learn to hold a state from a signal that reaches back.
`keep` 0.9 loses less than `keep` 0.5. If `keep` 0 is level, the traces are dead weight and 13 n K of the cost can
go; if a `keep` under 1 wins, the full trace carries stale credit and should be shortened.

**Control.** `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m`: 4 layers of 1024, each unit reading 64 of its own
layer and 64 below; lr 3e-4 falling with decay 1e6; 9.3 M FLOPs a byte. Enwik9: 2.347 at 3.16 MB, 2.168 at 10 MB,
1.964 at 100 MB.

**Configs.** `l4-1k-f64-k0`, `-k50`, `-k90`: `keep` 0, 0.5, 0.9 at the control's learning rate. `l4-1k-f64-k0-lr6e-4`:
`keep` 0 at twice the rate, since a gradient without the trace is smaller and the paper's best rate rose as the
trace shrank.

**Checks.** `keep` 1 against the parent over 2000 bytes: the same to the bit. `keep` 0, 4 layers, over 1 and over
16 bytes: the gradient agrees with autograd, every earlier state taken as given, to 1.7e-16. `keep` 0.5 and 0.9,
one layer, over 3 and 16 bytes: agrees to 2.2e-16 with autograd through a forward whose own-state path is scaled
by `keep` on the way back.

**Outcome** (17 Dec 2026, enwik9, seed 0, 9.3 M FLOPs a byte, bits a byte). The traces earn their place: every
setting under 1 loses, by more the less is kept, and the loss grows as the stream is read. All four were stopped
at the 10 MB verdict.

| `keep` | 3.16 MB | 10 MB | Behind the control at 3.16, at 10 MB |
|---|---|---|---|
| 1 (the control) | 2.347 | 2.168 | |
| 0.9 | 2.353 | 2.178 | 0.006, 0.010 |
| 0.5 | 2.366 | 2.206 | 0.019, 0.038 |
| 0 | 2.378 | 2.228 | 0.031, 0.060 |
| 0, lr 6e-4 | 2.391 | 2.307 | 0.044, 0.139 |

The hypothesis held (no trace loses by more than 0.05 at 10 MB, and 0.9 loses less than 0.5). The claim that the
immediate derivative suffices does not carry over to this net on a byte stream; twice the learning rate made it
worse, not better. Nor is there a sign that the full trace carries harmful stale credit: shortening it by a tenth
already costs. Still, no trace at all is only 0.060 behind at 10 MB, far less than the 0.59 the one-step rule
lost on the plain tanh net: most of what this net learns early it can learn from the byte in hand. One seed
each; not run past 18 MB, so how far the gap opens by 100 MB is not measured.
