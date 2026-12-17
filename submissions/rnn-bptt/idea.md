# rnn-bptt

**Parent:** none. Ported from the earlier code (`PatrickHua/online-rnn-bench`, `algorithms/bptt.py`). It is the
reference the other recurrent rules (RTRL, UORO, e-prop, SnAp) are measured against.

**Idea.** A one-layer recurrent net (tanh or GRU cell) over bytes, trained by truncated backpropagation through
time. The weights change once every `every` bytes, by one AdamW step on the loss of predicting those bytes; the
gradient reaches back through the states to the last change and no further. The states and predictions made as the
bytes came are the ones the loss is taken on, so nothing is worked out twice.

Two ends of one setting:

- `every: 64` (`tanh256`, `gru256`): ordinary truncated BPTT. Credit is carried up to 64 bytes back, and a byte is
  learned from up to 64 bytes late.
- `every: 1` (`onestep256`): the one-step rule. A change at every byte, from that byte's loss through the last step
  alone, with no momentum (beta1 = 0). What any rule that carries credit through time has to beat.

**Hypothesis.** BPTT gets the exact gradient of a window and pays for it in delay; the one-step rule has no delay and
no credit through time. A rule worth having should beat the one-step rule at the same net and come near BPTT without
the delay.

**Not ported.** The earlier code could also reach further back than the update interval (`T` > `next_n`), by going
through the last `T` bytes again at every change. That would be a fork of this.

**Outcome** (16 Dec 2026, one seed each, bits a byte; nothing here was tuned, and nothing is above 256 units).

| Config | FLOPs a byte | enwik9, 10 MB | 100 MB | babylm, 10 MB | 100 MB |
|---|---|---|---|---|---|
| `tanh256` | 0.94 M | 3.116 | 3.039 | 1.995 | 1.845 |
| `rnn-eprop` `dense256`, the same net | 0.97 M | 2.974 | 2.776 | 2.053 | 1.841 |
| `gru256` | 2.02 M | 2.592 | 2.513 | 1.692 | 1.569 |
| `rnn-eprop` `sparse1k` | 2.41 M | 2.576 | 2.385 | 1.751 | 1.580 |
| `onestep256` | 2.49 M | 3.559 | | 2.465 | |

At the same tanh net e-prop is not behind BPTT: 0.26 ahead on enwik9 at 100 MB and level on babylm. So the
hypothesis that the exact gradient of a window wins at the same net did not hold here; the delay of 64 bytes costs
more than the bias. The GRU under BPTT beats the tanh net under either rule, and on babylm it is level with a sparse
e-prop net of 1024 units at about the same FLOPs; on enwik9 that net is 0.13 ahead. The one-step rule is far behind
both. Not done: a learning-rate search for BPTT, and BPTT on the stacked gated net the e-prop line has since moved
to (`rnn-eprop-stack-decay`), which is the comparison that would matter now.
