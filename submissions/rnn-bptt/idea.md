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

**Outcome.** Not run yet beyond the gate, which all three configs pass.
