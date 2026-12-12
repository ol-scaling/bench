# rnn-eprop

**Parent:** none. Ported from the earlier code (`PatrickHua/online-rnn-bench`, `algorithms/eprop.py` with
`models/sparse_rnn.py`). To be read against `rnn-bptt`.

**Idea.** A one-layer tanh recurrent net over bytes whose units each read a fixed random `fan_in` of the others,
trained by e-prop (Bellec et al., 2020). Each weight keeps one number, a trace of its effect on the unit it feeds,
carried forward through that unit's own self-connection only; the gradient of a byte's loss is the trace times the
exact gradient of the loss in that unit's state. The weights change every `every` bytes by one AdamW step. No
backward pass through time and no stored history beyond the bytes since the last change, so the memory is one number
a weight and the cost per byte is a few passes over the weights, whatever the size.

Because the cost grows with units x fan_in and not units squared, the net can be made wide: `dense256` is the same
net as `rnn-bptt`'s `tanh256` (every unit reads all); `sparse1k`, `sparse4k`, `sparse8k`, `sparse16k` and
`sparse32k` are wider and sparse. From 4096 units up a GPU is faster than a CPU core.

**Hypothesis.** The trace is biased (what a unit did to the others is never credited to it), so at the same net
e-prop should fall short of BPTT. But it has no delay and its cost allows far wider nets; the question is whether
width bought this cheaply beats the exact gradient of a small net at equal FLOPs per byte.

**Settings.** Learning rates of the sparse nets from 4096 units up come from the earlier code's sweep on enwik9,
the best it found at 100 MB: 4096 x 128 at 5e-5 (2.17 bits per byte there), 8192 x 256 at 2.5e-5 (2.07),
16384 x 256 at 1.5e-5 (2.03). 32768 x 256 was not taken to 100 MB there; it has 16384's.

**Not ported.** The GRU cell, and the dense-only code path: a dense net here is the sparse one with fan_in = hidden.

**Outcome.** Not run yet beyond the gate.
