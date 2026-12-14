# rnn-eprop-fast

**Parent:** `rnn-eprop`. The same net, the same rule, the same configs; only how the work is issued to a GPU
differs.

**Idea.** On a GPU a small or middling net of `rnn-eprop` is held back by Python and not by arithmetic: a byte is
about fifteen small operations, each issued on its own, and the GPU waits between them. Timed on an idle A40
(13 Dec 2026): 1024 x 64 and 4096 x 128 both take 0.27 ms a byte, eight times the arithmetic apart, with the GPU a
quarter used. Here the operations of one byte (the state moved on, kept for the next change of the weights, and
the scores for the byte after) are recorded once as a CUDA graph and played back with one call a byte. On a CPU, or
with `graph: false`, the same operations run one by one.

The change of the weights, once every `every` bytes, is recorded the same way, with AdamW and the clipping
written out by hand.

**Hypothesis.** The scores are `rnn-eprop`'s, and the time a byte falls by the cost of issuing the operations:
about three times less at 4096 units, less as the net grows and arithmetic takes over.

**Outcome.** The scores are the parent's (to 8 decimals over 20 kB on a GPU, three configs; on a CPU one config
differs in the 8th, from AdamW's rounding). The time is not what was hoped. On an idle A40, ms a byte, parent
then this: 1024 x 64 0.31 to 0.17; 4096 x 128 0.31 to 0.24; 16384 x 256 0.83 to 0.89, slower. So issuing from Python
was the smaller part: a recording still runs each small operation as its own piece of work on the GPU, about 15 a
byte and about 150 a change of the weights, and each has a least time. Fewer, larger operations are what is left to
try: the change of the weights goes through its bytes one by one and could take them all at once.

**Second outcome (13 Dec 2026).** That reading was wrong for the byte's work. Its recording kept each state in a
place given as a tensor, and the harness's setting for exact repeats makes such a write about twelve times as slow:
161 millionths of a second for the byte's work where it is 63 without the setting. With a recording for each place
(a plain copy) it is 56, the same with and without. The scores are still the parent's to 8 decimals. On an idle
A40 under the harness's settings, ms a byte, parent then this:

| net | `rnn-eprop` | this | of which the byte's work, the change of the weights |
|---|---|---|---|
| 1024 x 64 | 0.295 | 0.069 | |
| 4096 x 128 | 0.318 | 0.138 | 0.056, 0.075 |
| 8192 x 256 | 0.488 | 0.421 | 0.146, 0.269 |
| 16384 x 256 | 0.827 | 0.786 | 0.266, 0.513 |

The earlier code, which was handed 16 bytes at a time and recorded them as one, took 0.10 at 4096 x 128. What is
left between 0.138 and that: about 0.02 for one playback and one copy by the harness a byte, where the arithmetic
of a byte's step alone is 0.034, and a little in the change of the weights. From 8192 units up the change of the
weights is two thirds of the time, and that is arithmetic.
