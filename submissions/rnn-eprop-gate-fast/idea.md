# rnn-eprop-gate-fast

**Parent:** `rnn-eprop-gate`. The same net, the same rule, the same configs; only how the work is issued to a GPU
differs, as `rnn-eprop-fast` differs from `rnn-eprop`.

**Idea.** The parent leaves a GPU three quarters idle: a byte is about twenty small operations issued one by one
from Python, the GPU waiting in between. Here the operations of one byte are recorded once as a CUDA graph (one
recording for each of the `every` places a state is kept in) and played back with one call a byte, and so is a
change of the weights, with AdamW and the clipping written out by hand.

**Hypothesis.** The parent's scores, in a half to a third of the time at 4096 units.

**Outcome (15 Dec 2026).** On idle A40s (ccn2 node13), `g4k-f64` on enwik9, timed as the difference between a run
to 100 kB and a run to 500 kB so that starting up is left out:

| | ms a byte | bits at 100 kB |
|---|---|---|
| `rnn-eprop-gate` | 0.470 | 369654.3578 |
| this | 0.165 | 369654.3578 |

2.8 times as fast, the scores the same to 10 figures (and at 447 kB to 9). The gate passes on a GPU (`g4k-f64`,
40 kB: runs, determinism, resume, FLOPs counted 1.02 times the report) and on a CPU (`g1k-f32`, 30 kB, the parent's
score).

**Not done.** Timing at other sizes; whether the change of the weights, which goes through its bytes one by one,
can take them all at once.
