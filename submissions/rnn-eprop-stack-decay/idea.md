# rnn-eprop-stack-decay

**Parent:** `rnn-eprop-stack`. The same net and rule; with `decay: 0` it is the parent to the bit.

**Idea.** Every run so far has used one learning rate from the first byte to the last, and the best rate depends
on where the run stops: a high rate wins early and loses late (`sparse4k` at lr 1e-4 is 0.047 ahead of lr 5e-5 at
10 MB and 0.037 behind at 100 MB), and the stack at lr 3e-4 is being caught by plain nets at lr 5e-5. Here the rate
falls as the stream is read: after b bytes it is `lr / sqrt(1 + b / decay)`. It depends only on the bytes read so
far, so it is as online as a constant.

Why the square root: the best constant rates found are about 1e-4 to 3e-4 at 10 MB and 5e-5 at 100 MB, a fall of
2 to 3 for ten times the bytes, and sqrt(10) is 3.2.

**Hypothesis.** One falling rate is as good at 10 MB as the best constant rate for 10 MB and as good at 100 MB as
the best constant rate for 100 MB, so the stack keeps at 100 MB the lead it has at 10 MB.

**Control.** `rnn-eprop-stack` `l4-1k-f32-top` at constant lr 3e-4 and 1e-4, the same net. And one gated layer at
the same FLOPs with the same falling rate (`l1-1k-f256-lr3e-4-d3m`), so that the stack and the single layer are
compared under the same schedule.

| Config | Rate at the start | At 10 MB | At 100 MB |
|---|---|---|---|
| `l4-1k-lr3e-4-d3m` | 3e-4 | 1.4e-4 | 5.1e-5 |
| `l4-1k-lr3e-4-d10m` | 3e-4 | 2.1e-4 | 9.0e-5 |
| `l4-1k-lr6e-4-d1m` | 6e-4 | 1.8e-4 | 6.0e-5 |
| `l4-1k-lr1e-3-d300k` | 1e-3 | 1.7e-4 | 5.5e-5 |

This is the prerequisite for an optimizer that sets its own step: it says how much a good schedule is worth.

**Outcome.** Not yet.
