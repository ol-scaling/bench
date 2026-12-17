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

**Outcome.** It works, and more the deeper the net. Enwik9 at 100 MB, 4 layers of 1024 units (5.7 M FLOPs a
byte), seed 0:

| Rate | bits/byte |
|---|---|
| constant 3e-4 (the parent) | 2.120 |
| constant 1e-4 | 2.052 |
| 3e-4, d10m | 2.026 |
| 3e-4, d3m | 2.025 |
| 6e-4, d1m | 2.023 |
| 1e-3, d300k | 2.023 |

The four schedules end within 0.003 of each other, 0.028 under the best constant rate tried and 0.097 under the
parent's. One layer gains less: fan-in 32 2.190 against 2.216 (and only with the slow fall, d10m; d1m loses,
2.267), 4096 units 2.168 against 2.190, fan-in 256 2.151 against 2.249. The hypothesis held: the constant rate
was what stalled the deep stacks, and under a falling one more depth and more fan-in pay again (runs in
LEDGER.md).

Since then (16 Dec, enwik9 at 100 MB, one seed unless said):

| Config | Net | FLOPs a byte | bits/byte |
|---|---|---|---|
| `l2-1k-lr6e-4-d1m` | 2 layers | 3.6 M | 2.149 |
| `l4-1k-lr6e-4-d1m` | 4 layers | 5.7 M | 2.024 (two seeds) |
| `l6-1k-lr6e-4-d1m` | 6 layers | 7.8 M | 1.991 |
| `l4-1k-f64-lr3e-4-d1m` | 4 layers, each unit reading 64 of its own layer and 64 below | 9.3 M | 1.964 |
| `l8-1k-lr3e-4-d3m` | 8 layers | 9.9 M | 1.964 |
| `l8-1k-lr6e-4-d1m` | 8 layers, the faster fall | 9.9 M | 1.989 |
| `l4-2k-lr3e-4-d3m` | 4 layers of 2048 | 11.5 M | 1.973 |

Depth pays up to 8 layers, and 8 want the slower fall; 12 plain layers do not train (see `rnn-eprop-stack-skip`).
Of the two fan-ins it is the reads from the layer below that pay: at 50 MB, 32 own and 64 below 2.031, 64 own and
32 below 2.074, 64 and 64 2.012, 32 and 32 2.078. Width pays least for its FLOPs. Babylm at 100 MB confirms the
4 layers: 1.355, against 1.436 for one layer at the same FLOPs and 1.439 for `rnn-eprop` `sparse4k` at twice
them. Not yet known: 1 GB (two runs going), more than 64 reads below, babylm for the deeper nets.
