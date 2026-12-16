# rnn-eprop-stack-sf

**Parent:** `rnn-eprop-stack`. The same net and rule; with `beta1: 0` it is the parent with its beta1 at 0, to
the bit.

**Idea.** `rnn-eprop-stack-decay` showed what a falling learning rate is worth: 4 layers at 100 MB of enwik9 go
from 2.120 (constant 3e-4) and 2.052 (constant 1e-4) to 2.023, and four different schedules end within 0.003 of
each other. A schedule is still two numbers to choose, and the thin layer wanted a different one from the deep
stack. Schedule-Free AdamW (Defazio et al., arXiv 2405.15682) has no schedule: it keeps a point z that takes
plain steps of the full size and the average x of every z so far, and takes its gradient at
`y = (1 - beta1) z + beta1 x`. The average slows down as it grows, which is what a falling rate does.

Read from the paper and the authors' code (facebookresearch/schedule_free, `adamw_schedulefree.py`), not from
memory. Three things there matter here:

- The paper returns x and takes gradients at y. Online there is one pass and the traces belong to the weights
  the net runs with, so the net runs with y and y is what is scored. x is never formed.
- It needs a warmup of the learning rate; the configs warm up over 1000 changes (16 kB).
- The average weighs every change alike (`r: 0`), about 1/t for the newest. On a stream whose statistics move
  that may lag; `r` above 0 weighs late changes more.

**Hypothesis.** With one learning rate and no schedule it reaches at 100 MB what the falling rate reaches
(2.023), and is less sensitive to that one rate than the constant-rate parent is to its own.

**Control.** `rnn-eprop-stack-decay` `l4-1k-lr6e-4-d1m` (2.239 at 10 MB, 2.023 at 100 MB) and `rnn-eprop-stack`
`l4-1k-f32-top` at constant 3e-4 (2.275, 2.120) and 1e-4 (2.417, 2.052): the same net, the same FLOPs but for one
more operation a weight in the step (5.8 M a byte against 5.7 M).

| Config | lr | beta1 |
|---|---|---|
| `l4-1k-lr3e-4` | 3e-4, the control's | 0.9 |
| `l4-1k-lr6e-4` | 6e-4 | 0.9 |
| `l4-1k-lr1e-3` | 1e-3 | 0.9 |
| `l4-1k-lr6e-4-b95` | 6e-4 | 0.95 |

`l4-1k-b0` is the check against the parent and is not run.

**Checked.** On the same gradients the step agrees with the authors' optimizer to 4e-16 over 200 steps (with and
without warmup, `r` 0 and 1, beta1 0.9 and 0.95), and the x their `eval()` gives agrees with the one formed from
our y and z. With `beta1: 0` the scores over 2000 bytes are the parent's to the bit. `harness.check` passes on CPU
and GPU.

**Outcome.** Not good so far. `l4-1k-lr6e-4`: 2.770 at 3.16 MB and 2.606 at 10 MB, against 2.384 and 2.239 for
the falling rate and 2.447 and 2.275 for the constant one; stopped, and `l4-1k-lr3e-4` with it. At AdamW's rates
the average holds the scored point back. The authors' default rate is 2.5e-3, about ten times AdamW's, so the
second round is `l4-1k-lr1e-3`, `l4-1k-lr3e-3`, `l4-1k-lr1e-3-b50` (y nearer z) and `l4-1k-lr1e-3-r2` (late
changes count more in the average). `l4-1k-lr6e-4-b95` was not run.

Second round, at 3.16 MB and 7.9 MB: lr 1e-3 2.775 and 2.687; lr 3e-3 3.140 and 3.078 (both stopped); lr 1e-3
at beta1 0.5 2.417 and 2.393, in range early and then flat, as a constant rate of 1e-3 would be. A higher rate
does not help, and the nearer y is to z the better it scores. What the method improves is the average x; a
stream is scored at y, where the gradient and the traces are, and y is either held back by the average (beta1
0.9) or as noisy as z (beta1 0.5). The hypothesis looks false for a net scored as it learns.

At the verdict: beta1 0.5 2.383 at 10 MB (the falling rate 2.239), r 2 2.932 at 3.16 MB. All six configs lose
rung 1; closed as behind.
