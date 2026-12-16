# The ladder

How an idea earns compute. Short runs for everything, long runs only for what has won a short one. The loop follows
this file; `LEDGER.md` records each step taken on it.

## Rungs

| Rung | Run | Goes up if |
|---|---|---|
| 1 | 10 MB of enwik9 | it beats its control at 10 MB by more than the threshold |
| 2 | 100 MB of enwik9 | it still beats its control at 100 MB by more than the threshold |
| 3 | 100 MB of babylm | the same there: the confirmation |
| 4 | 1 GB of enwik9, the whole of babylm | only the best one or two configs of a submission |

A run that fails its rung is stopped and marked `lose` in the ledger. A run already past its rung's length when the
verdict is `lose` is stopped too: the GPU is worth more to the next idea.

## The control

- The control is the best known config of the parent at the same FLOPs a byte (within 10%), tuned at the rung's
  length. A learning rate tuned at 100 MB is not a control at 10 MB.
- Controls at 10 MB of enwik9, to be kept up to date here:

| Size | Control | Bits a byte at 10 MB |
|---|---|---|
| 1024 units, 2.4 M FLOPs | `rnn-eprop` `sparse1k` (lr 3e-4; its learning rate not yet swept) | 2.576 |
| 4096 units, 11.6 M FLOPs | `rnn-eprop-fast` `sparse4k-lr1e-4` | 2.392 |
| 4096 units, on tokens, 7.3 M FLOPs | `rnn-eprop-vocab-fast` `v4k-4k-lr2e-4` | 2.316 |

At 100 MB the 4096-unit controls are `sparse4k` (lr 5e-5), 2.174, and `v4k-4k-lr1e-4`, 2.099.

## The threshold

0.005 bits a byte. Three seeds of `sparse4k` give 2.439, 2.440, 2.440 at 10 MB and 2.173 to 2.175 at 100 MB; two
seeds of a gated config differ by 0.001 at 10 MB. So seeds move a score by about 0.001, and 0.005 is five times
that. A difference under the threshold is `level`, not a win: drop, or rerun with a second seed if it matters.

## The GPUs

- At least two thirds of the GPUs on rungs 1 and 2; at most a third on rungs 3 and 4.
- A new idea starts with at most 4 configs on rung 1. More only after one of them has won.
- enwik9 first. babylm is rung 3 and nothing else.

## What a verdict needs

The two numbers at the same byte count, the FLOPs a byte of both, the seeds, and the rung. Written in the ledger
before anything is promoted.
