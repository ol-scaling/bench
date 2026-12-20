# rnn-bptt-lstm-vocab-graph-clip

**Parent:** `rnn-bptt-lstm-vocab-graph-fast` (the recorded LSTM on tokens, with or without the fast weights).

**What went wrong in the parent.** At 1e-3 the wide nets break down late. `rnn-bptt-lstm-vocab-graph` `c1024`
stood at 1.613 at 28 MB and scored 11 bits a byte over the next 3 MB; `c512` stood at 1.574 at 89 MB and scored
1.71 over the last 11 MB (256 cells: 1.535 there). The checkpoints kept say why:

| `c1024` | at 10 MB | at 30.8 MB |
|---|---|---|
| root mean square of the gradient, lowest layer's recurrent weights (median) | 4.5e-4 | 119 |
| the same, its bias | 0.025 | 369 |
| largest cell state | 16 | 71560 |
| largest score | 29 | 370 |

The gradient exploded through the window (by 100000 times at the lowest layer, less above), and `c512` at 100 MB
shows the same (35 against 1.4e-3). Adam without a first moment divides a gradient by the root of a mean square
that holds that very gradient at the weight 1 - beta2: one window far over the usual moves every weight by up to
lr / sqrt(1 - beta2), 100 times lr, at once. The mean squares then hold the explosion for 10000 changes.

**Idea.** Hold a window's gradient to `clip` times its usual length before anything is done with it. The usual
length is the running root mean square of the gradient's length (Adam's own average, `beta2`). This is norm
clipping (Pascanu, Mikolov, Bengio 2013) with the threshold from the norm's own history (AutoClip, Seetharaman et
al. 2020, uses a percentile of the history; a running mean square needs one number and no sorting). The scaled
gradient is what the mean squares, the step, the fast part and the average itself see.

**Hypothesis.** With `clip` 5 the runs are level with the parent while the parent is sound (within 0.005 at
10 MB), and do not break down: 1024 cells pass 31.6 MB under 512 cells' 1.629, and 512 cells end 100 MB near
1.566 (where the parent was heading) in place of 1.589. It fails if a run breaks down as its parent did.

**Control.** The parent at the same cells and rate: `rnn-bptt-lstm-vocab-graph` `c512` 1.8797 at 3.16 MB, 1.7238
at 10 MB, 1.5892 at 100 MB; `c1024` 1.8679, 1.7013, broken at 30 MB; `c1024-lr5e-4` (the other way to stay
sound) 1.9001, 1.7131, 1.5881 at 31.6 MB. `rnn-bptt-lstm-vocab-graph-fast` `c512` 1.8665, 1.6897.

**Configs.** The parent's with `clip: 5.0`. 3 more operations a weight stepped: 1 to 2% more FLOPs.

- `c1024-clip5`: 1024 cells at 1e-3, the run that broke.
- `c512-clip5`: 512 cells at 1e-3.
- `c512-fast-clip5`: 512 cells with the fast weights.
- `c1024-fast-clip5`: 1024 cells with the fast weights.

**Checks.** With `clip` 0 the parent's losses to the bit, with and without the fast part (8000 tokens). How
often it binds, on a small net (3 x 64 cells) over the first 30000 tokens, where the gradient's length varies
most: the length is over 5 times its running root mean square in 0.7% of the changes, over 3 times in 3%, over 2
times in 8%; the summed loss with `clip` 5 is 328409 against 328450 without, with 3 it is 328962, with 2 329050.
So 5 costs nothing early and is far under the 100000 of an explosion.

## Outcome

So far (19 Dec, enwik9, seed 0): the clipping costs nothing early and does not prevent the breakdown.

- To 10 and 20 MB the clipped runs are level with the unclipped ones or up to 0.004 ahead, as the hypothesis had
  it.
- `c1024-clip5` broke down between 35.5 and 39.8 MB (6.89 bits a byte over that stretch) and was stopped; the
  unclipped run went at 28 MB. Delayed, not prevented. Half the rate without clipping
  (`rnn-bptt-lstm-vocab-graph` `c1024-lr5e-4`) is sound to 89 MB at 1.5087.
- `c512-clip5` at 70.8 MB is 1.5909, 0.010 behind the unclipped run there, and broke down right after (10.35
  bits a byte over 70.8 to 79.4 MB); stopped.
- With the fast weights the clipped runs are sound so far: `c512-fast-clip5` 1.5112 at 63.1 MB, where the
  unclipped one had unsound stretches from 38 MB.

So one exploded gradient is not the whole cause. The runs go on; the wide ones are to be run at half the rate.
