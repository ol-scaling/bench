# rnn-bptt-lstm-vocab-graph-wd

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded token LSTM stack: Adam without a first moment, the
fast weights, the clipping of the gradient, windows of 20 tokens).

**Idea.** Wide nets break down late, and sooner the wider and the higher the rate: at 1e-3, plain 1024 cells at
28 MB, plain 512 at 79 to 90 MB, 512 with the fast weights and the clipping at 280 MB. Clipping the gradient
delays it, bounding the memories does nothing (`-cell`), halving the rate has held so far. The checkpoints of the
1 GB run of `c512-fast-h20` that broke show what grows before anything is wrong (ledger, 21 Dec 09:40): the root
mean square of every weight matrix is 0.41 at 10 MB, 1.16 at 100 MB (sound, 1.4426) and 2.4 to 2.6 at 361 MB
(broken); the scores' weights 0.55, 2.98, 11.2. The rate times the square root of the number of changes gives
0.42, 1.33, 2.53: the weights walk at random, about `lr` a change, which is what Adam's division makes of a
gradient that is mostly noise. Nothing in the method ever makes a weight smaller. The remedy on the books is
weight decay kept apart from Adam's division (AdamW, Loshchilov and Hutter 2019): each weight is multiplied by
1 - lr * decay before its step. In continual learning the growth of the weights under Adam and its cost are
known (Dohare et al. 2024; Lyle et al. 2023, 2024, who find weight decay with layer normalisation keeps a net
learning; Elsayed et al. 2024 clip the weights instead).

**Hypothesis.** The breakdown is the weights' walk passing what the net can bear, so a net whose weights are
held where a sound net's were does not break down: 1024 cells at 1e-3 run 100 MB sound, plain and with the fast
weights. A walk of steps `lr` shrunk so settles at a root mean square of sqrt(lr / (2 decay)): 0.58 with decay
1.5e-3, and 1.12 with decay 4e-4 (about where the 512-cell run stood at 100 MB, sound). The shrinking takes
1 / (lr * decay) changes to bite (37 and 140 MB at windows of 20 tokens), so at 10 MB the scores should be the
controls' and rung 1 only shows what it costs. If the nets still break down with their weights held, the walk
was a companion of the breakdown and not its cause.

**Control.** `rnn-bptt-lstm-vocab-graph` `c1024` (plain, 1e-3, window 10, 90.0 M FLOPs: 1.8679, 1.7013, broke
at 28 MB). `rnn-bptt-lstm-vocab-graph-overlap` `c1024-fast-h20` (1e-3, 92.8 M: 1.8992, 1.6888, stopped sound at
12.6 MB), `c1024-fast-h20-lr5e-4` (1.9412, 1.7075, 1.4041) and `c512-fast-h20` (31.9 M: 1.8828, 1.6899, 1.4426;
its 1 GB run broke at 280 MB).

**Configs.** `c1024-wd1.5e-3` (the plain run that broke at 28 MB, with the decay), `c1024-fast-h20-wd1.5e-3`,
`c1024-fast-h20-wd4e-4`, `c512-fast-h20-wd4e-4` (32.2 M). One operation more a weight and change: under 1% of
the FLOPs.

**Checks.** With `decay` 0: the parent's losses to the bit, with and without the fast weights. One change with
decay 50 from a state the parent reached: every weight within 1.2e-7 of the parent's step taken on the weight
shrunk (a row of the table by 1 - lr * decay to the power of the changes since it was read; rows not read
untouched). On 3 layers of 32 cells over 6000 tokens the root mean square of W falls from 0.19 to 0.11 with
decay 1 and the loss by 15 to 25 nats of 58000. Type-checked. The gate passes on CPU and GPU but for the FLOPs
count (1.90 and 1.74 times).

## Outcome

Open (21 Dec, enwik9, seed 0). `c1024-wd1.5e-3` is sound past the place its control broke: 1.568, 1.563, 1.518
bits a byte over the stretches to 25.1, 28.2, 31.6 MB, against 1.574, 1.571, 11.16 without the decay; 1.6114 at
31.6 MB. It was 0.014, 0.011 behind the control at 3.16 and 10 MB: the decay costs from the start, sooner than
its time scale said. One run, 3 MB past the control's end; it runs on. `c512-fast-h20-wd4e-4` 1.8851, 1.6937:
0.002, 0.004 behind, and 0.004 behind at 50 MB. At the full rate with the fast weights the decay does not make
1e-3 worth having at 1024 cells: `c1024-fast-h20-wd1.5e-3` 1.9154, 1.7030 was behind the half rate by 14 MB,
`c1024-fast-h20-wd4e-4` 1.8965, 1.6881 was 0.004 ahead of it at 22 MB and falling, as the full rate without
decay did; both stopped. Next, the decay on the half rate, where that has broken: `c1024-fast-h20-lr5e-4-wd1.5e-3`
on enwik9 (the cost) and on babylm seed 0 (the control broke at 79 to 89 MB), and `c2048-lr5e-4-wd1.5e-3`.

22 Dec: the decay keeps runs sound and costs bits; it is not a gain. Seed 0.

| Config | Data | 100 MB | Against |
|---|---|---|---|
| `c1024-wd1.5e-3` (plain, 1e-3) | enwik9 | 1.5287, sound | without decay at 1e-3: broke by 31.6 MB; at 5e-4: 1.4996, sound |
| `c1024-fast-h20-lr5e-4-wd1.5e-3` | babylm | 1.0109, sound | without decay: seed 0 broke at 79 to 89 MB; seed 1 sound, 0.002 ahead |
| `c1024-fast-h20-lr5e-4-wd1.5e-3` | enwik9 | 1.4327 at 89 MB | without decay sound, 0.016 ahead there |

So the hypothesis holds as far as it went (the walk's size is what breaks the runs: holding it keeps them
sound), and the cure costs 0.002 on babylm and 0.016 to 0.029 on enwik9, more than halving the rate does.
`c2048-lr5e-4-wd1.5e-3` was stopped sound at 31.6 MB (1.5714, level with its control), before the place its
control broke (45 to 50 MB), to make room for the layer normalization (`rnn-bptt-lstm-vocab-graph-norm`), which
goes at the same cause without shrinking the weights.
