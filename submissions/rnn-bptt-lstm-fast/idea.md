# rnn-bptt-lstm-fast

**Parent:** rnn-bptt-lstm. The net, the passes and the gradient are the parent's; the diff is in the step.

**Idea.** Each weight is a slow part plus a fast part. Both take every step, the slow part at the parent's rate,
the fast part at its own; and at every change the fast part falls back toward zero by a fixed fraction. The
gradient is taken once, at the sum, as in the parent: no pass is added. The fast rate is not set by hand: it is
moved by its own gradient, which is the window's gradient times the fast part (one dot product a change).

**Where it came from.** Three measurements on the parent, each made to test a prediction (two of which failed).

1. *More passes over the past do not help.* The parent's 3 x 90 net trained offline on the first 10 MB of enwik9
   (20 and 30 passes) fits them at 1.81 and 1.76 and gives 1.98 on the next megabyte, fixed or still learning; the
   parent after one pass gives 1.89 there.
2. *Every byte's gradient is needed.* The pass back on one window in two costs 0.16 bits at 10 MB (predicted: under
   0.02 late in the stream). A wider net at the same FLOPs does not make it up.
3. *An average of the weights is far worse than the weights.* Predictors on the mean of the parent's weights over
   its last 0.3% to 30% of changes, run beside it, were to show the iterate's noise (Polyak, Ruppert: the average
   should be better). At 10 MB the weights score 1.925 over the last 250 kB; their mean over the last 30 kB, 2.171;
   over the last 3 MB, 2.205. No average was ever better, at any of three rates.

Read together: a quarter of a bit of what the parent scores is not in its slowly improving model at all. It is in
what the last few kilobytes did to the weights. A learner at a constant rate is two things in one set of weights,
a model of the language and a memory of the page, and one rate has to serve both: large enough to follow the
page, small enough not to shake the model. (Dynamic evaluation, Krause et al. 2018, found the same from the other
side: a trained model gains from following its test text.)

**The model.** Let the best weights drift in two ways: slowly and for good, and quickly and back. Slow: a random
walk. Fast: a walk pulled back to zero. The filter for that model, with the diagonal scaling Adam already has,
keeps the two parts apart: each takes the scaled gradient at its own gain, and the fast part decays.

    fast <- (1 - decay) fast - fast_rate * g / rms(g)
    slow <- slow - lr * g / rms(g)                      weight = slow + fast

**The fast rate from the stream.** The fast part is linear in its rate (to first order: the gradients' own
dependence on it is dropped), so d loss / d log(rate) = g . fast. The log of the rate takes a step of `meta`
against that, divided by its running root mean square. A rate learned this way is known to be short-sighted when
its effect lasts (it shrinks a learning rate that would pay later); here the effect lasts 1 / decay changes by
construction, so the one-step gradient is the right one. The slow rate is not learned this way, for that reason.

## Outcome

enwik9, bytes, cumulative bits a byte. FLOPs a byte as reported (the harness counts 0.88 of it).

### At 10 MB, against the parent

| Net | Parent | FLOPs | This | FLOPs | Gain |
|---|---|---|---|---|---|
| 1 x 90 | 2.271 | 0.45 M | 2.176 | 0.57 M | 0.095 |
| 2 x 90 | 2.074 | 1.12 M | 1.998 | 1.38 M | 0.076 |
| 3 x 90, 3 seeds each | 1.988 (1.985 to 1.990) | 1.79 M | 1.928 (1.923 to 1.933) | 2.19 M | 0.060 |
| 3 x 90, window 20 (`l3-90-h20`) | 1.984 | 1.60 M | 1.923 | 1.80 M | 0.061 |

The fast part costs FLOPs (6 to 8 operations a weight, once a window): 22% at a window of 10. At equal FLOPs:
`l3-90-h20` here, at 1.80 M, against the parent's `l3-90` at 1.79 M: 1.923 against 1.988. The parent needs 128
cells and 3.19 M to reach 1.926. On babylm (untouched configs) 1 x 90 at 10 MB: 1.447 against 1.513.

Also at 10 MB: 3 x 128, 1.866 against 1.926; 3 x 180, 1.817 against 1.869; babylm 3 x 90, 1.301 against 1.353.

### At 100 MB (18 Dec, 17:45): the gain lasts, and is larger

| Net | Dataset | Parent | FLOPs | This | FLOPs | Gain at 100 MB | at 10 MB |
|---|---|---|---|---|---|---|---|
| 1 x 90 | enwik9 | 2.105 | 0.45 M | 1.994 | 0.57 M | 0.111 | 0.095 |
| 2 x 90 | enwik9 | 1.911 | 1.12 M | 1.809 | 1.38 M | 0.102 | 0.076 |
| 3 x 90, 3 seeds each | enwik9 | 1.839 (1.835 to 1.841) | 1.79 M | 1.747 (1.744 to 1.749) | 2.19 M | 0.092 | 0.060 |
| 3 x 90, window 20 (`l3-90-h20`), 3 seeds here | enwik9 | 1.809 | 1.60 M | **1.728** (1.716, 1.732, 1.737) | 1.80 M | 0.081 | 0.061 |
| 3 x 90, window 20 | babylm | 1.209 | 1.60 M | 1.144 | 1.80 M | 0.065 | 0.053 |
| 3 x 128 | enwik9 | 1.785 | 3.19 M | 1.703 | 3.85 M | 0.082 | 0.060 |
| 3 x 180 | enwik9 | 1.748 | 5.75 M | **1.674** | 6.82 M | 0.074 | 0.052 |
| 1 x 90 | babylm | 1.355 | 0.45 M | 1.283 | 0.57 M | 0.072 | 0.066 |
| 3 x 90 | babylm | 1.224 | 1.79 M | 1.157 | 2.19 M | 0.067 | 0.052 |

At equal FLOPs: `l3-90-h20` here, at 1.80 M, against the parent's `l3-90` at 1.79 M (three seeds each): **1.728 against
1.839**. The three seeds here are 0.021 apart (1.716, 1.732, 1.737); the figure first written in this file, 1.716, was
the best of them. The parent needs three layers of 180 cells and 5.75 M FLOPs for 1.748.

For scale, at 100 MB on bytes, enwik9: three layers of 180 at 6.82 M (1.674) are under every run in the repo,
the largest transformer included (`transformer-pretrain` `l10w640`, 1.678 at 560 M FLOPs). 1.728 at 1.80 M is
under every e-prop run (best 1.825 at 18.12 M) and level with the transformer at 289 M (`l8w512`, 1.724). Two
layers of 90 at 1.38 M (1.809) are under e-prop's best too; one layer at 0.57 M (1.994) is under e-prop at 5.74 M
(2.023) and the transformer at 19.3 M (2.015). babylm: 1.157 at 2.19 M is under e-prop's best (1.315 at 9.34 M) and
the transformer at 124 M (1.176), behind those at 289 M and 560 M (1.129, 1.101).

`l3-90-h40` ends at 1.722 at 1.60 M FLOPs (one seed): level with the window of 20 (predicted: within 0.015), after
being 0.039 behind it at 10 MB. `l3-180-h20` ends at 1.667 at 5.78 M (one seed) against 1.674 for the window of 10 at 6.82 M: 0.007, where 0.03 was
predicted. The window matters less at 180 cells than at 90.

**The window.** With the parent a window of 20 was level with 10 at 10 MB; at 100 MB it is 0.030 ahead (1.809
against 1.839), and with the fast part 0.019 ahead (1.728 against 1.747, three seeds each), at fewer FLOPs both times. On babylm:
0.015 with the parent (1.209 against 1.224) and 0.013 with the fast part (1.144 against 1.157). Longer credit
pays more the better the model is, but slowly: 40 against 20 is +0.039 at 10 MB and -0.006 at 100 MB.

### What it is made of (`l3-90`, 10 MB, one seed)

| | Config | 10 MB |
|---|---|---|
| the parent | `rnn-bptt-lstm` `l3-90` | 1.989 |
| the parent at 3e-3 | `rnn-bptt-lstm` `l3-90-lr3e-3` | 2.034 |
| rate learned, from 1e-3 | `l3-90` | 1.927 |
| rate learned, from 1e-2 | `l3-90-from1e-2` | 1.913 |
| rate learned, one a tensor | `l3-90-each` | 1.927 |
| rate fixed at 3e-3 | `l3-90-fixed3e-3` | 1.914 |
| fixed, decay 1e-3 / 1e-1 / 1e-4 (not 1e-2) | `l3-90-fixed3e-3-d*` | 1.918 / 1.946 / 1.982 |
| learned, decay 1e-3 / 1e-1 | `l3-90-d1e-3`, `-d1e-1` | 1.940 / 1.959 |
| fixed, on the recurrent weights only | `l3-90-fixed3e-3-rec` | 1.925 |
| fixed, on the scores' weights only | `l3-90-fixed3e-3-out` | 1.952 |
| fixed, on the byte tables only | `l3-90-fixed3e-3-table` | 1.957 |

- **It is not a larger step.** The parent at 2e-3 and 3e-3 is worse than at 1e-3 (1.998 in a development run,
  2.034). A fast part that does not forget (decay 1e-4) is nearly back at the parent (1.982). The gain needs the
  forgetting.
- **The rate need not be searched.** Learned from a start three times under and three times over, it ends at
  2.6e-3 and 3.2e-3, where a search over fixed rates has its best (2e-3: 1.920, 3e-3: 1.914, 5e-3: 1.925, in
  development runs), and scores within 0.013 of the best fixed rate.
- **One rate a tensor buys nothing**, though the rates it picks differ by orders of magnitude (about 2e-2 for the
  top layer's table, 1e-3 for recurrent weights, zero for biases). The loss is flat in where the memory sits: on
  the recurrent weights alone it is 0.011 from all.
- **The decay is still a constant.** 1e-3 to 1e-2 a change (memories of 1 to 10 kB at a window of 10) is flat for a
  fixed rate; 1e-1 is too short. With the learned rate 1e-2 is better than 1e-3 by 0.013. Its own gradient would
  need one more tensor a weight; not done.

## Limits and what is not shown

- At 100 MB every size run is in and ahead of its parent by 0.07 to 0.12; the gain is a little smaller at 128 and
  180 cells (0.08, 0.07) than at 90 (0.09 to 0.11). Wider than 180, and beyond 100 MB, nothing is run.
  Three seeds of `l3-90` at 100 MB, 0.005 apart; three of `l3-90-h20`, 0.021 apart. Every other config: one seed.
- The slow rate is the parent's constant; nothing here says it is the right one once the fast part has taken over
  the following.
- `meta` (1e-3) is a constant too: with 3e-3 the learned rate ends higher (3.5e-3) and the score is the same to
  0.004 (development run).
- Not held against e-prop or the transformers separately: the parent's tables do that, and this is under the
  parent in each row measured.
