# A wide LSTM with most of its recurrent weights left out from the start

Parent: `rnn-bptt-lstm-vocab-graph-norm` (the LSTM stack on tokens with layer normalization and fast weights).

## Why

Wide nets end lower but start slower. At 100 MB on enwik9 the one-step nets score 1.3984 (3 x 512), 1.3681
(3 x 1024) and 1.3463 (3 x 2048), but on the cumulative score 3 x 1024 passes 3 x 512 only at 9 MB and 3 x 2048
at 18 MB. Is the slow start a matter of how many weights there are to learn, or of the width itself?

## Idea

Leave most of W out from the first byte: each of the four parts of each cell reads a random `density` of its
layer's inputs, the same number for every part, fixed for the whole run. The weights left out are 0 and are
never stepped. No rewiring yet: this is the static sparse net, the simplest member of the family.

Prior work, read before building:

- Demeester et al. 2018, "Predefined Sparseness in Recurrent Sequence Models": a fixed sparse LSTM against a
  dense one with as many weights; the sparse one about 1 perplexity point better without finetuning.
- Zhu and Gupta 2017, "To prune, or not to prune": large sparse nets beat small dense ones with as many nonzero
  weights (there by pruning during training, which starts dense and so keeps our slow start; not used here).
- Mocanu et al. 2018 (SET), Evci et al. 2020 (RigL), Liu et al. 2021 (Selfish-RNN): sparse from the start with
  rewiring as training goes. The next step if the static net shows something.
- Dey et al. 2024, "Sparse maximal update parameterization": with a static random mask, start the weights by
  the inputs kept and take the rates of the dense net with that many inputs. So the first config has the rate of
  3 x 512 and 3 x 1024 (lr 2e-3, settle 2e4), not that of dense 3 x 2048 (lr 1e-3, settle 6e4).

What is not sparse: the table (a row of 4 x cells numbers a token and layer) and the scores' weights. At 2048
cells they hold more weights than W does, so a net at density 0.25 does not have the weight count of 3 x 1024.

## Hypothesis

If the slow start comes from W's weight count, 3 x 2048 at density 0.25 starts like 3 x 1024 (1.8835 at
3.16 MB, 1.6627 at 10 MB) or better and keeps a wide net's later gains. If it starts like dense 3 x 2048, the
slow start comes from the width (the table, the scores, the normalization over more cells), not from W.

## Control

Dense 3 x 2048 at the same rate (`c2048-fast-h20-lr2e-3-s2e4-norm`): 1.9411 at 3.16 MB, 1.6802 at 10 MB, 1.3502
at 100 MB; at its best rate (`c2048-fast-h20-s6e4-norm`): 1.9553, 1.6866, 1.3463. Dense 3 x 1024: 1.8835, 1.6627,
1.3681. The compute is the dense net's (the products are done with full matrices).

## Configs

- `c2048-fast-h20-lr2e-3-s2e4-norm-d25`: density 0.25, the first.
- `c2048-fast-h20-lr2e-3-s2e4-norm-d25-b4`, `-d25-b2`: the same with W's steps 4 and 2 times as long (`boost`).
- `c2048-fast-h20-lr2e-3-s2e4-norm-d50-b2`: density 0.5, W's steps twice as long.
- `c2048-fast-h20-lr2e-3-s2e4-norm-d50`, `-d10`, `c2048-fast-h20-s6e4-norm-d25`: not run yet.

Why `boost` (28 Dec, added after the first points). The first runs, without it, started slower than the dense
net: at 1.58 MB density 0.25 had 2.2812 and density 0.5 2.2008, against 2.1399 dense (those runs were of the
code before `boost` and are not kept). That is what the rate predicts: Adam moves each weight about `lr` a
change, so a part that reads a quarter of the inputs has its sum moved a quarter as far. The sparse net was
given the dense net's rate for each weight, which is a quarter of its rate for each cell. The paper's rule is a
rate of 1 / density for the sparse weights, which I had read wrongly as "the dense net's rate"; `boost` 4 at
density 0.25 is that rule, applied to W alone.

## Checks

With `density` 1 and `boost` 1 the scores equal the parent's to the bit (3000 bytes).
At density 0.25 every part of every cell
keeps the same number of inputs; the weights left out, their fast parts and their mean squares are 0 after 3000
bytes; saving and loading gives the same scores. The gradient is the parent's, times the mask.

`harness.check` on 2000 bytes, CPU and GPU, `c2048-fast-h20-lr2e-3-s2e4-norm-d25`: runs, determinism and resume
ok; flops reported 303.2 M, counted 2.02 times that, over the 1.5 allowed. The parent's dense config gives the
same 2.02 on the same bytes (301.5 M reported): the first 2000 bytes are one token a byte, and cost() takes a
token as 2.5 bytes. The mask adds 1.7 M.

## Outcome

Rung 1, enwik9, seed 0, 3 x 2048, at 3.16 / 10 MB (gap against the dense control at the same rate, then the
projected gap):

| Config | 3.16 MB | 10 MB | Gaps | Projected |
|---|---|---|---|---|
| dense, same rate (control) | 1.9411 | 1.6802 | | |
| dense 3 x 1024 | 1.8835 | 1.6627 | | |
| `d50-b2` | 1.9437 | 1.6877 | +0.0026, +0.0075 | +0.017 |
| `d25-b2` | 1.9495 | 1.6924 | +0.0084, +0.0122 | +0.020 |
| `d25-b4` | 1.9671 | 1.7072 | +0.0260, +0.0270 | +0.029 |
| `d25` (boost 1) | 2.0234 | 1.7204 | +0.0823, +0.0402 | -0.044 |

The hypothesis fails: no sparse net starts faster than the dense net of its width, and all are well behind the
dense net of half the width. The slow start of a wide net is not the number of recurrent weights. With longer
steps the sparse net tracks the dense one closely and then falls slowly behind; the three boosted runs are
stopped. Without them (`d25`) it starts far behind and closes fast, so the rule projects a win; it ran on, and
at 20 MB it is still 0.0345 behind (1.5957 against 1.5612): the gap stopped closing and the run is stopped.
`d50` at boost 1: 1.9729 / 1.6929 (gaps +0.0318, +0.0127), the same shape and no faster start; stopped at
10 MB. Learned rewiring (step 2) is not built.
