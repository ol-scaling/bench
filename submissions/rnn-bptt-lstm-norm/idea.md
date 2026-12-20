# rnn-bptt-lstm-norm

**Parent:** rnn-bptt-lstm-fast. The gradient is still exact over the window and the step is the parent's (a slow
and a fast, decaying part; the fast rate learned). The diff is in the net, and one switch on the slow rate.

**Idea.** Make the net not depend on the size of its weights, so that it can be made wider and run longer. Three
switches, each from Bellard's NNCP (Lossless Data Compression with Neural Networks, 2019, section 2), read there
and not taken from memory:

- `norm`: each of a layer's four parts (forget, in, out, new) is brought to mean 0 and deviation 1 over the
  layer's cells, then given a gain and a bias a cell.
- `bound`: `c = f c + min(1 - f, i) j` and `h = o c`. The cell stays within -1 and 1 without a tanh.
- `dense`: a layer reads every layer under it, not only the one just under.

And `decay`: the slow part's rate as `lr / sqrt(1 + bytes / decay)`, as in rnn-eprop-stack-decay. With all four
off this is the parent to the bit (config `parent`; checked over 30 kB).

**Where it came from: four probes of the parents' finished runs** (frozen checkpoints at 10 MB and 100 MB of
enwik9; instruments outside the repo). Each had a prediction written first.

1. *The state is a memory of about 50 bytes.* Weights frozen, the state set to zero every 4000 bytes, the loss
   kept by distance from the reset, less the loss of the same net never reset: 0.1 at 12 to 20 bytes, under 0.01
   beyond 80 to 120, 0.000 beyond 300, for every net. Predicted (flat beyond 300). Everything older than a line
   of text reaches these nets through their weights.
2. *A third to a half a bit of the score is adaptation.* The megabyte after 100 MB, frozen against still learning:
   `rnn-bptt-lstm` 3 x 90 2.167 / 1.794, 3 x 180 2.094 / 1.785; `rnn-bptt-lstm-fast` 3 x 90 2.175 / 1.703, 3 x 180
   2.068 / 1.624. Predicted 0.10 to 0.25; it is 0.31 to 0.47.
3. *Nothing read long ago is kept, and no skill is lost.* The 3 x 90 net at 100 MB scores 2.184 on bytes 5 to 6 MB
   and 2.167 on text it has not seen; the net at 10 MB scored 2.305 on those old bytes. Predicted. On the megabyte
   just before the checkpoint the frozen net is at 1.984: the slow weights hold 0.18 of recency.
4. *The weights walk.* Their root mean square is 0.9 at 10 MB and 3.0 at 100 MB in every net at every width:
   `lr` times the root of the number of changes. Not predicted. A cell sums a row of W, so what its gates are
   given grows with the stream and with the width; outputs shrink (rms 0.15 to 0.06) as gates close. The
   grandparent's 3 x 256 run loses to its 3 x 180 from 79 MB on and does not go on from its checkpoint (2.44 on
   the next megabyte).

One more test, of the obvious cure, which half failed: going on from the checkpoints with the slow rate lowered.
Predicted: a tenth of the rate is better from 100 MB. Measured, per megabyte against the control: at 3e-4, worse
for 3 MB (+0.015, +0.067, +0.022) then better (-0.031, -0.024); at 1e-4 worse or level throughout. From 10 MB, 3e-4
is 0.03 to 0.04 better from the second megabyte on. So a lower rate later is right, by about 3 and not by 10, and
dropping it costs first.

**Why normalisation is the fix that follows.** With the parts normalised, the net's output does not change when
W and the table of a layer are scaled together. A walk that grows them then cannot saturate a gate; it only
makes each step smaller relative to the weight, as 1 / |w|, that is as one over the root of the changes. The
schedule the e-prop runs needed by hand comes from the geometry, and it is the same at every width. What
normalisation does not cover (gains, biases, the scores' weights) is what `decay` is there to measure.

**Checks.** Backward pass against autograd in float64, all 8 settings of the three switches, 3 shapes: largest
relative error 3e-15. `harness.check` passes (`l3-90`, `l3-90-d3m`, `l5-128`). Reported FLOPs 2.05 M a byte at
3 x 90 (the harness counts 1.91 M).

## Results

Development runs (the same code before it was copied here; 3 x 90, window 20, enwik9, 10 MB; not runs of the
benchmark): all off 1.924 (the parent's `l3-90-h20`: 1.923), `norm` 1.895, `bound` 1.912, `dense` 1.909, `norm` +
`bound` 1.885, all three 1.877. With `norm` + `bound` the score is 1.885 at `lr` 1e-3 and at 3e-3 (W's rms 0.68
and 2.11) and 1.950 at 3e-4: the weights' size sets the relative rate.

### Official runs, enwik9, 10 MB (19 Dec; the runs to 100 MB are on their way)

Parent: `rnn-bptt-lstm-fast` `l3-90-h20`, 1.927 over three seeds (1.923, 1.927, 1.931) at 1.80 M FLOPs.

| Config | what is on | FLOPs | 10 MB | against the parent |
|---|---|---|---|---|
| `l3-90-bound` | bounded cell | 1.80 M | 1.913 | -0.014 |
| `l3-90-dense` | dense layers | 2.02 M | 1.914 | -0.013 |
| `l3-90-norm` | normalisation | 1.83 M | 1.892 | -0.035 |
| `l3-90-nb` | normalisation, bounded cell | 1.83 M | 1.886 | -0.041 |
| `l3-90`, seeds 1 and 2 | all three | 2.05 M | **1.875** (1.874, 1.876) | -0.052 |
| `l3-90-lr3e-3` | all three, three times the rate | 2.05 M | 1.884 | -0.043 |
| `l3-90-d1m` | all three, slow rate falling from 1 MB | 2.05 M | 1.870 | -0.057 |

Predicted for `l3-90`: 1.877 +- 0.005. Normalisation is most of the gain; the three add up to within 0.01 of their
sum. On babylm at 10 MB `l3-90` is at 1.266 (parent `l3-90-h20`: 1.304).

**babylm, 100 MB (20 Dec): `l3-90` 1.111 at 2.05 M FLOPs**, against 1.144 for the parent's `l3-90-h20` at 1.80 M. On
bytes that is under every e-prop run (best 1.315 at 9.34 M) and under the transformer at 289 M (1.129); only the
transformer at 560 M is ahead (1.101).

Predictions for 100 MB, written before the first run: `l3-90` 1.68 to 1.70 (parent `l3-90-h20`: 1.728 over three
seeds); `l3-180` under 1.63; `l3-256` at least 0.02 under `l3-180` and not losing to it late; `decay` 3e6 between
-0.04 and +0.01 against none.

### Tried beside it and closed (development code, not runs of the benchmark)

- *A stack on a slower clock.* A second stack that ticks every 4 to 32 bytes, reads the byte stack, is held
  between ticks, and is trained by the exact gradient of its own window of 20 ticks (no gradient into the byte
  stack). Reason to try: the state's reach does not grow past about 100 bytes with the window (windows of 1, 5,
  10, 40 bytes: reset cost at 20 to 30 bytes 0.00, 0.014, 0.027, 0.061; at 120 to 200 bytes 0.001 to 0.003 for
  all). Result at 5 MB, 3 x 90 beside it: 1.950 to 1.961 at four periods and three sizes against 1.958 without.
  Nothing. A fourth layer at the byte clock: 1.928.

## Limits

- Normalisation, the bounded cell and dense connections are established (Ba et al. 2016; Melis et al. 2017;
  Graves 2013), and their use together for one-pass compression is NNCP's. What is new here is the measurements
  that say why they are needed (the walk) and the exact backward pass by hand in this harness.
- One dataset in development (enwik9); babylm runs the same configs untouched.
- The state remains a 50-byte memory. Nothing here gives the net a longer one.
