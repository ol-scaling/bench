# rnn-bptt-lstm

**Parent:** rnn-bptt (the rule: truncated backpropagation through time on a recurrent net, the weights changed once
a window). Not a copy of its code: the cell, the depth, the window, the optimiser and the backward pass are new.

**Idea.** A small, dense stack of LSTM layers on bytes, trained by the exact gradient of short windows that do not
overlap: every 10 bytes one change of the weights, from the loss of those 10 bytes, carried back through the states
to the last change and no further. The states and scores worked out as the bytes came are the ones the gradient is
taken at, so a byte costs one pass forward and one back, whatever the window. The step is Adam without a first
moment (beta1 0, beta2 0.9999) at a constant rate: no schedule, no clipping, no weight decay, nothing that depends on
the length of the stream. The backward pass is written out by hand (checked against autograd in float64, to 1e-15),
so its FLOPs are counted and not estimated: the harness counts 0.94 of what `cost()` reports.

The net and the window are those of lstm-compress v3 (Byron Knoll; its source was read, not run): 3 layers of 90
cells, each reading the byte, its own outputs a byte ago and the layer under it; the scores read from all layers;
windows of 10. It steps by plain gradient descent at 0.05 (`l3-90-sgd` here). No neural compressor uses traces: all
of them (lstm-compress, cmix, NNCP) use exact backpropagation through 10 to 100 symbols.

**Why.** The repo's recurrent line is e-prop: a trace that carries each unit's credit through its own state only,
on nets made wide and sparse so that the trace is affordable. `rnn-bptt` was its reference, and the ledger reads it
as "the delay of a window costs more than the bias of a trace". That test had one AdamW step in 64 bytes at
beta2 0.95 with weight decay 0.1, nothing searched, on a one-layer tanh or GRU net. An Adam step has a size set by
the rate and not by the gradient, so one step in 64 bytes moves the weights a sixth as far as one in 10. The
comparison was of step counts, not of rules.

What theory says about the two rules, for a window of K bytes that does not overlap the next:

- *Credit.* The gradient of a byte's loss is a sum over lags j of terms that pass through j steps of the net. The
  window gives all of them exactly up to its start: the loss i bytes before the window's end gets lags 0 to K-1-i.
  E-prop gives, at every lag, only the path through a unit's own state; every path through another unit (in a
  dense gated net, almost all of them) is dropped at every lag from 1 on.
- *Delay.* The K gradients are applied as one step. To first order in the step that is K steps in a row; the
  difference is second order, of size (rate x K x curvature). So delay is free until that product nears 1.
- *Cost.* One pass back a byte, whatever K. The trace costs about as much as the forward pass per unit and
  connection too, so neither rule is cheaper per weight; but the trace needs a wide sparse net to be affordable,
  and the exact gradient does not.

So a window of 10 to 20 should cost nothing in delay and give credit e-prop cannot, at the FLOPs of the forward
pass times three.

**Every run here reads bytes** (256 values, no tokenizer), as do all the runs it is held against below. The same
three learners on one shared tokenizer are compared in the token submissions that name this one as parent.

## Outcome

Bits a byte, cumulative, one seed unless said. FLOPs are a byte, as reported (the harness counts a little less).

### enwik9, the frontier at 10 MB

| Learner (bytes) | Config | FLOPs | 10 MB |
|---|---|---|---|
| this | `l1-90` | 0.45 M | 2.271 |
| this | `l2-90` | 1.12 M | 2.074 |
| this | `l3-90`, 3 seeds | 1.79 M | 1.988 (1.985 to 1.990) |
| this | `l3-128` | 3.19 M | 1.926 |
| this | `l3-180` | 5.75 M | 1.869 |
| this | `l3-256` | 10.78 M | 1.820 |
| this | `l3-360` | 20.17 M | 1.787 |
| this | `l3-512` | 39.12 M | 1.765 |
| e-prop | `rnn-eprop` `dense256` | 0.97 M | 2.974 |
| e-prop | `rnn-eprop-stack-decay` `l1-1k-f32-lr6e-4-d10m` | 2.59 M | 2.460 |
| e-prop | `rnn-eprop-stack-decay` `l4-1k-lr1e-3-d300k` | 5.74 M | 2.239 |
| e-prop | `rnn-eprop-stack-decay` `l4-1k-f32-fb128-lr3e-4-d1m` | 11.05 M | 2.099 |
| e-prop | `rnn-eprop-stack-decay` `l4-1k-f32-fb256-lr3e-4-d1m` | 18.12 M | 2.015 |
| e-prop | `rnn-eprop-stack-decay` `l4-1k-f32-fb512-lr3e-4-d1m` | 32.28 M | 1.978 |
| BPTT, the parent | `rnn-bptt` `gru256` | 2.02 M | 2.592 |
| transformer | `transformer-window` `tiny-s64` | 1.35 M | 2.497 |
| transformer | `transformer-window` `tiny-s32` | 1.97 M | 2.444 |
| transformer | `transformer-window` `small-s128` | 9.70 M | 2.389 |
| transformer | `transformer-window` `small-s32` | 26.46 M | 2.258 |
| transformer | `transformer-window` `l8w512-s64` | 788.89 M | 2.107 |

The e-prop and transformer rows are each family's frontier among its byte runs in this repo at 10 MB (187 and 25
runs). At equal FLOPs this is 0.47 bits under e-prop (1.79 M against 2.59 M) and 0.37 under at 5.7 M; `l3-90` at
1.79 M is level with e-prop at 32 M, and `l3-180` at 5.75 M is under every run of any kind in the repo at 10 MB,
the 789 M transformer included. The spread between three seeds is 0.005.

### enwik9 at 100 MB (18 Dec, 19:35; every run done)

The other columns are the repo's byte runs at 100 MB:
e-prop (`rnn-eprop-stack-decay`) at 2.59 M (`l1-1k-f32-lr6e-4-d10m`), 5.74 M (`l4-1k-lr1e-3-d300k`), 11.05 M
(`l4-1k-f32-fb128`) and 18.12 M (`l4-1k-f32-fb256`); transformers at 1.35 M (`transformer-window` `tiny-s64`),
8.90 M, 19.29 M and 560 M (`transformer-pretrain` `small`, `medium`, `l10w640`).

| Config | FLOPs | at | this | e-prop 2.6 M | 5.7 M | 11 M | 18 M | transf. 1.35 M | 8.9 M | 19 M | 560 M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `l1-90` | 0.45 M | **100 MB, done** | **2.105** | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |
| `l2-90` | 1.12 M | **100 MB, done** | **1.911** | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |
| `l3-90`, 3 seeds | 1.79 M | **100 MB, done** | **1.839** (1.835 to 1.841) | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |
| `l3-128` | 3.19 M | **100 MB, done** | **1.785** | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |
| `l3-180` | 5.75 M | **100 MB, done** | **1.748** | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |
| `l3-256` | 10.78 M | **100 MB, done** | **1.723** | 2.189 | 2.023 | 1.902 | 1.825 | 2.197 | 2.108 | 2.015 | 1.678 |

At 10 MB `l3-360` (20.17 M) is at 1.787 and `l3-512` (39.12 M) at 1.765; they are not carried further on a CPU.

At 100 MB three layers of 256 cells, at 10.78 M FLOPs, are at 1.723: 0.18 under e-prop at 11 M and level with
the transformer at 289 M (1.724); only the transformer at 560 M is ahead (1.678). Three layers of 180 cells, at
5.75 M FLOPs, are at 1.748: 0.275 under e-prop at the same FLOPs and under every e-prop run in the repo at any
FLOPs. Three layers of 90 cells, at 1.79 M FLOPs, are at 1.839 (three seeds, 0.006 apart): e-prop
needs 18 M for 1.825 and the transformers 124 M for 1.827 (`l6w384`). Two layers of 90 cells, at 1.12 M FLOPs, are level with e-prop at 11 M (1.911 against 1.902) and 0.28
under e-prop at 2.59 M; one layer, at 0.45 M, is under every e-prop and transformer byte run below 3.6 M. The
leads over e-prop shrink with length at every size: one layer against e-prop at 2.59 M, 0.19 at 10 MB and 0.08 at
100 MB; at 5.7 M, 0.37 and 0.28; at 11 M, 0.28 and 0.18. E-prop's nets have 1000 units a layer and more room to
grow into; these have at most 256. Width also pays less here than on the first 10 MB: from 180 to 256 cells is
0.025 for 1.9 times the FLOPs.

**The 256-cell run is coming apart at the end (found 19 Dec).** Its log loses to `l3-180` over the last 20 MB
(1.793 and 1.758 against 1.752 and 1.748 for 79 to 89 and 89 to 100 MB), and going on from its 100 MB checkpoint
gives 2.44 on the next MB. So 1.723 is the score of a run that would not have lasted, and is not evidence that
this width works at this rate. The cause is in every run here: the weights' root mean square is 0.9 at 10 MB and
3.0 at 100 MB at every width, which is `lr` times the root of the number of changes. At a fixed rate the weights
are a random walk, and a cell that sums n of them is hit first when n is large. The large transformers learn slowly at first and pass everything late (1.678 at
100 MB, at 300 times the FLOPs).

### babylm (the same configs, untouched)

At 10 MB: `l1-90` 1.513 at 0.45 M, `l3-90` 1.353 at 1.79 M, `l3-180` 1.285 at 5.75 M; e-prop's frontier there is
1.713 at 2.59 M, 1.530 at 5.74 M, 1.439 at 11.05 M, and the transformers' 1.673 at 1.97 M, 1.571 at 9.70 M, 1.426
at 789 M. At 100 MB, with e-prop at 2.59 M (`rnn-eprop-gate-fast` `g1k-f32`),
5.74 M and 9.34 M (`rnn-eprop-stack-decay` `l4-1k`, `l4-1k-f64`) and transformers at 1.35 M, 8.90 M and 19.29 M:

| Config | FLOPs | at | this | e-prop 2.6 M | 5.7 M | 9.3 M | transf. 1.35 M | 8.9 M | 19 M |
|---|---|---|---|---|---|---|---|---|---|
| `l1-90` | 0.45 M | **100 MB, done** | **1.355** | 1.473 | 1.355 | 1.315 | 1.423 | 1.274 | 1.231 |
| `l3-90` | 1.79 M | **100 MB, done** | **1.224** | 1.473 | 1.355 | 1.315 | 1.423 | 1.274 | 1.231 |
| `l3-180` | 5.75 M | **100 MB, done** | **1.182** | 1.473 | 1.355 | 1.315 | 1.423 | 1.274 | 1.231 |

On babylm at 100 MB one layer at 0.45 M is level with e-prop at 5.74 M, and three layers of 90 at 1.79 M are 0.09
under e-prop at 9.34 M and level with the transformer at 19.3 M (1.231). Three layers of 180 at 5.75 M (1.182) are
0.17 under e-prop at the same FLOPs and level with the transformer at 124 M (1.176). The transformer line is
stronger here than on enwik9: at 289 M and 560 M it is ahead of everything in this folder (1.129, 1.101).

### What the gain is made of: one change at a time, `l3-90`, enwik9, 10 MB

| Changed | Config | FLOPs | 1 MB | 10 MB |
|---|---|---|---|---|
| nothing | `l3-90` | 1.79 M | 2.270 | 1.989 |
| window 1: the one-step rule | `l3-90-h1` | 5.24 M | 2.459 | 2.487 |
| window 2 | `l3-90-h2` | 3.32 M | 2.306 | 2.226 |
| window 5 | `l3-90-h5` | 2.17 M | 2.239 | 2.042 |
| window 20 | `l3-90-h20` | 1.60 M | 2.360 | 1.984 |
| window 40 | `l3-90-h40` | 1.50 M | 2.498 | 2.011 |
| plain gradient descent, 0.05 | `l3-90-sgd` | 1.53 M | 2.420 | 2.048 |
| Adam with a first moment (0.9, 0.999) | `l3-90-adam-m` | 1.89 M | 2.340 | 2.057 |
| rate 3e-3 | `l3-90-lr3e-3` | 1.79 M | 2.176 | 2.034 |
| rate 3e-4 | `l3-90-lr3e-4` | 1.79 M | 2.696 | 2.103 |

- **Credit is most of it.** With the same net and optimiser, a window of 2 is 0.24 bits behind a window of 10, and
  the one-step rule 0.50. The repo's own ablation priced the e-prop trace at 0.06 bits against no trace at
  all (`rnn-eprop-stack-trace`, 10 MB): the trace carries a small part of what the exact gradient of ten bytes
  carries.
- **At 100 MB the window of 20 is ahead**: `l3-90-h20` ends at 1.809 against 1.839 for the window of 10, at 1.60 M
  FLOPs against 1.79 M. Level at 10 MB, 0.03 ahead at 100 MB: longer credit pays more as the model gets better. (One seed of `l3-90-h20`;
  on babylm 1.209 against 1.224.)
- **Delay costs nothing up to 20 bytes**, as the second-order argument says: 20 is level with 10 at 10 MB (and
  cheaper, since the step is made half as often), though it starts slower (0.09 behind at 1 MB, with half the
  changes); 40 is 0.02 behind. The FLOPs differ between windows only by the optimiser's step, which is dense and
  made once a window; with plain gradient descent they are equal.
- **The optimiser is worth 0.06**: Adam without a first moment against plain gradient descent. A first moment
  loses that again. This is a diagonal rescaling (rare bytes' rows of the table, gates against the new value);
  nothing here goes beyond the diagonal.
- **No constant rate is right at both ends**: 3e-3 is 0.094 ahead at 1 MB and 0.045 behind at 10 MB.
- **Width keeps paying**: 90, 128, 180, 256, 360, 512 cells give 1.989, 1.926, 1.869, 1.820, 1.787, 1.765 at
  10 MB.

### Two measurements of what limits this learner (not runs of the submission; scripts and logs outside the repo)

- *More passes do not help.* The same 3 x 90 net trained offline on the first 10 MB (64 streams, Adam, 20 and 30
  passes) fits them at 1.81 and 1.76, and gives 2.00 and 1.98 on the next megabyte with its weights fixed, 1.98
  when it goes on learning there as this submission does. This submission after its one pass gives 1.89 on the same
  megabyte. Twenty passes over the past overfit a net of this size; the one pass, which scores every byte before
  learning from it, does not. So the IDEAS.md rule "no replay" costs nothing here.
- *Every byte's gradient is needed.* Doing the pass back on one window in two (the others only read) costs 0.16
  bits at 10 MB; spending the FLOPs saved on a wider net (110 cells) recovers 0.04 of it.

## Limits and what is not shown

- One seed except `l3-90` (three, to 100 MB). CPU runs (one thread, as the harness sets), about 0.3 ms a byte at 3 x 90.
- At 100 MB and beyond the small nets must run out of room; the frontier there is being measured, not assumed.
- The net is the compressor's and the rate was searched over three values on enwik9 only; babylm runs the same
  configs untouched.
- Wider than 256 cells a CPU is slow (a dense product a layer and byte); nothing here is recorded as a CUDA graph.
- Not compared: e-prop on this dense LSTM (its trace for an LSTM with a layer under it is not the repo's rule), and
  backpropagation on the repo's sparse gated stack.
