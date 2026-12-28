# rnn-bptt-lstm-match-tell

**Parent:** rnn-bptt-lstm-match (the normalised LSTM with fast weights, exact gradient over a window of 20 bytes,
and experts for what followed the last 4 to 32 bytes the last time). The diff: what the experts name is given to
the net as input, not only added to the scores.

**Where it came from: the loop that had nothing to read.** The question (25 Dec) was whether more steps of the
net on a byte ("pondering", a loop) can buy data efficiency. Read first, from the sources: Graves's adaptive
computation time found error "fairly similar with and without" on Wikipedia bytes; PonderNet has no language
result; a fixed count does as well as a learned one (Repeat-RNN); looped transformers win at equal weights, not
at equal compute, except PonderLM (2025), where the second pass reads the first pass's predicted distribution.
In this repo tied layers lose after the first megabytes. Then measured on the parent's line (development code,
3 x 90, enwik9, 10 MB, plain net 1.872 at 2.05 M FLOPs; the bar is width: 3 x 100 1.851, 3 x 112 1.831, 3 x 128
1.803):

| a second look | 10 MB | FLOPs |
|---|---|---|
| a second step on every byte | 1.870 | 3.46 M |
| ... on the 25% of bytes where the scores are least sure / that were most surprising / at random | 1.920 / 1.926 / 1.941 | 2.6 M |
| the surprise of the byte just read as an input (Rocki 2016) | 1.877 | 2.05 M |
| a second step that reads the first step's scores (PonderLM's mechanism) | 1.863 | 3.67 M |
| ... with the first step's scores pulled to the byte too (PonderNet's loss, fixed weights) | 1.864 to 1.873 | 3.67 M |
| layers tied (a loop), 4 layers: untied / tied / a shared part plus each layer's own | 1.848 / 1.937 / 1.869 | 2.5 M |
| the window gone through again by the learner (a second step on the same 20 bytes) | 2.36 at 1 MB (plain 2.18) | 4 M |

Nothing: a second look at what the state already holds (the byte, its own scores, the same window) has no new
information, and a step on some bytes only costs 0.05 (the state is then sometimes one step old, sometimes two).
The one thing the state does not hold is what the parent's memory knows: what followed this context the last time.
In the parent that reaches the scores only.

**Idea.** For every order whose present context is known, what goes into the first layer's four parts gets

    said[the byte the order names]            one table of 256 rows for all orders
    sure[order, size of its run of right guesses]

Rows are weights like the others: exact gradient (the parts' pull at that step), the same step and rates, the
same fast part; they start at 0, so the net starts as the parent's. The recurrence can then carry what the
memory said: that the passage is a repeat, what is about to come, that the orders disagree, and it can learn
when the named byte is to be believed in a way a trust by order and run cannot (by which byte, in which state).
`tell`: `none` (the parent, to the bit), `byte`, `run`, `both`.

**Cost.** Look-ups and additions: 4 x 4n operations an order a table a byte, and the step on 256 x 4n + 98 x 4n
more weights: 2.14 M FLOPs a byte against the parent's 2.05 M at 90 cells (4%); 6.91 M against 6.72 M at 180.
Memory: the parent's (8 MB an order), which the FLOPs axis does not charge; see the parent's `idea.md`.

**Checks** (`gradcheck5.py` in the author's notes): with `tell: none` the scores are the parent's to the bit over
20 kB; the gradients of `said` and `sure` against central differences in double precision: 1e-9 at most over 24
entries each; a copy made from `state_dict` mid-stream carries on to the same scores; the development code and
this file give the same scores to the first change (3e-7 after it, rounding) and 2.5327 and 2.5338 bits over
the first 100 kB; `harness.check`: runs, determinism, resume ok, FLOPs reported 2.16 M, counted 1.99 M.

**Development (not runs of the benchmark), enwik9, 10 MB:** 3 x 90: 1.666 against 1.748 for the parent (-0.082);
3 x 180: 1.622 against 1.674 (-0.052). Predicted before the run: 0.005 to 0.02; the size of the gain was not
foreseen. Further hops (the byte the memory names after its own guess, and after that, told through tables of
their own): 1.737 against 1.739 at 5 MB with 3 hops, the same with 6: nothing, closed.

**Predictions for the official runs** (written before them): `l3-90` 10 MB 1.666 +- 0.005; 100 MB 1.50 to 1.53
(parent 1.570: the parent's own gain over its parent shrank from 0.129 to 0.099 between 10 and 100 MB, so
0.082 should become 0.04 to 0.07); `l3-180` 100 MB 1.43 to 1.46 (parent 1.481); `l3-256` 1.40 to 1.43 (parent
1.445). `l3-90-byte` carries most of the gain (over 0.05 at 10 MB), `l3-90-run` under 0.03. babylm `l3-90`
under the parent's 1.062 by 0.01 to 0.04.

## Results

### Official runs, enwik9, 10 MB (26 Dec). Parent `rnn-bptt-lstm-match` `l3-90`: 1.745 (two seeds)

| Config | what the net is told | FLOPs | 10 MB | against the parent |
|---|---|---|---|---|
| `l3-90-run` | each order's run only | 2.08 M | 1.752 | +0.007 |
| `l3-90-byte` | the named bytes only | 2.13 M | 1.668 | -0.077 |
| `l3-90`, seeds 1 and 2 | both | 2.16 M | **1.666** (1.666, 1.666) | -0.079 |
| `l3-90-m12-24` | both, orders 12 and 24 only | 2.13 M | 1.804 | -0.010 against the parent's `l3-90-m12-24` (1.814) |

Predicted: `l3-90` 1.666 +- 0.005 (held); the byte carries most of it, over 0.05 (held: all of it); the run
under 0.03 (held: nothing). With the long orders alone the gain is 0.010: nearly all of it comes from being told
what followed the last 4 to 8 bytes. So what the net gains is a short-context memory it can weigh by its own
state, not knowledge of long repeats: one byte a context, which a trust by order and run uses badly (it cannot
tell a context whose continuation varies from one whose continuation is fixed) and the net uses well.

Development, on top of `l3-90`: a second step on every byte with the memory's word at both steps: 1.734 against
1.739 at 5 MB for 1.7 times the recurrent work. The loop stays closed.

### Official runs, enwik9, 100 MB (27 Dec; one seed each)

| Config | orders | FLOPs | 10 MB | 100 MB | parent `rnn-bptt-lstm-match`, same cells (7 orders) |
|---|---|---|---|---|---|
| `l3-90-m11` | 11, from 3 | 2.19 M | 1.643 | **1.484** | 1.570 at 2.05 M |
| `l3-180-m11` | 11, from 3 | 7.00 M | 1.606 | **1.427** | 1.481 at 6.72 M |

(The parent with 11 orders was run to 10 MB only: 1.735 at 90 cells.) The gain does not fade with the stream as
the parent's own did: 0.09 at 90 cells at 10 MB and at 100 MB. `l3-90-m11` at 2.2 M FLOPs is level with the
parent's 180 cells (1.481 at 6.7 M) and under `rnn-bptt-lstm-norm`'s 256 (1.496 at 12.7 M); `l3-180-m11` at 7 M
is under the parent's 256 cells (1.445 at 12.7 M) and under `rnn-bptt-lstm-norm`'s 360 (1.453 at 23.9 M). 
The 7-order configs (28 Dec; one seed each), beside the parent's at the same orders:

| Config | FLOPs | enwik9 100 MB | parent | babylm 100 MB | parent |
|---|---|---|---|---|---|
| `l3-90` | 2.16 M | **1.503** | 1.570 (-0.067) | **1.035** | 1.062 (-0.027) |
| `l3-128` | 3.86 M | **1.468** | 1.522 (-0.054) | | |
| `l3-180` | 6.95 M | **1.436** | 1.481 (-0.045) | **1.002** | 1.016 (-0.014) |
| `l3-256` | 13.03 M | running (1.356 over the last stretch at 79 MB) | 1.445 | | |

Predicted: `l3-90` 1.50 to 1.53 (held); `l3-180` 1.43 to 1.46 (held); babylm `l3-90` 0.01 to 0.04 under the
parent (0.027). The gain shrinks with width (0.067, 0.054, 0.045) and is about half as large on babylm.

## Limits

- Everything said under the parent's limits holds: the gain rests on memory the FLOPs axis does not charge, and
  enwik9 is rich in repeats.
- It is not a loop. The loops themselves, as far as tried on bytes at 90 cells, do not pay; what is shown is
  what a further step would need: something to read that the state does not hold.
- One seed a config at 100 MB.
