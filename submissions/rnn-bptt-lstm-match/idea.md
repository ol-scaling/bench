# rnn-bptt-lstm-match

**Parent:** rnn-bptt-lstm-norm. The net, the exact gradient over the window and the step are the parent's. The diff
is a memory beside the net: what followed long contexts, added to the scores as experts.

**Why (measured on the parent, not assumed).** Probes of the parent's nets after 100 MB of enwik9, next megabyte:

| net | frozen | live | state reset: cost at 20-30 / 50-80 / 120-200 / 300+ bytes | frozen, on text read 95 MB before |
|---|---|---|---|---|
| 3 x 90 | 2.054 | 1.611 | 0.201 / 0.047 / 0.008 / 0.001 | 2.069 |
| 3 x 180 | 1.903 | 1.473 | 0.074 / 0.008 / 0.000 / 0.000 | 1.923 |
| 3 x 256 | 1.819 | 1.417 | 0.088 / 0.018 / 0.002 / 0.000 | 1.850 |

The state remembers about a line. The weights follow the text (0.4 bits of the score is that) but keep statistics,
not text: text read before is predicted no better than new text. So nothing in the net can say "this exact passage
has been here before". How much that costs is a property of the stream, and was measured before anything was built:
beside the live net, a match model over all of the stream seen (the byte that followed the last 12 or 24 bytes the
last time), mixed in hindsight with one weight for each size of run.

| net, after 100 MB | net alone | context of 12 known | saved by the mix, 12 | saved, 24 |
|---|---|---|---|---|
| 3 x 90 | 1.611 | 51% of bytes | 0.113 | 0.062 |
| 3 x 180 | 1.472 | 51% | 0.079 | 0.048 |
| 3 x 256 | 1.417 | 51% | 0.067 | |

Where the last 24 bytes are known (8% of the bytes) the guess is right 89 to 100% of the time and the net pays
0.6 to 1.2 bits a byte. Width buys this back slowly (0.113, 0.079, 0.067): at 256 cells the gap is what the
last e-fold of FLOPs bought (0.074).

**Idea.** For each order m in `match`: a table of 2^`places` contexts, each holding the one byte that followed
the last m bytes the last time they were seen (a rolling hash finds the place; 8 more bits of the hash tell
contexts apart). When the present context is known, the order adds

    trust[order, size of its present run of right guesses]      (sizes by powers of two: 0, 1, 2-3, 4-7, ...)

to the score of the byte it names. That is an expert in a product with the net, the form the scores already have.
`trust` is a weight like the others: its gradient is the score's own (probability minus 1 or 0, at the named byte),
it takes the same step at the same rates with the same fast part, and it starts at 0, so the scores start as the
net's and an order that does not help is left near 0.

**Prior work, read and not recalled.** The match model of PAQ8 / lpaq (Mahoney): the longest match found by a hash
of the last bytes predicts the next, with confidence by the length of the match, mixed in the logistic domain.
Here the confidence is the run of right guesses, the mix is the net's own softmax, and the mixing weights are
learned by the net's gradient. `rnn-bptt-lstm-vocab-counts` (in this repo) does the same with counts over the
last 1 to 4 tokens; this is its complement at long orders, one byte a context, on bytes. Bellard's NNCP (the
parent's source) has no such part; cmix has both.

**What this is not.** Not replay: nothing of the stream is kept or read again but the last max(match) bytes (the
hash's window); the tables hold one byte a context. Not a better learning rule either: it is a second,
non-neural predictor. **Its gain rests on memory that the benchmark's axis does not charge**: 8 MB an order
(2^22 places of 2 bytes), fixed for any length of stream, read by look-up. Reported cost: 60 operations an order a
byte (hash, look-up, write, the added score and its gradient): 420 a byte at 7 orders, 0.02% of the smallest net.
Every result below is beside the parent's at the same size.

**Chosen, not derived:** the orders (4, 6, 8, 12, 16, 24, 32), 2^22 places, one byte a context, runs by powers of
two. The ablations below vary the orders; none was searched beyond them.

**Checks** (`gradcheck4.py` in the author's notes): with `match: []` the scores are the parent's to the bit over
20 kB; trust's gradient against central differences in double precision: 8e-10 at most over the 17 entries a
window used; a copy made from `state_dict` mid-stream carries on to the same scores.

**Development (not runs of the benchmark), enwik9, 10 MB, 3 x 90 (parent: 1.874):** orders {12} 1.817; {24} 1.851;
{12, 24} 1.815; {8, 16, 32} 1.786; {6, 12, 24} 1.772; {4, 6, 8, 12, 16, 24, 32} 1.748. 3 x 180 (parent 1.754):
{12, 24} 1.716; {6, 12, 24} 1.685. Predicted before: {12} 0.04 to 0.07 under (0.057); {12, 24} 0.005 to 0.02 more
(0.002: failed, 24 adds almost nothing to 12 at 10 MB); low orders keep adding (held, by more than expected:
0.07 from orders 4 to 8); 3 x 180 keeps at least 60% of the gain (68%).

**Predictions for the official runs** (written before them): `l3-90` 10 MB 1.748 +- 0.005; 100 MB 1.55 to 1.59
(parent 1.669; the hindsight mix of one order at 100 MB saved 0.11, and the low orders add); `l3-180` 100 MB
1.46 to 1.50 (parent 1.543); `l3-256` 1.42 to 1.46 (parent 1.496); the gain over the parent shrinks with width
but stays over 0.04 at 256. `l3-90-m11` (11 orders from 3) within 0.015 of `l3-90`: the orders saturate.

## Results

### Official runs, enwik9, 10 MB (22 Dec). Parent `rnn-bptt-lstm-norm` `l3-90`: 1.874 (1.874, 1.876, 1.870)

| Config | orders | FLOPs | 10 MB | against the parent |
|---|---|---|---|---|
| `l3-90-m12` | 12 | 2.05 M | 1.817 | -0.057 |
| `l3-90-m12-24` | 12, 24 | 2.05 M | 1.814 | -0.060 |
| `l3-90-m8-16-32` | 8, 16, 32 | 2.05 M | 1.783 | -0.091 |
| `l3-90-m6-12-24` | 6, 12, 24 | 2.05 M | 1.770 | -0.104 |
| `l3-90`, seeds 1 and 2 | 4, 6, 8, 12, 16, 24, 32 | 2.05 M | **1.745** (1.7449, 1.7447) | -0.129 |
| `l3-90-m11` | 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32 | 2.05 M | 1.735 | -0.139 |

Predicted for `l3-90`: 1.748 +- 0.005; for `l3-90-m11`: within 0.015 of it (0.010). The orders saturate: four more
of them, down to 3, add 0.010. The runs to 100 MB are on their way.

### Official runs, 100 MB (24 Dec; one seed each; 7 orders)

| Config | FLOPs | enwik9 | parent, same size | babylm | parent |
|---|---|---|---|---|---|
| `l3-90` | 2.05 M | **1.570** | 1.669 (-0.099) | **1.062** | 1.111 (-0.049) |
| `l3-128` | 3.70 M | **1.522** | 1.596 (-0.074) | | |
| `l3-180` | 6.72 M | **1.481** | 1.543 (-0.062) | **1.016** | 1.049 (-0.033) |
| `l3-256` | 12.70 M | **1.445** | 1.496 (-0.051) | | |

Predicted: `l3-90` 1.55 to 1.59 (held); `l3-180` 1.46 to 1.50 (held); the gain shrinks with width (0.099, 0.074,
0.062, 0.051) and stays over 0.04. `l3-256` was predicted at 1.42 to 1.46. On babylm, which has few exact repeats of markup, the gain at 90 cells is
half of enwik9's, as expected, and not zero. The gain at 100 MB is smaller than at 10 MB (0.099 against 0.129 at
90 cells): the net learns part of what the experts know.

## Limits

- The gain is bought with memory the FLOPs axis does not see; a reader who charges memory should read the parent's
  rows.
- enwik9 is rich in exact repeats (markup, templates). babylm is run with the same configs untouched; the gain
  there is expected smaller, and is the test that this is not fitted to one stream.
- Overlap with counts. On tokens, on top of the counts of `rnn-bptt-lstm-vocab-counts` (orders to 4 tokens, about
  12 to 16 bytes), its author measured a longest-match expert of this form at 0.007 bits at 10 MB (64 cells). So
  most of what the orders 4 to 16 give here is what counts give there; what is new is small at 10 MB, and whether
  it grows with the stream is what the 100 MB runs and their order ablation are for.
- One byte a context: where two continuations alternate the table flips between them. Counts would hold both
  (`rnn-bptt-lstm-vocab-counts`); joining the two is not done here.
