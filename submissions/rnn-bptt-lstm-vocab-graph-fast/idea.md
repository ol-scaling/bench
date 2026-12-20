# rnn-bptt-lstm-vocab-graph-fast

**Parent:** `rnn-bptt-lstm-vocab-graph` (the LSTM stack on tokens, recorded as CUDA graphs; with 512 cells
1.724 at 10 MB of enwik9). The step is `rnn-bptt-lstm-fast`'s, read from its source.

**Idea.** The two best things on the LSTM line have not been put together. `rnn-bptt-lstm-fast` (on bytes) makes
each weight a slow part plus a fast part that decays, and gains 0.07 to 0.11 bits at 100 MB; the tokens
(`rnn-bptt-lstm-vocab`) gain more. Here the fast part is on the token net:

    fast <- (1 - fast_decay) fast - fast_rate * g / rms(g)
    slow <- slow - lr * g / rms(g)                              weight = slow + fast

with the fast rate learned from the stream as there (its derivative is the window's gradient times the fast
part). Net, tokens, passes and gradient are the parent's.

**What is new: the table.** On tokens the table is stepped on the rows read alone, and a row's fast part must
decay at every change whether it is read or not. The row's fast part is kept as it stood at the row's last step,
with the count of changes then (the stamp the parent keeps already); the forward pass and the step multiply it
by (1 - fast_decay) to the changes since. That is the dense rule exactly, at the cost of the rows read.

**Prior work.** Fast weights that decay beside slow ones: Hinton and Plaut 1987; Ba et al. 2016 (fast weights
as an outer-product memory); dynamic evaluation, Krause et al. 2018 (a trained model following its test text,
with decay back to the trained weights). The rule here is `rnn-bptt-lstm-fast`'s as written in this repo, whose
idea.md has the measurements it came from.

**Hypothesis.** The gain is smaller than on bytes, for two reasons: it shrank with width there (0.095 at 90
cells to 0.052 at 180, at 10 MB), and a window of 10 tokens is 25 bytes, so the same `fast_decay` remembers 2.5
times as much text. At 10 MB: 256 cells 0.03 to 0.05 under the parent's 1.760; 512 cells 0.02 to 0.04 under
1.724. It fails if the gain at 10 MB is under 0.005 or shrinking by the ladder's projection.

**Control.** The parent at the same cells: `c256` (12.0 M FLOPs) 1.9116 at 3.16 MB, 1.7602 at 10 MB; `c512`
(31.0 M) 1.8797, 1.7238; `c1024` (90.0 M) 1.8679, 1.7013. The fast part costs 12% more FLOPs (8 operations a
weight stepped, once a window), so each is also held against the parent one size up.

**Configs.** The parent's, with `fast_decay` 1e-2 as `rnn-bptt-lstm-fast`.

- `c256`: 13.4 M FLOPs. Rate learned from 1e-3, `meta` 1e-3.
- `c512`: 34.7 M. The same.
- `c1024`: 100.8 M. The same.
- `c256-fixed3e-3`: 13.1 M. Rate fixed at 3e-3 (the best fixed rate on bytes).

**Checks.** With `fast_lr` 0: the parent's losses to the bit over 8000 tokens with 114 tokens made. On bytes
(`vocabulary: 256`) against `rnn-bptt-lstm-fast`, fixed and learned rates: the losses agree to 1e-6 a byte over
the first 1000 bytes (200 changes, rows read and not read), after which single precision's rounding grows as it
does between any two orders of the same additions; the learned rate after 8000 bytes 1.44551e-3 against
1.44552e-3. The gate on a CPU first failed at resume (the count of changes the forward pass reads was not
restored), fixed; then runs, determinism and resume pass, FLOPs 1.83 times as every short run on tokens. At 12 kB
3.883 against the parent's 4.031.

## Outcome

Rung 1 (19 Dec), enwik9, seed 0, bits a byte at 3.16 and 10 MB. All three pass and run on to 100 MB.

| Config | FLOPs | 3.16 MB | 10 MB | Parent, same cells | FLOPs | 3.16 MB | 10 MB | Gain at 10 MB |
|---|---|---|---|---|---|---|---|---|
| `c256` | 13.4 M | 1.8780 | 1.7104 | `c256` | 12.0 M | 1.9116 | 1.7602 | 0.050 |
| `c512` | 34.7 M | 1.8665 | 1.6897 | `c512` | 31.0 M | 1.8797 | 1.7238 | 0.034 |
| `c256-fixed3e-3` | 13.1 M | 1.9204 | 1.7223 | `c256` | 12.0 M | 1.9116 | 1.7602 | 0.038 |

The hypothesis holds at 10 MB. At matched cost: 256 cells here (13.4 M) are under the parent's 512 (31.0 M,
1.7238), and 512 cells here (34.7 M) under the parent's 1024 (90.0 M, 1.7013) and 2048 (292 M, 1.6964). The
learned rate is ahead of the fixed one by 0.012 at 10 MB.

Rung 2 (19 Dec), 100 MB, seed 0: `c256-fixed3e-3` **1.5164** and `c256` **1.5261**, against the parent's 1.5969
at 256 cells: ahead by 0.081 and 0.071, more than at 10 MB (0.038, 0.050), as on bytes. The best 100 MB scores
in the repo when they landed, at 13 M FLOPs. The fixed rate ends 0.010 ahead of the learned one, the reverse of
10 MB.

Rung 3, babylm 100 MB: `c256-fixed3e-3` **1.0560**, against 1.0953 for the plain net at 256 cells: ahead by
0.039. Confirmed.

At 1e-3 the wide runs are not sound, as their parents are not: `c1024` scored 1.65 and 1.74 over the megabytes to
11.2 and 14.1 MB where the plain net scores 1.59, and was stopped; `c512` has one such stretch near 38 MB and
runs on. With clipping (`rnn-bptt-lstm-vocab-graph-clip`) and at half the slow rate (`c512-lr5e-4`,
`c1024-lr5e-4`) they are run again.
