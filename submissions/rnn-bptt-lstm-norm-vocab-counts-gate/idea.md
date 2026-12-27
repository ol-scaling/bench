# rnn-bptt-lstm-norm-vocab-counts-gate

**Parent:** `rnn-bptt-lstm-norm-vocab-counts`. With `gate: false` this is the parent to the bit (config `parent`;
95 of 95 log lines over 200 kB). The diff is one matrix.

**Idea.** In the parent, each order of counts adds `trust * log(1 + c / a)` to the scores, and an order's trust is
one learned number for each size of its context's total. That trust cannot depend on anything the net knows: that
this is the inside of a link, a number, a name seen once. Here the trust is that number plus

    G h

where h is the outputs of all the layers (what the scores are read from) and G is L n by orders. The net says,
token by token, how far each order of counts is to be believed. This is the gating net of a mixture of experts
(Jacobs, Jordan, Nowlan, Hinton 1991), here over the experts of a product. G starts at 0, where the learner is
the parent; it takes the same gradient of the same loss and the same Adam step at the same rate. The gradient
now also reaches the net through the trust it gave, and that path is kept: checked against autograd in float64
with everything on (largest relative error 1e-10 for every kind of weight).

**What it costs.** No memory beyond the parent's tables. 6 L n orders FLOPs a token (forward, back, and G's
gradient): 2.432 M to 2.433 M a byte at 64 cells. The harness gate passes (runs, determinism, resume; reported /
counted FLOPs 0.83 over 200 kB).

**Result: enwik9.** 3 layers, lr 1e-3, a window of 20 tokens, counts of orders 1 to 4, seed 0. Bits a byte at
10 MB / 31.6 MB / 100 MB; the parent's are its config `aN-n4`, and without counts its `aN-n0`.

| Cells | FLOPs a byte | Without counts, 100 MB | Counts (the parent) | Counts with the gate (`gN`) | The gate is worth, 100 MB |
|---|---|---|---|---|---|
| 64 | 2.43 M | 1.5794 | 1.6932 / 1.5689 / 1.4739 | 1.6630 / 1.5401 / 1.4468 | 0.027 |
| 90 | 3.56 M | not run | 1.6793 / 1.5525 / 1.4545 | 1.6484 / 1.5243 / 1.4290 | 0.026 |
| 180 | 8.15 M | 1.4803 | 1.6556 / 1.5247 / 1.4207 | 1.6266 / 1.5000 / 1.3984 | 0.022 |
| 256 | 12.85 M | not run | 1.6498 / 1.5156 / 1.4065 | 1.6249 / 1.4940 / 1.3872 | 0.019 |
| 512 | 34.16 M | 1.4163 | 1.6459 / 1.5016 / 1.3839 | 1.6229 / 1.4849 / 1.3706 | 0.013 |
| 1024 | 102.27 M | 1.3988 | 1.6552 / 1.4980 / 1.3705 | 1.6098 / 1.4706 / 1.3524 | 0.018 |

Seeds 0, 1, 2 at 64 cells, 10 MB: 1.6630, 1.6620, 1.6627. The 1024-cell run was on a GPU, the others on CPUs; no
run broke down.

**babylm, 100 MB, 64 cells:** 1.0406 (the parent 1.0492): 0.009.

**Other streams** (5 MB, 64 cells, outside the benchmark; without counts / counts / with the gate): text whose
source shifts every 4 MB 1.4803 / 1.4028 / 1.3862; Python code 1.0798 / 0.9875 / 0.9716; a binary 1.7101 /
1.4163 / 1.3891. The gate helps on each; nothing in it is of text.

**Reading.** The gain is the same at 10 MB over three seeds (0.030 to 0.031), and it falls slowly with the
length of the stream (0.030 at 10 MB, 0.027 at 100 MB at 64 cells) and with width (0.027, 0.026, 0.022, 0.019, then 0.013 and 0.018 at 512 and 1024 cells, one seed each).
It adds to everything under it: 256 cells at 12.85 M FLOPs a byte end 100 MB at 1.3872, where the parent needs 512
cells and 34 M (1.3839). What the counts as a whole are worth at 64 cells goes from 0.105 to 0.133.

**Chosen, not derived.** That the gate reads the same outputs as the scores, linearly, and that it is added to the
trust of the context's size and does not replace it. Nothing was swept: this is the first form tried. Everything
else is the parent's.
