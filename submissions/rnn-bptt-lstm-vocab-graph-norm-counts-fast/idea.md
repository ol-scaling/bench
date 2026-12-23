# rnn-bptt-lstm-vocab-graph-norm-counts-fast

**Parent:** `rnn-bptt-lstm-vocab-graph-norm-counts` (the normalized token LSTM stack with count tables of
orders 1 to 4 beside it).

**Idea.** The same method, run faster. Nothing new is computed. In the parent a token with counts took about
1.15 ms more than one without (measured on a shared GPU at 3 x 1024: 2.49 ms without, 3.63 ms with): 0.36 ms
counting, 0.13 ms reading, 0.85 ms putting the experts' scores together on the GPU in some twenty small
operations. Here:

- the tables of the orders over 1 are flat typed views of plain bytes, read and written a number at a time
  (the tensors that the state saves are views of the same memory);
- the experts' scores are put together on the CPU, from copies of trust and a that are refreshed at each change
  of the weights, and go to the device with what was read in one piece: one transfer, one addition and one
  assignment a token on the GPU.

**Hypothesis.** The counts' extra time falls from about 1.15 ms a token to under 0.4 ms, and the scores are the
parent's up to rounding.

**Control.** The parent, same configs: `c1024-fast-h20-lr2e-3-s2e4-norm-n4` (1.8437, 1.6310 at 3.16, 10 MB).

**Configs.** The parent's: `c1024-fast-h20-lr2e-3-s2e4-norm-n4`, `c768-fast-h20-lr2e-3-s2e4-norm-n4`,
`c512-fast-h20-lr2e-3-s2e4-norm-n4`.

**Checks.** On the CPU against the parent, 6000 tokens, 32 cells, the whole recipe: with `counts` 0 and 1 the
losses are the parent's to the bit; with `counts` 4 the tables are equal entry by entry, and in double
precision the losses differ by at most 4e-6 and trust and log a by 2e-9 (the experts' sum is taken in another
order; in single precision the same rounding grows to 0.013% of the summed loss). A state saved and loaded
gives the same scores. cost() is the parent's.

## Outcome

Pending.
