# rnn-bptt-lstm-vocab-graph

**Parent:** `rnn-bptt-lstm-vocab`, the best learner in the repo at 100 MB (1.597 on enwik9 at 12.0 M FLOPs with
256 cells). The same net, tokens, rule and step; `rnn-eprop-fast` for how work is recorded as CUDA graphs.

**Idea.** Infrastructure, so that the parent can be made wide. The parent is some hundreds of small operations a
token, each sent off by itself: on a GPU a token takes 14 ms whatever the width (160 hours for 100 MB), and on
one CPU thread 256 cells take 53 hours for 100 MB, 1024 cells 350. Here the work of a token is three fixed
sequences of operations on tensors that stay in place (the probabilities less the token that came; the token
taken into the state and the next scores; the window's gradient and step), each recorded once and played back.
What had to change for that is in algorithm.py's first lines: the table's step on the rows read with equal rows
summed, the counts as tensors, Adam without a first moment only.

**Hypothesis.** The scores are the parent's, and more cells go on paying as they have from 64 to 256 (1.706,
1.675, 1.619, 1.597 at 100 MB, about 0.02 to 0.03 a doubling at the top): 512 cells near 1.575 and 1024 cells
near 1.555 at 100 MB. If the curve flattens before that, the next gain has to come from somewhere else than
width (the fast weights of `rnn-bptt-lstm-fast`, which have not been put on tokens).

**Control.** `rnn-bptt-lstm-vocab` on enwik9: `c256` (12.0 M FLOPs) 1.760 at 10 MB, 1.666 at 31.6 MB, 1.597 at
100 MB; `c180` (7.7 M) 1.783, 1.688, 1.619.

**Configs.** The parent's, 3 layers, windows of 10 tokens, lr 1e-3, 4096 tokens with `exclude` and `share`.

- `c256`: 12.0 M FLOPs. The parent's best, to see that the scores agree.
- `c512`: 31.0 M.
- `c1024`: 90.0 M.

**Checks.** Against the parent on a CPU, token by token over 8000 tokens with 114 tokens made: the sum of the
losses agrees to 1 part in 10 million, the worst single difference 6e-5 (single precision, a different order of
additions in the table's step). The gate at 12 kB gives the parent's score (4.0311). Gate on CPU and GPU: runs,
determinism and resume pass; the FLOPs check fails as the parent's does on a short run (1.85 times; the parent
1.79: a token is not yet 2.5 bytes there).

**Speed**, on a GPU shared with another run, 1000 tokens: 2.8 s at 256 cells, 3.3 s at 512, 4.3 s at 1024, 8.1 s
at 2048 (the parent on the same GPU: 14.4, 14.4, 15.2, 17.8 s). That is 31 to 48 hours for 100 MB shared; alone
on a GPU it should be less, to be measured by the runs.

## Outcome

Pending.
