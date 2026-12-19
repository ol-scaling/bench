# rnn-eprop-stack-vocab

**Parents:** `rnn-eprop-stack-decay` (the net, the rule, the falling rate) and `rnn-eprop-vocab-fast` (the tokens).

**Idea.** The two lines that have each won, put together. The stack of gated layers has only been run on bytes;
the tokens made online have only been run under one ungated layer. Here the stack reads and predicts those tokens.
From the token net: tokens made by merging the pairs that come most often, a new token starting as a copy of its
halves; the scores through `rank` numbers; traces for the last `keep` rows of the table only, and only those rows
changed. From the stack: everything else. The table of the gates gets the same treatment as the table of the
values.

**What is known** (here; nothing outside was read for this step, it joins two things already in the repo):

- On one layer of 4096 units, enwik9, tokens against bytes: 2.059 against 2.174 at 100 MB (512 kept rows, 10.8 M
  against 11.6 M FLOPs), 1.675 against 1.827 at 1 GB; about half the time on the clock.
- The tokens' best learning rate was not the bytes': at the bytes' rate they fell 0.10 behind by 10 MB, at a rate
  of their own they were 0.12 ahead (`rnn-eprop-vocab`).
- The stack on bytes, 4 layers of 1024 reading 64 and 64: 2.347, 2.168, 1.964 at 3.16, 10 and 100 MB (9.3 M).

**Hypothesis.** Tokens help the stack as they helped one layer: ahead of the byte stack at matched FLOPs by 0.03
or more at 10 MB, at the best of the three rates. The gain may be smaller than on one layer, since the stack's
upper layers already see more than a byte's worth of context.

**Control.** `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m` (9.3 M FLOPs: 2.347, 2.168, 1.964) and, for the wider
reads, `l4-1k-f32-fb128-lr3e-4-d1m` (11.0 M: 2.282, 2.104, 1.902). Beside them the token net on one layer,
`rnn-eprop-vocab-fast` `v4k-4k-k512-lr1e-4` (10.8 M: 2.542, 2.350, 2.059).

**Configs.** 4096 tokens, 4 layers of 1024, rank 256, 512 kept rows, lr falling with decay 1e6 bytes.

- `v4k-l4-1k-f64-lr3e-4`: reading 64 and 64, the control's rate. 7.1 M FLOPs a byte at 2.5 bytes a token.
- `v4k-l4-1k-f64-lr1e-4`, `-lr6e-4`: a third and twice the rate, since the rate decided the token runs before.
- `v4k-l4-1k-f32-fb128-lr3e-4`: the reads that won on bytes.

**Checks.** Gradients against autograd (double precision, the last change's gradient with lr 0): 4 layers over one
token 4.4e-16; one layer over 4 tokens with the same few tokens coming again and again, after 1 and after 3
changes, 3.3e-16 and 8.9e-16; one layer over 16 tokens after 2 changes 2.2e-16. `python -m harness.check`: runs,
determinism and resume pass on CPU and GPU. Its FLOPs check fails on a short run, as the token parent's does and
for the same reason: `cost()` takes a token to be 2.5 bytes, and before the tokens are made a token is one byte.
Counted over the first 30 kB: 11.7 M a byte against 7.1 M reported.

## Outcome

Tokens help the stack. Enwik9 at 100 MB, seed 0: 4 layers reading 32 and 128 on 4096 tokens 1.890 at 7.8 M
FLOPs; the stack on bytes at that cost 1.983. Confirmed on babylm at 100 MB: 1.276 (128 below) and 1.293 (64 and
64), the byte stack with 128 below 1.280 at 11.0 M. Followed up under truncated BPTT in
`rnn-eprop-stack-vocab-bptt`.
