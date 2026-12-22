# rnn-eprop-stack-vocab-bptt

**Parents:** `rnn-eprop-stack-vocab` (the net and its tokens) and `rnn-eprop-stack-bptt` (the gradient).

**Idea.** The two largest gains found on the stack, put together. On bytes, truncated backpropagation through a
window of 16 was 0.137 ahead of the traces at 10 MB at fewer FLOPs. On the traces, tokens made online were 0.093
ahead of bytes at 100 MB at matched FLOPs. Here the stack on tokens is trained by the window's exact gradient.
With no traces the tables keep no rows: only the rows read in the window are changed.

**What is known** (here; nothing outside was read for this step, it joins two things already in the repo):

- `rnn-eprop-stack-bptt` `l4-1k-f64-e16` (8.0 M FLOPs): 2.237, 2.031 at 3.16 and 10 MB; the traces on the same net
  (9.3 M) 2.347, 2.168. Shorter windows did better at the same rate: 8 bytes 0.028 under 16 at 3.16 MB, 32 bytes
  0.050 over it at 10 MB.
- `rnn-eprop-stack-vocab` `v4k-l4-1k-f32-fb128-lr6e-4` (7.8 M): 2.352, 2.160, 1.890 at 3.16, 10 and 100 MB. Its
  best rate was twice the bytes'.
- A window of 16 tokens is about 40 bytes, which on bytes was the worse side of 16. And a token run changes the
  weights 2.5 times less often a byte, as a longer window does.

**Hypothesis.** The gains add in part: ahead of the traces on tokens by 0.05 or more at 10 MB. Less than the 0.137
on bytes, because a token already carries what several bytes did, and because the window is longer in bytes. A
window of 8 tokens is the better one.

**Control.** `rnn-eprop-stack-vocab` `v4k-l4-1k-f32-fb128-lr6e-4`: 7.8 M FLOPs, 2.352 at 3.16 MB, 2.160 at 10 MB,
1.890 at 100 MB. Beside it `rnn-eprop-stack-bptt` on bytes with the same reads, `l4-1k-f32-fb128-e16` (8.9 M).

**Configs.** 4096 tokens, 4 layers of 1024 reading 32 and 128, rank 256, lr falling with decay 1e6 bytes.

- `v4k-l4-1k-f32-fb128-e16-lr6e-4`: the control's reads and rate, a window of 16 tokens. 6.2 M FLOPs a byte at
  2.5 bytes a token.
- `v4k-l4-1k-f32-fb128-e16-lr3e-4`: half the rate, the one BPTT ran at on bytes.
- `v4k-l4-1k-f32-fb128-e8-lr6e-4`: a window of 8 tokens.
- `v4k-l4-1k-f32-fb256-e16-lr6e-4`: 256 below, which paid on bytes and not on tokens under the traces.
- `v256-l4-1k-f32-fb128-e16`: bytes only, no tokens made; there to check `cost()` against the harness's count.

**Checks.** Gradients against autograd in double precision, the last window of several, tokens being made as the
stream goes, worst relative difference over all weights: 1 layer and 4 tokens 5.2e-16; 2 layers, 8 tokens,
8.3e-16; 4 layers, 16 tokens, 1.1e-15; 3 layers, 32 tokens, 4.5e-16. That is with tokens made between windows,
as every config here has it (`grow` a multiple of `every`). A token made in the middle of a window leaves that
one window's gradient off by a little (2e-4 in one trial): the scores held from before it was made have no place
for it. The parent has the same. `python -m harness.check` on CPU: runs, determinism and resume pass. FLOPs:
bytes only, 9.01 M reported, 10.07 M counted (1.12 times): pass. With tokens it fails on a short run as its
parent does, a token being one byte before the tokens are made (16 kB: 6.2 M reported, 12.4 M counted).

## Outcome

A win, but not as the hypothesis had it: at 10 MB BPTT on tokens is behind the traces on tokens, and it passes
them near 30 MB. Enwik9, 4096 tokens, 4 layers of 1024 reading 32 and 128:

| | FLOPs | 10 MB | 32 MB | 100 MB | babylm 100 MB |
|---|---|---|---|---|---|
| the traces (`rnn-eprop-stack-vocab`) | 7.8 M | 2.160 | 2.016 | 1.890 | 1.276 |
| BPTT over 32 tokens, lr 1e-3 | 5.9 M | 2.184 | 2.008 | 1.866 | 1.248 |
| BPTT over 16 tokens, lr 6e-4 | 6.2 M | 2.195 | | 1.898 | |
| BPTT over 64 tokens, lr 1e-3 | 5.8 M | 2.216 | 2.022 | 1.867 | |

Three seeds of the window of 32 agree within 0.002 (1.866 and 1.867 at 100 MB). What did not help on top of it:
256 below (2.200 at 10 MB), lr 2e-3 (2.328), 2048 units (level at 32 MB at half as many FLOPs again), the rate
falling a third as fast (0.022 behind at 10 MB), 64 and 64 reads (0.052 behind), 8192 tokens (0.030 behind at
8.6 M). Its 1 GB run is under way.
