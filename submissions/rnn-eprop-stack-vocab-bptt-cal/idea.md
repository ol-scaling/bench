# rnn-eprop-stack-vocab-bptt-cal

**Parent:** `rnn-eprop-stack-vocab-bptt`. The same net, tokens, falling rate, AdamW and rule; the weights learn
exactly as there.

**Idea.** `rnn-eprop-stack-bptt-cal`'s forward calibration, carried to the net on tokens, which gives the best
score for its FLOPs. Between the net and the bet stands one learned number:

    shown = softplus(a) * scores        softplus(a) is 1 at the start

When the next token has come, `a` takes one step of Adam on that token's loss under `shown`, over the tokens
that stand for something, before the token is used for anything else. The gradient of that step ends at the
scores. A token just made is shown where its first half is, as its score is.

**What is known.** Bornschein, Li and Hutter, arXiv 2210.07931 (see `rnn-eprop-stack-bptt-cal`'s idea.md for
what was read). On bytes here: 0.008 ahead of plain BPTT at 10 MB at no cost (2.023 against 2.031), at step
sizes 1e-2 and 1e-3 alike.

**Hypothesis.** The same on tokens or a little more: 0.005 to 0.02 at 10 MB. Scores over 4096 tokens, most of
them rare and many of them new, have more room to be too sure than scores over 256 bytes. Over the first 12 kB:
4.696 against 4.712.

**Control.** `rnn-eprop-stack-vocab-bptt` `v4k-l4-1k-f32-fb128-e32-lr1e-3`: 5.9 M FLOPs, 2.427 at 3.16 MB,
2.184 at 10 MB, 1.866 at 100 MB (three seeds within 0.002).

**Configs.** The control's, with the scale.

- `v4k-l4-1k-f32-fb128-e32-lr1e-3-cal1e-2`: stepped at 1e-2.
- `v4k-l4-1k-f32-fb128-e32-lr1e-3-cal1e-3`: at 1e-3.

**Checks.** The scale's gradient against autograd over 3000 tokens with 66 tokens made on the way: 7e-5 at
worst, relative, in single precision. With `cal_lr: 0` the parent to the bit over 6000 tokens. The gate's FLOPs
check fails on a short run as the parent's does (1.94 times: a token is not yet 2.5 bytes there).

## Outcome

Level; the hypothesis was wrong. Enwik9, seed 0, at 3.16 and 10 MB: `cal1e-2` 2.424, 2.181; `cal1e-3` 2.424,
2.181; the control 2.427, 2.184. Ahead by 0.003, under the 0.005 that counts, and less than half of the 0.008
the scale gives on bytes. Both stopped at 10 MB. It costs nothing and does not hurt, so it may stay switched on
in later work on tokens, but it is not a gain to count on.
