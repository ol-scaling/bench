# transformer-window-vocab-counts

**Parent:** `transformer-window-vocab` (a causal transformer over the last `context` tokens, one AdamW step on that
window every `stride` tokens; the same tokens and rule as the LSTM line). The counts are those of
`rnn-bptt-lstm-vocab-graph-norm-counts-fast`: class `Counts` is the same text.

**Why.** Asked by the user on 24 Dec: with the best config of the LSTM line (tokens, count tables beside the net, a
rate that falls, no replay), how far does a transformer get instead? The best LSTM so far is 6 x 768 with counts:
1.3456 bits a byte at 100 MB of enwik9, 124.0 M FLOPs (1.3663 without counts).

**Idea.** Two things of that config that the token transformer did not have:

- `counts: k`: how often each token followed the last 1 to k tokens, in fixed memory (about 400 MB at the defaults,
  not counted by FLOPs), added to the net's scores as trust x log(1 + c / a). Trust (one for each order and size of
  the context's total) and a (one for each order) are learned in the net's own step by the same loss, at their own
  rate `count_lr` (1e-2) and without weight decay. What each place of the window read from the tables when its
  token was predicted is kept beside the window, so the loss is of the scores as they were given.
- `settle`: the rates divided by sqrt(1 + changes / settle).

With `counts: 0` and `settle: 0` it is the parent to the bit (checked over 3000 tokens on the CPU). The count
scores in the loss equal those given at prediction (checked: the newest place's row against a fresh reading).

**Hypothesis.** The counts help the transformer more than the LSTM early, since its weights change once in 128
tokens and the tables change every token; whether it comes near the LSTM at 100 MB is the question.

**Control.** `transformer-window-vocab` `l6w512-s128-lr3e-4` (139.3 M FLOPs): 2.6972 / 2.4429 at 3.16 / 10 MB.
The LSTM at like FLOPs: 6 x 768 `s6e4` 1.9130 / 1.6836 / 1.3663, with counts 1.8560 / 1.6428 / 1.3456.

**Configs.**

- `l6w512-s128-lr3e-4-n4`: the control with counts of orders 1 to 4.
- `l6w512-s128-lr3e-4-s1e4-n4`: the same with the rate falling (settle 1e4 changes, about 1.3 M tokens: the LSTM's
  6e4 changes of 20 tokens).

## Outcome

Pending.
