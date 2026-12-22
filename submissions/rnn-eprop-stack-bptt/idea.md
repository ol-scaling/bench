# rnn-eprop-stack-bptt

**Parent:** `rnn-eprop-stack-decay`. The same net, falling rate and AdamW; the rule is the only change.

**Idea.** The control the stack has never had. Its rule keeps a trace for each weight through time within its own
layer, and passes the loss down the layers at the current byte only: what a lower layer did at an earlier byte
gets no credit for what an upper layer made of it later. Truncated backpropagation through time has no such gap.
Once in `every` bytes it takes the losses of those bytes back through every path, down the layers, back through
time and across both, as far as the state the first of those bytes found. It is exact inside the window and
blind before it; the traces are approximate and reach back without limit. Which costs more on this net?

**What is known.**

- Here, one layer of 256 tanh units (`rnn-bptt`, 16 Dec): the traces were not behind BPTT over 64 bytes, 0.26
  ahead on enwik9 at 100 MB and level on babylm. On one layer the traces are nearly exact, so that says little
  about a stack.
- Elsayed, Pham and Mahmood, "Streaming Recurrent Memory" (arXiv 2610.34833, read 17 Dec): in a stack of 4 layers
  the gradient of a rule that is exact within a layer and cut between them agrees with BPTT's fully in the top
  layer and less and less below it (cosine 1.0, 0.55, 0.3, 0.2 to 0.25 from the top down). That is the gap this
  control measures in bits.
- Truncated BPTT itself is the textbook rule (Williams and Peng 1990); the backward pass here is written out by
  hand so that it can be recorded on a GPU, and checked against autograd.

**Hypothesis.** With a window of 16 bytes BPTT is behind the traces: the window is short and the traces of the
lower layers, though blind across layers, still carry credit for hundreds of bytes. With 64 bytes it is closer or
ahead early, and pays for changing the weights a quarter as often. If BPTT is ahead by more than 0.03 at matched
FLOPs, the cross-layer credit the traces drop is worth building a rule for.

**Control.** `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m`: 9.3 M FLOPs, 2.347 at 3.16 MB, 2.168 at 10 MB, 1.964
at 100 MB.

**Configs.** 4 layers of 1024 reading 64 and 64, lr falling with decay 1e6 bytes.

- `l4-1k-f64-e16`: a window of 16 bytes, a change every 16, as the control. 8.0 M FLOPs a byte (the control
  9.3 M: BPTT is the cheaper by 14%, so it is given no advantage).
- `l4-1k-f64-e32`, `l4-1k-f64-e64`: windows of 32 and 64 bytes at the same rate. 7.5 and 7.3 M.
- `l4-1k-f64-e64-lr6e-4`: 64 bytes at twice the rate, since it changes the weights a quarter as often.

**Checks.** The gradient against autograd in double precision, the last window of several, worst relative
difference over all weights: 1 layer with windows of 1 and 8, 1.9e-16 and 9.1e-16; 2 layers, 4 bytes, 2.0e-15;
4 layers, 16 bytes, 8.1e-16; 3 layers, 32 bytes, 1.6e-15. `python -m harness.check` on CPU: runs, determinism,
resume and FLOPs pass (`e16`: 8.00 M reported, 8.49 M counted; `e64`: 7.31 M, 7.52 M).

## Outcome

The hypothesis was wrong: a window of 16 bytes is far ahead of the traces. Enwik9, seed 0, 4 layers of 1024:

| Reads | BPTT over 16 bytes | The traces |
|---|---|---|
| 64 and 64, at 10 MB | 2.031 (8.0 M FLOPs) | 2.168 (9.3 M) |
| 64 and 64, at 100 MB | 1.817 | 1.964 |
| 32 and 128, at 100 MB | 1.800 (8.9 M) | 1.902 (11.0 M) |

A second seed of 32 and 128 agrees to 0.001 as far as it has read. Why: measured on the same net, the traces'
gradient has a cosine of 0.38 to 0.77 with the gradient over 256 bytes (bottom layer to top), BPTT over 16 bytes
0.87 to 0.96; what the traces leave out are the paths across units and layers, not the far past. More layers do
not pay under BPTT either (6 layers lose to wider reads at their cost); 2048 units are behind 256 below at their
cost by 0.024 at 32 MB; a window of 32 bytes at twice the rate loses on 256 below. Wider reads still pay.
