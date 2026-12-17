# rnn-eprop-stack-onestep

**Parent:** `rnn-eprop-stack-decay`. The same net and falling rate, with no traces: the gradient of a byte's loss
goes down the layers at that byte and stops at the states the byte found (backprop through one step).

**Idea.** The fair half of the trace ablation. `rnn-eprop-stack-trace` showed that a net without traces is 0.060
behind at 10 MB, but it still paid for the traces it did not use. If the traces are not made, the work saved can
go to wider reads from the layer below, which is what has paid most. Does a net with no traces and more reads beat
a net with traces at the same FLOPs?

**What is known.**

- Here: `rnn-eprop-stack-trace` `keep` 0 on 4 layers reading 64 and 64: 2.378, 2.228 at 3.16 and 10 MB of enwik9,
  against 2.347, 2.168 with the traces; the gap grows (0.031, then 0.060).
- Elsayed, Pham and Mahmood, "Streaming Recurrent Memory" (arXiv 2610.34833; read in full on 17 Dec 2026): every
  model in it is trained by one step, and none is compared with a net trained with traces. Their own measure says
  where one step fails: the one-step gradient agrees with the gradient from earlier steps for a unit's decay bias
  (cosine 0.75 to 0.9), hardly for the decay's weights (0 to 0.2), and not for what is written into the state
  (about 0, the biases from -0.75 to 0.9 across seeds). Their answer is to freeze the writes, not to mend the
  gradient. Our net learns its writes.
- The saving is smaller than it looks. As the harness counts, the parent spends 13 n K a byte and layer (K the
  places a unit reads) and this file 11 n K: the reads have to be picked out and multiplied twice, with or without
  traces. On 4 layers reading 64 and 64 that is 7.9 M FLOPs against 9.3 M.

**Hypothesis.** It loses. At 9.9 M FLOPs the net without traces can read 32 and 128; with the traces that reading
scores 2.104 at 10 MB, and if no traces costs the 0.06 it cost at 64 and 64, the result is level with the traced
64 and 64 (2.168) at 10 MB and behind after, since the gap from the missing traces grows with the stream.

**Control.** `rnn-eprop-stack-decay` `l4-1k-f64-lr3e-4-d1m`: 9.3 M FLOPs, 2.347 at 3.16 MB, 2.168 at 10 MB, 1.964
at 100 MB.

**Configs.** `l4-1k-f32-fb128`: 4 layers of 1024 reading 32 and 128, the control's rate (9.9 M FLOPs).
`l4-1k-f64`: the control's own reads (7.9 M), which is `rnn-eprop-stack-trace` `l4-1k-f64-k0` without the cost.

**Checks.** Against `rnn-eprop-stack-trace` with `keep` 0 (whose gradient agrees with autograd) over 3000 bytes:
the scores differ by at most 2.7e-7 in single precision and 5.6e-16 in double. `python -m harness.check` on CPU
and GPU.

## Outcome

Enwik9, seed 0, 17 Dec. `l4-1k-f32-fb128` (9.9 M FLOPs): 2.527, 2.328, 2.173 at 1, 3.16 and 10 MB, against 2.572,
2.347, 2.168 for the traced net reading 64 and 64 (9.3 M): ahead by 0.045 and 0.019, then behind by 0.005, the
projection 0.053 behind at 100 MB. Lose, stopped at 16 MB. As the hypothesis said: wider reads start it ahead,
and what the missing traces cost grows with the stream. With the same reads the traced net is at 2.104 at 10 MB
for 11.0 M, so no traces costs 0.069 there and saves a tenth of the FLOPs. The traces stay.
