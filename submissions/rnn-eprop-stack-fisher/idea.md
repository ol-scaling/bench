# rnn-eprop-stack-fisher

**Parent:** `rnn-eprop-stack-decay`. The same net, rule and falling rate; with both dials off it is the parent to
the bit.

**Idea.** The Kalman / natural-gradient step of the research order, in its cheapest form: a diagonal one. AdamW
divides each weight's gradient by the root of a running mean of that gradient squared, with the byte that came.
The extended Kalman filter and natural gradient divide by the Fisher: the same mean, but with the next byte drawn
from the model's own prediction, and with no root. Two dials:

- `sampled`: for each byte held a byte is drawn from the scores the model gave, the gradient of its loss is made
  by a second pass down the layers (the traces are shared), and the second moment is made of that gradient.
- `root: false`: the step is `lr * m / (v + damp)` in place of `lr * m / (sqrt(v) + eps)`. With lr falling this
  is a diagonal Kalman filter with fading memory; `damp` is the prior's precision.

**What is known** (read 17 Dec 2026; the papers' text, by an agent, not their code):

- Ollivier, "Online natural gradient as a Kalman filter" (arXiv 1703.00209): the extended Kalman filter on the
  weights is natural gradient with step 1/t, exactly; a constant step is a filter with fading memory. This holds
  for the Fisher with the label drawn from the model, not for the squared gradient of the label that came.
- Ollivier et al., NoBackTrack (arXiv 1507.07680): an approximate RTRL with a quasi-diagonal Kalman step on
  characters, online. The Kalman step made it stable; truncated backprop still beat it. No Adam in the comparison.
- Marceau-Caron and Ollivier (arXiv 1602.08007): the diagonal with one drawn label is close to the exact Fisher;
  the squared gradient of the label that came is poor at the start. Mini-batches, several epochs, no Adam.
- Jones, Chang and Murphy, BONG (arXiv 2405.19681), and Chang et al., LO-FI (arXiv 2305.19535): on short streams
  (thousands of examples, small MLPs) the true Fisher beats the empirical one, and the diagonal filters are the
  least sample-efficient of the family; a low-rank part helps, at about 100 times AdamW's cost at rank 10.
- LoKO (arXiv 2410.11551): a diagonal Kalman step at batch size 1 beats AdamW on images and loses on all six
  language tasks.
- Nothing found that tests any of these against Adam with a recurrent net on a long stream read once.

So the evidence is mixed, and the diagonal is the weakest member; it is tried first because it is the only one
within a small multiple of AdamW's cost.

**Hypothesis.** `sampled` with the root kept is level with the parent or a little ahead: late in the stream the
two second moments agree where the model is calibrated. Without the root the step sizes spread over orders of
magnitude (the second moment's 10th to 99th percentile spans 1e-10 to 1e-5 on the first 12 kB), so it will be
decided by `damp`; a win of more than 0.01 at 10 MB at any of the three settings would be a surprise worth a
proper sweep.

**Control.** The second pass costs: 12.7 M FLOPs a byte against the parent's 9.3 M on the same net. Controls from
`rnn-eprop-stack-decay`, enwik9, at 3.16 and 10 MB: `l4-1k-f64-lr3e-4-d1m` (the same net, 9.3 M) 2.347, 2.168;
`l4-1k-f32-fb128-lr3e-4-d1m` (11.0 M) 2.282, 2.104; `l6-1k-f64-lr3e-4-d1m` (13.5 M) 2.319, 2.118. A win has to
beat the 11.0 M one.

**Configs.** 4 layers of 1024 reading 64 and 64, lr falling with decay 1e6.

- `l4-1k-f64-s`: `sampled`, the root kept, the control's lr 3e-4.
- `l4-1k-f64-s-nr-d1e-7-lr2e-7`: no root, `damp` 1e-7; lr set so that the largest step a weight can take (where
  its second moment equals `damp`) is the parent's 3e-4.
- `l4-1k-f64-s-nr-d1e-8-lr2e-7`: `damp` 1e-8, the largest step about three times the parent's.
- `l4-1k-f64-s-nr-d1e-8-lr1e-7`: the same at half that rate.

The rates were placed by a look at the first 40 kB of enwik9 (bits a byte over them): the parent 4.020;
`sampled` with the root 4.292; no root, `damp` 1e-8: lr 6e-8 4.827, lr 2e-7 3.934, lr 6e-7 15.2 (it diverges);
`damp` 1e-7, lr 2e-7 4.784. So lr 6e-8 was dropped as too slow and lr 6e-7 as unstable; the window is narrow.

**Checks.** Both dials off against the parent over 2000 bytes: the same to the bit. `sampled` with the drawn
bytes replaced by the bytes that came: the same to the bit, so the second pass gives the parent's gradient for
the labels it is handed. The draws against the model's chances over 20000 draws: largest difference 0.006. Two
runs, and one saved and reloaded: the same to the bit. `python -m harness.check` on CPU and GPU.

## Outcome

Enwik9, seed 0, 17 Dec. All four lose at rung 1; stopped at or before 11 MB.

| Config | FLOPs | 1 MB | 3.16 MB | 10 MB | Behind the same net at 10 MB |
|---|---|---|---|---|---|
| the parent, `l4-1k-f64-lr3e-4-d1m` | 9.3 M | 2.572 | 2.347 | 2.168 | |
| the parent reading 128 below | 11.0 M | 2.513 | 2.282 | 2.104 | |
| `l4-1k-f64-s` (the root kept) | 12.7 M | diverged at 200 kB | | | |
| `l4-1k-f64-s-nr-d1e-8-lr2e-7` | 12.7 M | 2.551 | 2.386 | 2.231 | 0.063 |
| `l4-1k-f64-s-nr-d1e-8-lr1e-7` | 12.7 M | 2.759 | 2.485 | 2.265 | 0.097 |
| `l4-1k-f64-s-nr-d1e-7-lr2e-7` | 12.7 M | 2.994 | 2.600 | 2.393 at 7 MB | |

- The model's Fisher under AdamW's root does not survive: after a stretch the model was sure of (2.03 bits a
  byte over 112 to 158 kB) the loss went to 12.7. A likely cause, not checked: there the drawn byte is the likely
  one, the second moment goes to nothing, and the next surprising byte is divided by it.
- Without the root the best setting is ahead of the parent for the first megabyte (2.551 against 2.572) and
  behind from there, by 0.039 at 3.16 MB and 0.063 at 10 MB, at 1.37 times the FLOPs. Half the rate starts far
  behind and closes (0.138, then 0.097), projected still behind; three times the rate diverges.
- So the diagonal natural gradient is behind AdamW here, as the short-stream papers found for the diagonal
  filters.
- The two dials apart: `l4-1k-f64-nr-d1e-8-lr2e-7`, no root on the gradient of the byte that came (9.3 M), gives
  2.616, 2.374, 2.210 at 1, 3.16 and 10 MB: behind the parent by 0.042 at 10 MB, and ahead of the same setting
  with the drawn byte (2.231) at less cost. So the drawn label buys nothing here beyond the first megabyte; the
  loss comes from taking the root off.
- Not tried: a rate that falls more slowly, the quasi-diagonal form, a low-rank part, a Kalman readout.
