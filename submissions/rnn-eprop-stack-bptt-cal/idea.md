# rnn-eprop-stack-bptt-cal

**Parent:** `rnn-eprop-stack-bptt`. The same net, falling rate, AdamW and rule; the weights learn exactly as
there.

**Idea.** Forward calibration. Between the net and the bet stands one learned number:

    shown = softplus(a) * scores        softplus(a) is 1 at the start

When the next byte has come, `a` takes one step of Adam on that byte's loss under `shown`, before the byte is
used for anything else. The gradient of that step ends at the scores and does not reach the weights, and the
weights go on learning from the scores as the net gives them. A net that learns while it reads is always a
little behind its data, so a little too sure or too unsure of itself, and by how much changes as the stream and
the learning rate do; the scale follows that at the cost of a softmax a byte.

**What is known.** Bornschein, Li and Hutter, "Sequential Learning of Neural Networks for Prequential MDL" (arXiv
2210.07931; read again 18 Dec): a scalar inside a softplus on the logits, the batch "first used for evaluation,
then used to perform a single gradient step to optimize" it, "and finally used for training the parameters";
the weights are trained on the uncalibrated loss; "backward-propagation for β ends right after the softmax
layer". Their gain: 2 to 2.6% of the description length on CIFAR-10, CIFAR-100 and ImageNet, in runs that also
replay; no number without replay. What differs here: they calibrate the predictions of an average of the
weights, here there is no such average; their step size for the scale is not given in the text read, here it
is a config.

**Hypothesis.** Small and nearly free: 0.005 to 0.02 bits a byte at 10 MB (their 2% would be 0.04). Over the
first 40 kB it does nothing (4.3930 against 4.3936), which says only that the net is not yet miscalibrated
there. If it is level at 10 MB the scores of this net are calibrated as they stand, and that is worth knowing
before anything is mixed or averaged.

**Control.** `rnn-eprop-stack-bptt` `l4-1k-f64-e16`: 8.0 M FLOPs, 2.237 at 3.16 MB, 2.031 at 10 MB, 1.817 at
100 MB.

**Configs.** 4 layers of 1024 reading 64 and 64, a window of 16 bytes, lr 3e-4 falling with decay 1e6 bytes.

- `l4-1k-f64-e16-cal1e-3`: the scale stepped at 1e-3.
- `l4-1k-f64-e16-cal1e-2`: at 1e-2.

**Checks.** The scale's gradient against autograd over 200 bytes: 1.4e-7 (single precision). With `cal_lr: 0`
the parent to the bit over 2000 bytes.

## Outcome

Passes rung 1, as hoped at the low end. Enwik9, seed 0, at 3.16 and 10 MB: `cal1e-2` 2.230, 2.023; `cal1e-3`
2.231, 2.024; plain BPTT 2.237, 2.031: ahead by 0.008 at no cost, and the step size does not matter (`cal1e-3`
stopped at 16 MB as a duplicate). On 128 below at 3.16 MB: 2.181 against 2.191. Running: `cal1e-2` to 100 MB
with a second seed, 128 and 256 below, and the same on tokens (`rnn-eprop-stack-vocab-bptt-cal`).
