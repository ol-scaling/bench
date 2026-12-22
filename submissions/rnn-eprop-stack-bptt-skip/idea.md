# rnn-eprop-stack-bptt-skip

**Parents:** `rnn-eprop-stack-bptt` (the net and the gradient) and `rnn-eprop-stack-skip` (the skip and the norm).

**Idea.** By point 9 of IDEAS.md: a change that has shown promise goes into what follows. Under the traces a skip
round each layer and a norm after it paid on narrow reads and deep stacks (8 layers at 100 MB: 1.948 against
1.964; 4 layers on 64 and 64: 1.940 against 1.964) and paid late, after 30 MB. The stack is now better trained by
truncated backpropagation through time, 0.137 ahead of the traces at 10 MB. Here the two are joined: a layer
hands up `norm(h + what the layer below handed up)`, and the window's exact gradient goes through it.

**What is known.**

- Zucchet et al., "Online learning of long-range dependencies" (arXiv 2305.15947), whose layers
  (`online_lru/layers.py`: inputs + layer, then the norm) the skip submission followed.
- Here, under the traces: the gains above; none on the widest reads (256 below: 0.006 behind at 32 MB); and on
  babylm level at 4 layers (1.351 against 1.355).
- Under the traces the error reaches a lower layer only at the current byte, and the skip gave it a straight way
  down. Under BPTT the lower layers already get their credit through time, so the skip has less to mend; what is
  left is the ordinary reason for it, depth.

**Hypothesis.** A small gain on 4 layers (0.01 to 0.02 at 32 MB) and a larger one on 8, where under BPTT depth
may pay as it did not under the traces. If 8 layers of 32 and 32 with skip and norm beat 4 layers of 64 and 64
at about the same FLOPs, depth is back as a way to scale.

**Control.** `rnn-eprop-stack-bptt` `l4-1k-f64-e16`: 8.0 M FLOPs, 2.237, 2.031, 1.948, 1.908 at 3.16, 10, 20 and
32 MB. For 8 layers the plain net of the same shape, run here with both switches off.

**Configs.** 1024 units, a window of 16 bytes, lr 3e-4 falling with decay 1e6 bytes.

- `l4-1k-f64-e16-skip-norm`: the control with skip and norm. 8.05 M FLOPs.
- `l4-1k-f32-fb128-e16-skip-norm`: on the reads that won.
- `l8-1k-f32-e16-skip-norm`: 8 layers reading 32 and 32. 8.5 M.
- `l8-1k-f32-e16-plain`: the same without either, its control.

The verdict is read at 32 MB, as for the skip under the traces, since it paid late there.

**Checks.** The gradient against autograd in double precision, worst relative difference over all weights: with
both, 1 layer and 8 bytes 7.1e-16, 2 layers and 4 bytes 1.2e-15, 4 layers and 16 bytes 1.1e-15, 3 layers and 32
bytes 8.5e-16; 4 layers with the skip alone 1.2e-15, with the norm alone 1.0e-15. Both switches off against the
parent over 2000 bytes: the same scores to the bit. `python -m harness.check` on CPU: runs, determinism, resume
and FLOPs pass (`l4-1k-f64-e16-skip-norm`: 8.05 M reported, 8.55 M counted; `l8-1k-f32-e16-skip-norm`: 8.53 M,
9.20 M).

## Outcome

Closed. Enwik9, seed 0. On 4 layers skip and norm give nothing: 1.909 at 32 MB with 64 and 64 against 1.908
plain; 1.900 with 128 below against 1.885. On 8 layers they are what makes the net train (2.049 at 10 MB against
2.148 plain), but 8 such layers are 0.007 behind 4 plain ones at 32 MB (1.915 against 1.908) at about twice the
FLOPs. Under BPTT depth does not pay here; wider reads do.
