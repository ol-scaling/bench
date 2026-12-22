# rnn-eprop-stack-bptt-memory-feed

**Parent:** `rnn-eprop-stack-bptt-memory`. The same net, rule (BPTT over 16 bytes) and memory.

**Idea.** In the parent what the memory gives, r, goes into the scores and nowhere else. At 10 MB that was worth
0.003 bits a byte (18 Dec): a linear read of a random store, added to the scores, is one more weak predictor.
The net itself never sees what it recalled, so it cannot compute with it, or learn to ask for what it can use.
Here the top layer reads r of the byte before, through a learned matrix R that starts at 0:

    z = tanh(W x + b + R r)        for the top layer; its gate is as before

The gradient gains one path: from the top layer's tanh at a byte, through R, into r of the byte before, and
through that byte's query, key and value into its state. The memory as it stood before a byte is still a
constant (nothing that writes is learned), and so is the r the first byte of a window reads.

**What is known.** Elsayed, Pham and Mahmood, "Streaming Recurrent Memory" (arXiv 2610.34833, read again 18 Dec):
the read is "passed to the output function"; how it enters their residual blocks is not said in the text read,
and in a stack of blocks the output of one is the input of the next, so their upper blocks do see what the lower
ones recalled. That is the part the parent left out. Feeding a read back into a recurrent net is the standard
form of a memory-augmented net (Graves et al. 2014, Neural Turing Machines; there the writes are learned too,
which needs credit through time and is not done here).

**Hypothesis.** Ahead of plain BPTT by 0.02 or more at 10 MB. If it is level again, a frozen random store read
linearly is not something this net can use at this size, and the memory is closed until the fading or the
writes are learned.

**Control.** `rnn-eprop-stack-bptt` `l4-1k-f64-e16` (8.0 M FLOPs: 2.237, 2.031 at 3.16 and 10 MB); the parent
`l4-1k-f64-e16-m256-w64` (8.4 M: 2.234, 2.028); and at this cost `rnn-eprop-stack-bptt` `l4-1k-f32-fb128-e16`
(8.9 M: 2.191, 2.001).

**Configs.** 4 layers of 1024 reading 64 and 64, a window of 16 bytes, lr 3e-4 falling with decay 1e6 bytes, 256
rows of 64.

- `l4-1k-f64-e16-m256-w64-feed`: rows keeping 0.9 to 0.999 a byte. 8.8 M FLOPs.
- `l4-1k-f64-e16-m256-w64-feed-long`: rows keeping 0.99 to 0.9999.

**Checks.** The gradient against autograd in double precision (the memory before each byte and the first r of
the window held constant there too), the last window of several, worst relative difference over all weights:
1 layer with windows of 1 and 8, 2.8e-10 and 1.1e-9; 2 layers, 4 bytes, 1.0e-9; 4 layers, 16 bytes, 9.1e-10;
3 layers, 32 bytes, 8.6e-10 (as the parent: the 1e-8 in the key's length is left out of the backward pass).
With `feed: false` the parent's loss over 2000 bytes to 7 places (the memory's gradient is summed byte by byte
here, at once there).

## Outcome

Level, by this file's own measure. Enwik9, seed 0, at 3.16, 10 and 20 MB: `-feed` 2.230, 2.023, 1.939;
`-feed-long` 2.244, 2.029, 1.942; plain BPTT 2.237, 2.031, 1.948. Ahead by 0.008 at 10 MB, not 0.02, and 0.022
behind 128 below at the same FLOPs (2.001). And forward calibration (`rnn-eprop-stack-bptt-cal`), which only
rescales the scores and costs nothing, gives the same 2.230 and 2.023: the memory's lead may be no more than
that. `-feed-long` stopped at 25 MB; `-feed` runs to 32 MB. The frozen random store is closed; a memory would
have to learn what it writes and how fast it fades.
