# rnn-eprop-stack-bptt-memory

**Parent:** `rnn-eprop-stack-bptt`. The same net, falling rate, AdamW and rule (BPTT over a window of 16 bytes).

**Idea.** The parent's gradient is blind before its window: nothing teaches the net to keep what it will need 100
bytes on. A memory that is written by weights nobody learns needs no such teaching. Beside the top layer stands a
matrix M of `memory` rows and `width` columns. With h the top layer's state at a byte:

    k = K h / |K h|         the key              K frozen, random
    v = F h                 the value            F frozen, random
    M = keep * M + w k v'   keep frozen, a rate for each row between `slow` and `slowest`; w = sqrt(1 - keep^2)
    q = Q h                 the query            Q learned
    r = q' M                what is read
    scores = h Wo + r Wr + bo                    Wr learned, 0 at the start

Only the read is learned (Q and Wr). The gradient takes the memory as it stood before the byte as a constant, and
goes through the query and through the byte's own key and value into h; from there it is the parent's.

**What is known.** Elsayed, Pham and Mahmood, "Streaming Recurrent Memory" (arXiv 2610.34833; its equations read
again 18 Dec before this was written). Their memory is H = Lambda(x) H + k v', keys normalised, read q' H, writes
frozen random and semi-orthogonal, the read and the fading learned, trained by a gradient of one step. On bytes
of TinyStories, one update a byte, it is ahead of every recurrent baseline they trained the same way; frozen
writes beat learned ones in their ablation. No code was found. What differs here, and why:

- K, F and Q read a few units each at random places (theirs are dense): dense ones on 1024 units would cost a
  third of the net.
- The fading is frozen, a rate for each row spread as theirs are at the start (the radius of a ring), and not a
  learned function of the input. One thing at a time; learning it is the next config if this pays.
- The write is scaled by sqrt(1 - keep^2). Without it the slow rows hold ten times what the fast ones do and
  what is read swings the scores by several units in the first kilobytes (measured: 5.05 bits a byte over the
  first 12 kB against 4.98 for the parent; 5.01 with the scale).
- No clock, no previous-input terms in the key, no tracking vector: the stack under it already carries those.
- The net under it is trained by BPTT over 16 bytes, not one step.

**Hypothesis.** Ahead of the parent by 0.02 or more at 10 MB at the same learning rate, and by more at 100 MB,
since what the memory reads grows more useful as h does. The larger memory is ahead of the smaller. If the two
are level with the parent, the next things to try are the learned fading and a read into the top layer's input
(not only the scores).

**Control.** `rnn-eprop-stack-bptt` `l4-1k-f64-e16`: 8.0 M FLOPs, 2.237 at 3.16 MB, 2.031 at 10 MB, 1.948 at
20 MB, 1.908 at 32 MB.

**Configs.** 4 layers of 1024 reading 64 and 64, a window of 16 bytes, lr 3e-4 falling with decay 1e6 bytes.

- `l4-1k-f64-e16-m256-w64`: 256 rows of 64, keeping 0.9 to 0.999 a byte. 8.4 M FLOPs.
- `l4-1k-f64-e16-m1024-w128`: 1024 rows of 128. 9.7 M (control at that cost: `l4-1k-f32-fb128-e16`, 8.9 M:
  2.191, 2.001, 1.923, 1.885).
- `l4-1k-f64-e16-m256-w64-long`: 256 rows of 64, keeping 0.99 to 0.9999.

**Checks.** The gradient against autograd in double precision, with the memory before each byte held constant
there too, the last window of several, worst relative difference over all weights: 1 layer with windows of 1 and
8, 9.8e-11 and 1.6e-9; 2 layers, 4 bytes, 3.8e-10; 4 layers, 16 bytes, 1.3e-9; 3 layers, 32 bytes, 1.0e-9 (not
1e-16: the key's length has AdamW's 1e-8 added to it and the backward pass leaves that out). With `memory: 0`
the parent to the bit over 2000 bytes. `python -m harness.check` on CPU: runs, determinism, resume and FLOPs
pass (`m256-w64`: 8.37 M reported, 8.91 M counted; `m1024-w128`: 9.70 M, 10.39 M).

## Outcome

Level; the hypothesis was wrong. Enwik9, seed 0, at 3.16 and 10 MB (18 Dec): `m256-w64` 2.234, 2.028;
`m256-w64-long` 2.239, 2.028; `m1024-w128` 2.235, 2.026; the parent 2.237, 2.031. Ahead by 0.003 to 0.005, under
the 0.005 that counts, and the larger memory is 0.025 behind what the same FLOPs buy as reads below (2.001 at
8.9 M). A frozen random store read linearly into the scores is one more weak predictor. `m256-w64` runs on to
32 MB; the other two were stopped. Followed up by `rnn-eprop-stack-bptt-memory-feed` (the read goes back into
the net).
