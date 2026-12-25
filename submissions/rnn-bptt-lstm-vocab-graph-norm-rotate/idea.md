# rnn-bptt-lstm-vocab-graph-norm-rotate

**Parent:** `rnn-bptt-lstm-vocab-graph-norm` (the recorded token LSTM stack with fast weights, clipping, the
falling rate and layer normalization), config `c512-fast-h20-lr2e-3-s2e4-norm`.

**Why.** The optimizer step of the research order, scheduled on 24 Dec after reading the Viveka paper, whose
part that could carry over to a stream read once is Adam with its second moment kept in a Kronecker eigenbasis.
That part alone is SOAP, which is published with code, so SOAP is what is tested, without Viveka's damping gate.

**Idea.** Adam divides each weight's gradient by its own running size: a diagonal scaling in the basis the
weights are written in. SOAP (Vyas et al. 2024, arXiv 2409.11321; code github.com/nikhilvyas/SOAP, read before
writing this) keeps for a weight matrix the running means of G G' and G' G, takes their eigenvectors QL and QR,
and runs Adam on QL' G QR; the step is rotated back. With `rotate` q that is done for each layer's W:

- statistics: running means with Adam's beta2 (SOAP's default), updated after the step;
- bases: the identity at the first change (so that change is the parent's; SOAP skips its first step), then a
  full eigendecomposition, then every q changes SOAP's refresh: sort the columns by their estimated eigenvalues,
  one power step, a QR;
- the mean squares stay in the rotated basis and are reordered, not rotated, at a refresh (as SOAP's code does);
- left as in the parent, as SOAP leaves them: biases and gains (one-dimensional), the scores' weights
  (vocabulary side), and the token table (rows stepped sparsely).

Differences from SOAP as published: beta1 is 0 and beta2 0.9999 (the line's Adam; SOAP's defaults are 0.95 and
0.95), one change is a window of 20 tokens and not a large batch, and q is 100 or 1000 where SOAP's default is
10 (at 10 the refreshes alone would cost several times the net).

**Cost.** Rotating the step back is two full matrix products a layer and a change, and a change comes every 20
tokens: 711 M FLOPs a byte as counted by cost() at 3 x 512 with q 100, against 32 M for the parent. So this is
first a test of what the rotation buys a byte; only if that is large is it worth making cheap (weights kept in
the rotated basis, or one side only).

**Hypothesis.** If the gradient statistics of W are far from diagonal in the weights' own basis (they are in a
small check: off-diagonal share 0.75 in the identity basis, 0.10 in the eigenbasis), Adam in the eigenbasis
learns more from each window: ahead of the control at 3.16 and 10 MB, the gap not shrinking. FOOF, which
whitened W's inputs alone, failed rung 1 on this line (ledger, `-foof`): if this fails too, second-order
scaling of W is not where the line's sample efficiency is lost.

**Control.** `rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm` (32 M FLOPs): 1.8639 at 3.16 MB,
1.6648 at 10 MB, 1.3984 at 100 MB. For the FLOPs: 3 x 2048 `c2048-fast-h20-s6e4-norm` (301.5 M): 1.9553, 1.6860,
1.3463.

**Configs.** `c512-fast-h20-lr2e-3-s2e4-norm-q100` and `-q1000`: the control's config with `rotate` 100 and 1000.

**Checks.** `rotate` 0 gives the parent's weights to the bit (6000 bytes, CPU); the bases stay orthonormal
(error under 1e-6); the gradient rotated through its two factors equals QL' (X' DP) QR; `harness.check` on CPU:
runs, determinism and resume ok, FLOPs counted 1.91 times the reported, as with every token submission.

## Outcome

Fails. enwik9, seed 0, 3 x 512, bits a byte against the control `c512-fast-h20-lr2e-3-s2e4-norm` (32 M FLOPs):

| MB | q100 (711 M) | q1000 (686 M) | control | q100's lead |
|---|---|---|---|---|
| 1 | 2.1223 | 2.1302 | 2.0913 | -0.031 |
| 3.16 | 1.8740 | 1.8759 | 1.8639 | -0.010 |
| 10 | 1.6682 | 1.6678 | 1.6648 | -0.003 |
| 31.6 | 1.5189 | | 1.5169 | -0.002 |
| 63.1 | 1.4425 | | 1.4413 | -0.001 |

Behind at every point; the gap closed to 0.001 and stayed there. By the rung 1 formula q100 passed (+0.010
projected), which was wrong: a slow start closing is not a crossing. q1000 stopped at 10 MB, q100 at 63 MB. At
22 times the FLOPs Adam in the eigenbasis of W's gradient statistics buys nothing a byte here; with FOOF
(whitened inputs, failed) that is two second-order scalings of W that do not help this line. Not tried: SOAP's
own betas (0.95, 0.95) and refresh every 10, which would need a first moment the recorded line does not have.
