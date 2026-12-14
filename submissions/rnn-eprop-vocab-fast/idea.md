# rnn-eprop-vocab-fast

**Parent:** `rnn-eprop-vocab`. The same net, the same tokens, the same rule, the same configs; only how the work
is issued to a GPU differs, as `rnn-eprop-fast` differs from `rnn-eprop`.

**Idea.** The parent issues a token's dozen small operations from Python one by one, and its GPU is a fifth used.
Here the work of one token is recorded once as a CUDA graph for each of the `every` places a state is kept in, and
played back with one call a token; a change of the weights is recorded too. Two things had to be put differently
for a recording, which cannot hold lists of varying length (see the top of `algorithm.py`): the rows of the table
get a gradient a place, equal rows the sum, in place of a list of the different rows; and a new token's score is
set to its first half's, which is what the parent's weights give it.

**Hypothesis.** The parent's scores up to rounding, at about half the time.

**Outcome (14 Dec 2026).** Both hold. On idle A40s under the harness's settings, `v4k-4k-lr2e-4` over 1 MB of
enwik9:

|                       | ms a byte | bits a byte at 126 kB, 251 kB, 501 kB, 1 MB |
|-----------------------|-----------|---------------------------------------------|
| `rnn-eprop-vocab`     | 0.141     | 3.1604, 2.8859, 2.7692, 2.6267              |
| `rnn-eprop-vocab-fast`| 0.066     | 3.1604, 2.8859, 2.7692, 2.6267              |

The byte net recorded the same way (`rnn-eprop-fast`, 4096 units) takes 0.13, so the token net is now twice as
fast as the byte net on the clock, and not only in FLOPs.

The gate (CPU `v1k-1k`, GPU `v4k-4k-lr2e-4`): runs, determinism and resume pass. The FLOPs check fails as the
parent's does: `cost()` takes a token to be `rate` bytes, and early in a stream, before the tokens are made, a
token is one byte.

**To 100 MB (14 Dec 2026).** 4096 units, bits a byte, against the byte net (`rnn-eprop` and `rnn-eprop-fast`,
`sparse4k`) at its better learning rate for the length, which is 1e-4 at 10 MB and 5e-5 at 100 MB:

|                         | enwik9 10 MB | enwik9 100 MB | babylm 10 MB | babylm 100 MB |
|-------------------------|--------------|---------------|--------------|---------------|
| bytes, the better rate  | 2.392        | 2.174         | 1.634        | 1.439         |
| tokens, lr 2e-4         | 2.316        | 2.099         | 1.592        | 1.397         |
| tokens, lr 1e-4         | 2.394        | 2.099         | 1.638        | 1.398         |

The tokens' lead is the same at 100 MB as at 10 MB: 0.075 on enwik9 and 0.042 on babylm, at about half the time
and 0.6 of the FLOPs a byte. (At 10 MB the parent's runs give the same numbers to 3 decimals.)

**Not done.** The token as a number is still read back from the GPU once a token, for counting pairs.
