# rnn-bptt-lstm-vocab-graph-norm-ponder

**Parent:** `rnn-bptt-lstm-vocab-graph-norm` (the recorded token LSTM stack with fast weights, clipping, the
falling rate and layer normalization), config `c512-fast-h20-lr2e-3-s2e4-norm`.

**Why.** The user's request of 24 Dec: let the net think for several steps on each token it reads, a fixed count
and no learned halting, and see on the first 10 MB of babylm whether that brings a lower loss sooner. The early
text there is simple (the stream's first 152 MB are CHILDES, child-directed speech; by zlib it is level at 2.0 to
2.3 bits a byte over the first 100 MB, so there is no ramp inside the part tested), and more compute a token in
the form of width does not help there: at 10 MB 3 x 512, 768 and 1024 cells stand at 1.2103, 1.1999 and 1.2125.

**Prior work (read before writing this).** Graves (2016), adaptive computation time: the input repeated for a
learned count of steps with a flag on the first; on Hutter-prize Wikipedia "the error rates are fairly similar
with and without ACT". Fojo, Campos and Giro-i-Nieto (2018), Repeat-RNN: a fixed count does as well as the
learned one, on parity and addition only. PonderNet (Banino et al. 2021) has no language modelling. Deep
transitions with weights of their own for each step did help character models over many epochs (recurrent
highway networks, Zilly et al. 2017; fast-slow RNN, Mujika et al. 2017). On this line `-loop` tied the layers
of a stack: ahead for the first 3 to 7 MB of enwik9, behind after.

**Idea.** With `ponder` p each token is given to the whole stack p times in a row: the same weights, the state
carried from step to step, the scores read after the last step only. Steps after the first add a learned row
(`flag`, one a layer and step, zero at the start) to what goes into the gates, so the net can tell them apart.
The gradient is exact through all the steps of the window's 20 tokens. Weights: the parent's plus the flags.
Work: the recurrent part p times, the scores' part once.

**Hypothesis.** If what is short early on is computation a token and not weights, p of 2 or 4 is ahead of the
parent over the first megabytes of babylm, and by more than a wider net at the same FLOPs. If the steps only
make the credit path longer, it is level or behind.

**Controls,** babylm, bits a byte at 0.316, 1, 3.16, 10 MB: the parent's config (32 M FLOPs; to be run); for
the FLOPs `c768-fast-h20-lr2e-3-s2e4-norm` (58.8 M): 1.7672, 1.5114, 1.3428, 1.1999, and
`c1024-fast-h20-lr2e-3-s2e4-norm` (92.9 M): 2.0483, 1.6099, 1.3792, 1.2125.

**Configs.** `c512-fast-h20-lr2e-3-s2e4-norm-p2` (44.7 M) and `-p4` (about 70 M): the parent's config with
`ponder`. `c512-l1-fast-h20-lr2e-3-s2e4-norm-p4` (16.4 M): one layer thinking four steps, with its control
`-p1` (the parent's code to the bit).

**Checks.** `ponder` 1 gives the parent's weights to the bit; the step's sign against a finite difference of the
window's loss, for W and the flags with `ponder` 3: 46 of 48; `harness.check` on CPU: runs, determinism, resume
ok, FLOPs counted 2.02 times the reported (as with every token submission).

## Outcome

babylm, 10 MB, seed 0, bits a byte (window in tokens; steps = window x ponder):

| layers | window | ponder | FLOPs | 0.1 MB | 0.316 MB | 1 MB | 3.16 MB | 10 MB |
|---|---|---|---|---|---|---|---|---|
| 3 | 20 | 1 | 32.0 M | 2.2278 | 1.6823 | 1.4846 | 1.3361 | 1.2012 |
| 3 | 20 | 2 | 44.7 M | 2.3249 | 1.7299 | 1.5084 | 1.3518 | 1.2089 |
| 3 | 20 | 4 | 70.1 M | 2.5680 | 1.8490 | 1.5710 | 1.3902 | 1.2371 |
| 1 | 20 | 1 | | 2.0430 | 1.6675 | 1.5126 | 1.3703 | 1.2445 |
| 1 | 20 | 4 | 16.4 M | 1.9563 | 1.6143 | 1.4843 | 1.3592 | 1.2318 |
| 3 | 10 | 1 | 36.1 M | 2.0253 | 1.5855 | 1.4333 | 1.3000 | 1.1855 |
| 3 | 10 | 2 | 48.8 M | 2.0409 | 1.6008 | 1.4414 | 1.3073 | 1.1894 |
| 3 | 5 | 1 | 44.4 M | 1.8482 | 1.5204 | 1.3967 | 1.2793 | 1.1857 |
| 3 | 5 | 4 | 82.6 M | 1.9492 | 1.5779 | 1.4258 | 1.2988 | 1.1988 |

- One layer: thinking helps at every point (0.013 at 10 MB), and up to 1 MB one layer with 4 steps is ahead of
  3 plain layers at half their FLOPs; at 10 MB 3 plain layers are 0.031 ahead of it.
- Three layers: thinking is behind at every point. Most of the cost with 2 steps was the longer path of the
  gradient (the user's confound): at 20 steps in all it is 0.004 behind at 10 MB, against 0.008 with 40.
  With 4 steps it is 0.013 behind at equal steps.
- What the controls show: a shorter window (more changes of the weights) is the gain. Window 10 ends 10 MB at
  1.1855 and window 5 at 1.1857 against 1.2012 with 20; window 5 leads up to 3.16 MB. The falling rate counts
  changes, so the shorter windows also had a rate falling sooner; not yet separated.

Follow-ups: `-ponder-each` (the target on every step); the shorter window on enwik9 and against overlapping
windows (configs `-h10-`, `-h5-`, `-h20-st10-`, `-h20-st5-`, `-h10-...-s4e4-` here, all with `ponder` 1).
