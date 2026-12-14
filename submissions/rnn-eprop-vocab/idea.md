# rnn-eprop-vocab

**Parent:** `rnn-eprop`. The same recurrent net and the same rule (e-prop: each weight's effect kept on the unit it
feeds), read and scored in tokens through the harness's token API.

**Idea.** A recurrent net pays one step for each thing it reads. If it reads tokens of several bytes, it takes
fewer steps a byte, so the same net costs less and runs faster. The tokens are made here, online, from the stream
itself and from nothing else: every `grow` tokens the `merges` most frequent pairs of neighbouring tokens become
new tokens (at most `longest` bytes), until `vocabulary` is full. A new token starts with the input row of its
second half and the output column of its first half. The harness holds the table and splits the stream; this code
never sees a byte before it is scored.

The output layer is wide now (`vocabulary` scores and not 256), so it is of low rank: `hidden` to `rank` to
`vocabulary`. With `vocabulary: 256` no token is ever made and the net reads bytes: the control, on the same code.

**Hypothesis.** Time and FLOPs a byte fall by nearly the bytes a token; the score a byte stays about the same once
the vocabulary is full, and is behind early, while the tokens are still being made.

**Outcome.** 1 MB of enwik9, one seed, an A40 (13 Dec 2026). ms a byte and bytes a token are over the last quarter.

| net | config | tokens | bytes a token | ms a byte | FLOPs a byte | bits a byte |
|---|---|---|---|---|---|---|
| 4096 units | `rnn-eprop` sparse4k | 256 | 1.00 | 0.30 | 11.6 M | 2.848 |
| 4096 units | v256-4k (control) | 256 | 1.00 | 0.47 | 11.8 M | 2.878 |
| 4096 units | v1k-4k | 1024 | 2.06 | 0.23 | 6.5 M | 2.908 |
| 4096 units | v4k-4k | 4096 | 2.79 | 0.17 | 7.3 M | 2.869 |
| 16384 units | `rnn-eprop` sparse16k | 256 | 1.00 | 0.82 | 62.1 M | 2.837 |
| 16384 units | v4k-16k | 4096 | 2.79 | 0.33 | 27.2 M | 2.990 |

(The control and the two 16384 rows were timed on one node, the rest on another; the same run timed on both
differs by a tenth.)

- Against its own control, 4096 tokens make the 4096 net 2.7 times as fast, the bytes a token nearly in full, at
  the same score (2.869 against 2.878).
- Against `rnn-eprop` itself the gain is 1.7 times at 4096 units and 2.5 times at 16384. It is smaller because
  this code's step is slower than the parent's (0.47 against 0.30 ms as a byte net): the low-rank output and the
  masking of tokens not yet made.
- The score is behind early (3.55 against 3.39 bits at 126 kB) and nearly level at 1 MB for 4096 units. At 16384
  units it is 0.15 bits behind and worse than the smaller token net, so that config is not tuned (its learning
  rate was not searched).
- 1024 tokens give 2.06 bytes a token and a worse score than 4096; the larger vocabulary is the better of the two.

**To 10 MB** (13 Dec 2026; one seed; bits a byte, enwik9 / babylm; 4096 units). These went through the harness's
loop from a script that keeps no run folder, so they are not on the benchmark page; the runs are to be made again
with `harness.run`.

| config | learning rate | 1 MB | 2.5 MB | 5 MB | 10 MB |
|---|---|---|---|---|---|
| `rnn-eprop` sparse4k (bytes) | 5e-5 | 2.848 / 1.967 | 2.685 / 1.827 | 2.563 / 1.750 | 2.439 / 1.649 |
| v256-4k (bytes, this code) | 5e-5 | 2.878 / 1.979 | 2.688 / 1.828 | 2.557 / 1.747 | 2.434 / 1.647 |
| v4k-4k | 5e-5 | 2.869 / 2.015 | 2.744 / 1.891 | 2.648 / 1.826 | 2.536 / 1.726 |
| v4k-4k-e6 (a change every 6 tokens) | 5e-5 | 2.792 / 1.971 | 2.700 / 1.864 | 2.623 / 1.806 | 2.533 / 1.719 |
| v4k-4k-lr1e-4 | 1e-4 | 2.730 / 1.949 | 2.601 / 1.810 | 2.502 / 1.733 | 2.393 / 1.634 |
| v4k-4k-lr2e-4 | 2e-4 | 2.627 / 1.889 | 2.495 / 1.748 | 2.403 / 1.675 | 2.317 / 1.588 |
| v4k-4k-lr4e-4 | 4e-4 | / 1.880 | / 1.746 | / 1.685 | / 1.613 |

- With the parent's learning rate the tokens fall behind as the stream goes on, 0.10 bits at 10 MB. The control
  is level with the parent, so that was the tokens and not this code.
- It was the learning rate. At 2e-4 the tokens are 0.12 bits ahead of the bytes on enwik9 and 0.06 on babylm at
  10 MB, at 1.7 times the speed and 7.3 M FLOPs a byte against 11.6 M. 4e-4 is past the best on babylm.
- Not yet fair: the bytes were not tried at a higher learning rate over 10 MB (their 5e-5 is the earlier code's
  best at 100 MB). A control at 1e-4 is running.
- Changing the weights more often (every 6 tokens, about every 16 bytes as the parent does) gains nothing at 10 MB
  and takes over twice the time.
- 16384 units are not tuned: 1.842 on babylm at 10 MB against the parent's 1.631, and 2.667 on enwik9 with a
  change every 6 tokens against 2.383.

**A ready-made tokenizer, for comparison.** Before this, a trial (`rnn-eprop-tokens`, since removed: it broke
rule 3 of SPEC.md) gave a 4096 net tiktoken's GPT-2 vocabulary beside a byte net, with the parent's learning rate.
At 10 MB it scored 2.459 / 1.686 at 7.6 M FLOPs a byte, its own control in bytes 2.435 / 1.674 at 14.1 M: about
the score of bytes at half the cost. The vocabulary learned here, with a learning rate of its own, does better
than that without anything from outside the run.

**Not done.** One seed; the table above stops at 10 MB.
`cost()` is read once, with a fixed guess of the bytes a token, so the FLOPs
gate fails early in a run, while tokens are still single bytes. No `state_dict`, so a run cannot be carried on.
The step is not recorded as a CUDA graph.
