# transformer-tokens

**Parent:** transformer-window.

**Idea.** The parent runs its whole net on every byte. This one reads the stream in chunks while still predicting
every byte, so the API is as it was. A layer on bytes reads each byte and predicts the next one; the parent's net (the
large part) runs only where a chunk starts, and what it gives is added to every byte of that chunk. Where chunks start
is the tokenizer's choice, learned from the stream as it passes, and the only thing the configs differ in:

| config | where a chunk starts |
|---|---|
| `none` | at every byte: the control, the large part on bytes |
| `fixed4` | every 4 bytes |
| `bpe4` | at the end of the longest run that pair merging has made a chunk; the merges are learned on the way |
| `surprise4` | at a byte the net gave little chance, one in 4 |
| `hnet4` | where the byte layer's reading of a byte is unlike that of the byte before; learned by the loss, as in H-Net |

All aim at 4 bytes a chunk. Learning is the parent's: one step every 32 bytes on the last 128.

**Hypothesis.** A tokenizer should cost little in bits and save most of the large part's FLOPs: 13.6 M per byte against
33.8 M for `none`, and 26.5 M for the parent at this size. A tokenizer that cuts where the text does (`bpe4`,
`surprise4`, `hnet4`) should lose less than one that cuts blindly (`fixed4`), and `hnet4`, which is trained for the
prediction itself, least.

**What was tried on the way** (enwik9, up to 1 MB; not kept as runs).

- A byte part 64 wide, a layer before the large part and one after, learned slowly: 3.16 bits per byte at 1 MB
  against the parent's 2.87. The chunks were not the cause: `none` was as slow, and so is the parent's own 64-wide net
  when given a context of 128 bytes, at any learning rate. Starting the large part's output at zero changed nothing
  (it is kept). A byte part 128 wide with no layer after the large part is what is here: 2.83 at 1 MB.
- `hnet4` with the paper's weight on the loss that holds the chunks to their length (0.03) drifted to 5.5 bytes a
  chunk. At 1.0 it holds 4.3, and that is the config.
- Pair merging once every 64 bytes took too long to reach 4 bytes a chunk, and the run cost more than it reported
  over its first 100 kB. It merges every 8 bytes.

**Outcome.** As hoped at 10 MB, by small margins. Bits per byte over the first 10 MB, the mean of three seeds and
the spread between them:

| dataset | `none` | `fixed4` | `surprise4` | `bpe4` | `hnet4` |
|---|---|---|---|---|---|
| enwik9 | 2.375 ± 0.007 | 2.376 ± 0.005 | 2.373 ± 0.008 | 2.373 ± 0.010 | 2.365 ± 0.007 |
| babylm | 1.641 ± 0.003 | 1.642 ± 0.001 | 1.638 ± 0.002 | 1.635 ± 0.002 | 1.638 ± 0.003 |
| FLOPs per byte | 33.8 M | 13.6 M | 13.6 M | 13.6 M | 14.6 M |

A tokenizer costs nothing in bits and saves 60% of the FLOPs: `fixed4` is level with `none`. The tokenizers that are
learned are ahead of `fixed4` by 0.003 to 0.011, and of `none`; `hnet4` is first on enwik9 and `bpe4` on babylm. The
order took long to show. At 1 MB `hnet4` was last, 0.012 behind `fixed4` on enwik9, while its chunks were still
moving; it drew level near 4 MB and has gained since. The four tokenizers are being carried on to 100 MB; at 35 MB
`hnet4` is ahead of `fixed4` by 0.023 on enwik9 (2.210 against 2.233) and by 0.013 on babylm (1.466 against 1.479),
with `bpe4` and `surprise4` between them.
