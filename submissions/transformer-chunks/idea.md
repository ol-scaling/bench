# transformer-chunks

**Parent:** transformer-tokens.

**Idea.** The parent's net and tokenizers, unchanged, with the pass for one byte recorded on a GPU and played back
(two recordings: a byte that starts a chunk, and one that does not), as transformer-pretrain and transformer-window
do. On the parent, each byte costs a hundred or so instructions to the GPU whatever the chunks are, so skipping the
large part saved FLOPs and little time. Recorded, a byte that starts no chunk plays back only the small part. `hnet`
is not recorded: its net decides the chunks as it reads.

The configs are also larger. The parent's are 4 layers x 128 with a byte part as wide, where the byte part is most
of the cost and the large part has little to add. Here the large part is 8 layers x 512 and the byte part one layer
of 256: `l8w512-none` (the control: the large part on every byte), `l8w512-fixed4` and `l8w512-bpe4`. The plain net
of that size is transformer-window's `l8w512-s64`. `bpe4` is the parent's config, kept to hold this code against it.

**Hypothesis.** At this size chunks of 4 bytes should cut both the FLOPs and the time per byte to near a third of
`l8w512-none`'s, at little cost in bits, as the parent found at the small size; and `l8w512-none` should be near
plain `l8w512-s64` in bits (it is that net with a layer on bytes before it).

**What was tried on the way.** With one learning rate for the whole net, the large net's 1e-4, `l8w512-fixed4` was
far behind plain `l8w512-s64`: 3.14 bits per byte against 2.42 at 4 MB of enwik9. The chunks were not the cause. At
a reduced size (4 layers x 256, 60 kB of enwik9, a CPU) `none` was as far behind as `fixed4` at 1e-4 (4.44 and 4.46
against the plain net's 4.09), and both were level with the plain net at 1e-3 (4.02 against 4.00). The large part
starts by giving nothing, so at first the net is its byte part, and at 1e-4 that learns slowly. `local_lr` gives
everything but the large part's layers its own rate: with 1e-3 there and 1e-4 in the large part, `fixed4` reached
4.01 in the same test. The `-lr3` configs are the three large ones with that.

**Known gaps.** `cost()` assumes a chunk every `rate` bytes; the harness reads it once, before the run, so it cannot
follow the chunks as they come. Pair merging's own work, in Python, is not in the FLOPs.

**Outcome.** Not run yet.
