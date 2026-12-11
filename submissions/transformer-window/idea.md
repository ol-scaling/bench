# transformer-window

**Parent:** transformer-pretrain.

**Idea.** The parent learns nothing from a byte until batch x context bytes later, and uses each byte once. This one
changes its weights every `stride` bytes, by one AdamW step on a single row: the last `context` bytes. The windows
overlap, so the weights follow the stream closely, and each byte is trained on context / stride times. The net and
the way it predicts are the parent's, unchanged.

**Hypothesis.** It should gain most on the short rungs, where the parent has made few steps, and pay for it in FLOPs:
training costs context / stride times the parent's. With stride = context it is the parent at batch 1, which is the
control for how much of the gain is the overlap.

**What was tried on the way** (300 kB of enwik9, the tiny net; not kept as runs). A loss over only the bytes new since
the last change did worse than the parent: after a change the context is read again from position 0, so predictions
are made at places in the row that such a loss never trains. The loss over the whole window is what is here.

**Outcome.** Not run yet.
