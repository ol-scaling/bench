# transformer-pretrain

**Parent:** none. This is the baseline the others are measured against.

**Idea.** Ordinary language-model pretraining, done on the stream as it arrives. A transformer over bytes (a token is
a byte). Bytes are gathered until there are batch x context of them; then the weights change once, by one AdamW step on
those bytes cut into `batch` rows of `context`. Every byte is trained on once. Between changes the weights stand still
and each byte is predicted from the `context` bytes before it at most.

**Hypothesis.** This is what online learning has to beat: it learns nothing from a byte until batch x context bytes
later, and uses each byte once. It should do badly on short rungs, where it has made few steps, and close the gap on
long ones.

**Outcome.** As expected. Bits per byte over the stream up to each rung, seed 0:

| dataset | config | FLOPs per byte | 1 MB | 10 MB | 100 MB |
|---|---|---|---|---|---|
| enwik9 | tiny | 1.2 M | 3.77 | 2.78 | 2.29 |
| enwik9 | small | 8.9 M | 4.21 | 3.00 | 2.11 |
| babylm | tiny | 1.2 M | 2.46 | 1.77 | 1.45 |
| babylm | small | 8.9 M | 2.96 | 1.88 | 1.28 |

`tiny`, which changes its weights every 512 bytes, is ahead on the short rungs; `small`, every 2048, overtakes it by
100 MB. Both are still improving at the end. Run on one CPU core: a GPU is 5 to 7 times slower at this size, a byte
at a time.

**Large configs.** `l6w384`, `l8w512`, `l10w640` and `l12w768` (layers, width) are the sizes where a GPU is the
faster. Their settings are the best the earlier code's sweep found on enwik9 at 100 MB: one row of 256 bytes a
change (`batch: 1`), weight decay 0.1, lr 1e-4 (3e-5 for the largest). There they reached 1.86, 1.80, 1.78 and 1.75
bits per byte. Not run here yet.
