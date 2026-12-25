# rnn-bptt-mlstm-vocab

**Parents:** `transformer-window-vocab` (the tokens, the rule, autograd and AdamW on the window just read) and the
reference xLSTM, `xLSTMLarge` of github.com/NX-AI/xlstm (the net of xLSTM 7B, Beck et al. 2025, arXiv 2503.13427;
the cell of Beck et al. 2024, arXiv 2405.04517).

**Idea.** A modern recurrent net in place of the LSTM stack, taken from its reference code and not rebuilt from
memory. Each block is x + mLSTM(norm(x)) then x + net(norm(x)). The mLSTM's memory is a matrix a head (keys by
values) with one forget and one input number a head, both from the input alone and the input gate exponential,
kept stable by the reference's running maximum m. Nothing of the state feeds the gates, so the recurrence is a
number times the old state: what a block cannot do alone the depth does, and the published nets are 12 blocks or
more, not 3 wide layers. The start is the reference's (gate weights 0, input gate bias -10, forget gate bias 3 to
6). Checked against the reference's step (`mlstm_kernels/torch/recurrent/native_step.py`): the state after 7 steps
is the same to the bit, the block's output to 2e-7; a token at a time gives the scores of the whole window.

What is this benchmark's and not the paper's: one pass, a window of 20 tokens whose start state is taken as given,
one step of AdamW a window (the papers train on contexts of 2048 and more, in batches); a bias on the scores.

**Why it might help.** In the xLSTM paper's own ablation a plain stack of LSTM layers is far behind the same cell
inside blocks with a norm before, a skip around and a net after (perplexity 2418 against 35), and the exponential
gate and the matrix memory take it on to 13.5, ahead of Mamba and a transformer at the same size and data. Our
line is the plain stack. Against: all that evidence is from many passes of long contexts, and nothing published
says how these cells do with windows of 20 tokens and one pass.

**Hypothesis.** At the FLOPs of 3 x 512 LSTM cells (32 M a byte) 12 blocks of width 256 (35 M) are ahead at 10 MB
of enwik9 by the ladder's rule.

**Control.** `rnn-bptt-lstm-vocab-graph-norm` `c512-fast-h20-lr2e-3-s2e4-norm` (32.0 M FLOPs): 2.0913, 1.8639,
1.6648 at 1, 3.16, 10 MB; 1.3984 at 100 MB. The same tokens, rule and window.

**Configs.** `l12w256-h20-lr1e-3` (the paper's rate), `-lr3e-4`, `-lr1e-4`, and `-lr1e-3-s2e4` (the falling rate
that won on the LSTM line).

## Outcome

Pending.
