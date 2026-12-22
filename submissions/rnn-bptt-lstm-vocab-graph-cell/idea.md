# rnn-bptt-lstm-vocab-graph-cell

**Parent:** `rnn-bptt-lstm-vocab-graph-overlap` (the recorded token LSTM stack: Adam without a first moment, the
fast weights, the clipping of the gradient, windows of 20 tokens).

**Idea.** Wide nets break down late: plain 1024 cells at a rate of 1e-3 at 28 MB, clipped ones at 36 MB, plain
2048 cells at 5e-4 at 45 MB, and the best config (3 layers of 1024 with the fast weights, 5e-4) at 79 MB of
babylm. The checkpoints of the first showed what grows (ledger, 19 Dec 09:40): the largest cell memory went from
16 at 10 MB to 71560 at 31 MB, the gradient from 4.5e-4 to 119. Clipping the gradient against its own running
size only delayed it, because that size grows too; halving the rate is what has held so far, and it costs the
start. A cell's memory is a sum its forget gate can keep whole, and a stream never sets it back to 0 as the end
of a sequence does in ordinary training: nothing bounds it (Krueger and Memisevic 2015 note that the memory's
norm can grow linearly while the output is bounded). The output reads the memory through tanh, so a memory
beyond a few units tells the net nothing more. Here it is clipped to [-cell_clip, cell_clip] after every token:
the `cell_clip` of Sak et al.'s LSTM (2014) as TensorFlow's LSTMCell has it ("the cell state is clipped by this
value prior to the cell output activation"). The gradient is the clipped net's, checked against autograd.

**Hypothesis.** The breakdown starts in the memories. With them bounded at 8 (half the largest a sound net of
1024 cells held at 10 MB; tanh(8) is 1 to seven places), 1024 cells at 1e-3 run 100 MB sound, plain and with the
fast weights, and score as the unclipped net where that was sound (the bound is rarely reached early). If so the
full rate is open to wide nets again: at 10 MB 1e-3 was 0.019 ahead of 5e-4 with the fast weights (1.6888
against 1.7075). If the net still breaks down with its memories bounded, the cause is elsewhere (the weights
themselves), and that is worth knowing.

**Control.** Plain: `rnn-bptt-lstm-vocab-graph` `c1024` (90.0 M FLOPs, 1e-3: 1.8679, 1.7013, 1.6134 at 28 MB,
then broken, 2.65 at 31.6 MB) and `c1024-lr5e-4` (1.9001, 1.7131, 1.4996). With the fast weights:
`rnn-bptt-lstm-vocab-graph-overlap` `c1024-fast-h20` (1e-3: 1.8992, 1.6888, stopped sound at 12.6 MB) and
`c1024-fast-h20-lr5e-4` (92.8 M: 1.9412, 1.7075, 1.4041). At 256 cells `c256-fast-h20` (12.2 M: 1.9457, 1.7292,
1.4723), to see what the bound costs a net that needs none.

**Configs.** `c1024-cell8` (plain, 1e-3, window 10: the run that broke at 28 MB, with the bound),
`c1024-fast-h20-cell8` (1e-3), `c1024-fast-h20-lr5e-4-cell8`, `c256-fast-h20-cell8`. The FLOPs are the
controls' (4 more a cell, layer and token).

**Checks.** With `cell_clip` 0, and with 1e6: the parent's losses to the bit, with and without the fast weights.
With bounds of 0.2 to 0.5 on 2 layers of 16 cells (4% to 8% of the steps clipped), windows of 8, 12 and 20,
strides of 4, 8 and 10: every weight's gradient within 7e-7 of autograd's through the clipped net. On 3 layers
of 32 cells over 6000 tokens the largest memory is 16.6 without the bound; bounds of 8 and 3 change the loss by
less than 1 part in 10000. Type-checked. The gate passes on CPU and GPU but for the FLOPs count.

## Outcome

Refuted (21 Dec, enwik9, seed 0). `c1024-cell8` (plain, 1e-3) was sound to 20 MB (1.6310, 0.002 ahead of the
unbounded run) and broke down over 20 to 22.4 MB (1.97 bits a byte over the stretch); the unbounded run broke
at 28 MB. Holding the memories to 8 prevents nothing: their growth was a symptom of the breakdown, not its
start. `c1024-fast-h20-cell8` (1e-3) was sound at 35 MB when stopped, 0.007 behind the half rate and falling
(it had been 0.039 ahead at 3.16 MB), so the full rate loses to the half rate at 1024 cells even while sound.
`c256-fast-h20-cell8` and `c1024-fast-h20-lr5e-4-cell8` run to their rung 1 verdicts for what the bound does
to the score.
