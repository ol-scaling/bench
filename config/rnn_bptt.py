# One-layer tanh RNN with 256 units, trained by truncated BPTT over 64 steps, one update per 64 bytes.
model = dict(arch='rnn', n=256, cell='tanh')
algo = dict(name='bptt', next_n=64, T=64)
