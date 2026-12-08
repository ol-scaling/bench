# One-layer tanh RNN with 32 units, trained by exact RTRL, one update per byte (fully online).
model = dict(arch='rnn', n=32, cell='tanh')
algo = dict(name='rtrl', next_n=1)
