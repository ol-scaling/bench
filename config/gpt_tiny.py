# Byte-level GPT, about 0.1M parameters. Trained by backprop on windows of its full context.
model = dict(arch='gpt', n_layer=2, n_head=2, n_embd=64, context=128)
algo = dict(name='backprop', next_n=128)
