# Byte-level GPT, about 0.8M parameters. Trained by backprop on windows of its full context.
model = dict(arch='gpt', n_layer=4, n_head=4, n_embd=128, context=256)
algo = dict(name='backprop', next_n=256)
