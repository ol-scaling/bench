# The ladder down to fully online: one transformer, updates every 256, 64 and 1 bytes, three learning rates each.
base = ['config/gpt_small.py']
runs = [dict(algo=dict(next_n=n), opt=dict(lr=lr), run=dict(seed=0))
        for n in (256, 64, 1) for lr in (1e-4, 3e-4, 1e-3)]
