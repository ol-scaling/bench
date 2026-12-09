"""The first scaling batch: UORO (fully online, one update per byte) against a transformer trained by backprop on windows,
at matched parameter counts, from 0.04M to 280M. Prints to-do lines for scripts/qd.py; append them to ROOT/todo.txt.

    python scripts/scaling_todo.py >> /ccn2/u/tyhua/scaling/todo.txt

Data size is read off each run's log (prequential: the code length at every 10 kB is in log.jsonl), so one run per size
gives the whole data axis up to its --end. The transformer runs twice: next_n 1 (an update per byte, UORO's protocol)
and next_n 256 (an update per window, the usual way, 256x cheaper, so it reaches all of enwik8).

Weights are shares of an A40: UORO up to 1024 units is launch-bound (GPU 10% busy), so four share a GPU.
Learning rates: UORO lr = min(1e-4, 0.025 / hidden): ten times more drives every dense tanh unit to |h| = 1 within
20 kB, after which only the readout learns (the unigram, 5.38 bits per byte at every size; seen 2026-12-08);
transformers 3e-4 at next_n 1 and 1e-3 at 256, 3x lower for the two largest. A run that diverges comes back at a third.
"""
GPT = [  # n_layer, n_head, n_embd, ~params
    (2, 2, 64), (2, 4, 128), (4, 4, 128), (4, 4, 256), (6, 6, 384), (8, 8, 512), (12, 12, 768)]
UORO = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]


def gpt_params(L, d, context=256):
    return 12 * L * d * d + 256 * d + context * d + 256 * d


def line(weight, name, flags):
    print(f'{weight} {name} {flags}')


for h in UORO:
    lr = min(1e-4, 0.025 / h)                        # 10x higher saturates the tanh state within 20 kB (2026-12-08)
    end = {8192: '3e6', 16384: '2e6'}.get(h, '1e7')
    w = 0.25 if h <= 1024 else 0.5 if h <= 4096 else 1
    line(w, f'uoro-h{h}', f'--config config/uoro_rnn256.yaml --algo.net.hidden {h} --algo.optimizer.lr {lr:.3g} --end {end}')
line(1, 'uoro-sparse65k', '--config config/uoro_sparse_rnn65k.yaml --end 1e7')
for L, H, d in GPT:
    big = d >= 512
    for n, lr, end in ((1, 1e-4 if big else 3e-4, '3e6' if d == 768 else '1e7'), (256, 3e-4 if big else 1e-3, '1e8')):
        w = 1 if d >= 768 else 0.5                      # even L8d512 at next_n 1 keeps an A40 only a third busy
        line(w, f'gpt-L{L}d{d}-n{n}',
             f'--config config/window_backprop_gpt_small.yaml --algo.net.n_layer {L} --algo.net.n_head {H} '
             f'--algo.net.n_embd {d} --algo.next_n {n} --algo.optimizer.lr {lr:.3g} --end {end}')
