"""Test 12: the benchmark compares like with like, and shows what makes runs differ.

Runs on two streams are ranked apart and neither ranking holds the other's runs; a row shows exactly the settings in
which its run differs from the others shown.

The budget figure (--plot budget) is made from the run folders alone: a dot per run that reached the data size, and per
series the best configuration at each budget, its seeds averaged; a run added, or made longer, changes the next figure.
"""
import argparse, json, os
import pytest
import yaml
import bench, train

SMALL = ['--config', 'config/window_backprop_gpt_tiny.yaml', 'algo.net.n_embd=16', 'algo.net.context=16',
         'algo.next_n=16', 'log_every=1000', '--allow_dirty', 'dtype=float64']


def run(datadir, out, data='tiny', *extra):
    return train.main([f'data={os.path.join(datadir, data)}', 'end=2000', f'out={out}', *SMALL, *extra])


def report(root, **kw):
    args = dict(at_bytes=None, at_flops=None, plot=None, out='bench.png', data=None, algo=None, status=None, min_bytes=0)
    bench.report(bench.load(str(root)), argparse.Namespace(**{**args, **kw}))


def test_rows_show_what_differs(datadir, tmp_path, capsys):
    run(datadir, tmp_path / 'r', 'tiny', 'algo.optimizer.eps=1e-8')
    run(datadir, tmp_path / 'r', 'tiny', 'algo.optimizer.eps=1e-6')
    report(tmp_path / 'r', at_bytes=1000)
    out = capsys.readouterr().out.splitlines()
    rows = out[out.index(next(l for l in out if l.lstrip().startswith('bpb'))) + 1:]
    assert len(rows) == 2 and all(r.rstrip().endswith(('optimizer.eps=1e-06', 'optimizer.eps=1e-08')) for r in rows)
    assert all(r.split()[-1].startswith('optimizer.eps=') for r in rows)  # nothing else differs
    shared = next(l for l in out if l.startswith('all:'))
    assert 'optimizer.betas=[0.9, 0.95]' in shared and 'seed=0' in shared


def test_streams_are_ranked_apart(datadir, tmp_path, capsys):
    with open(os.path.join(datadir, 'tiny'), 'rb') as f, open(os.path.join(datadir, 'tiny2'), 'wb') as g:
        g.write(f.read()[::-1])                                            # another stream of the same length
    a, b = run(datadir, tmp_path / 'r', 'tiny'), run(datadir, tmp_path / 'r', 'tiny2')
    report(tmp_path / 'r', at_bytes=1000)
    out = capsys.readouterr().out
    blocks = out.split('== ')[1:]
    assert len(blocks) == 2 and blocks[0].startswith('tiny ') and blocks[1].startswith('tiny2 ')
    ids = [{l.split()[3] for l in blk.splitlines() if l.split()[2:3] == ['done']} for blk in blocks]   # rows' run ids
    assert ids == [{os.path.basename(a)}, {os.path.basename(b)}]
    assert all('1 of 1 runs reached it' in blk for blk in blocks)


# ---------------------------------------------------------------- the budget figure, on run folders written by hand

def fake(root, name, bpb, flops_per_byte, nbytes=3000, seed=0, algo='uoro', every=1000, **settings):
    """A run folder as train.py leaves it: nbytes scored at a constant bpb and cost, a log line every `every` bytes."""
    d = root / name
    d.mkdir(parents=True)
    cfg = dict(seed=seed, dtype='float32', algo=dict(name=algo, net=dict(name='rnn', hidden=8), next_n=1, **settings))
    (d / 'run.yaml').write_text(yaml.safe_dump(dict(
        commands=[dict(command='x', commit='abc1234')], config=cfg, cost=dict(flops_per_update=flops_per_byte),
        data=dict(name='tiny', start=0, sha256='0' * 64))))
    lines = [dict(kind='interval', bytes=b, area_bits=bpb * b, bpb=bpb, flops=flops_per_byte * b)
             for b in range(every, nbytes + 1, every)]
    (d / 'log.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in lines + [dict(lines[-1], kind='final', status='done')]))


def test_budget_averages_seeds_and_keeps_the_best_configuration(tmp_path):
    fake(tmp_path, 'a0', 3.0, 100, seed=0, lr=1)                           # one configuration, two seeds: 3.2 on average
    fake(tmp_path, 'a1', 3.4, 100, seed=1, lr=1)
    fake(tmp_path, 'b', 3.1, 100, lr=2)                                    # another at the same budget: better than that
    fake(tmp_path, 'c', 3.5, 1000, lr=1, rank=2)                           # more compute and worse: a dot, not on the line
    fake(tmp_path, 'd', 2.5, 10000, lr=1, rank=4)
    fake(tmp_path, 'short', 1.0, 100, nbytes=1000, lr=3)                   # never reached 2000 bytes
    fake(tmp_path, 'late', 1.0, 100, every=3000, lr=4)                     # had not logged by 2000 bytes
    s = bench.budget(bench.load(str(tmp_path)), 2000)['uoro/rnn']
    assert s['line'] == [(100, pytest.approx(3.1)), (10000, pytest.approx(2.5))]
    assert sorted(y for _, y in s['dots']) == pytest.approx([2.5, 3.0, 3.1, 3.4, 3.5])
    assert bench.budget(bench.load(str(tmp_path)), 1000)['uoro/rnn']['line'][0] == (100, pytest.approx(1.0))


def test_one_step_bptt_is_its_own_series_and_series_do_not_mix(tmp_path):
    fake(tmp_path, 'one', 3.0, 10, algo='bptt', T=1)
    fake(tmp_path, 'long', 2.0, 100, algo='bptt', T=8)
    fake(tmp_path, 'uoro', 1.0, 1)
    s = bench.budget(bench.load(str(tmp_path)), 3000)
    assert {k: v['line'] for k, v in s.items()} == {'bptt/rnn': [(100, 2.0)], 'onestep/rnn': [(10, 3.0)], 'uoro/rnn': [(1, 1.0)]}


def test_budget_figure_is_remade_from_whatever_folders_there_are(tmp_path, capsys):
    """One command over the folders gives the figure and its numbers; a new run in a second folder, or a longer one,
    is in the next figure, with a panel for each data size reached."""
    fake(tmp_path / 'mine', 'a', 3.0, 100, nbytes=2000)
    out = str(tmp_path / 'fig.png')
    args = argparse.Namespace(at_bytes=None, at_flops=None, plot='budget', out=out, data=None, algo=None, status=None, min_bytes=0)
    bench.report(bench.load(str(tmp_path / 'mine')), args)
    first = capsys.readouterr().out
    assert os.path.getsize(out) > 0 and 'budget at bytes = 1000; 1 of 1 runs' in first and 'bytes = 10000' not in first
    fake(tmp_path / 'theirs', 'b', 2.0, 100, nbytes=20000, lr=2)
    bench.report(bench.load(str(tmp_path / 'mine')) + bench.load(str(tmp_path / 'theirs')), args)
    second = capsys.readouterr().out
    assert 'budget at bytes = 1000; 2 of 2 runs' in second and 'budget at bytes = 10000; 1 of 2 runs' in second
    assert second.count('uoro/rnn') == 2 and '2.0000' in second            # the better run is the line in both panels


def test_budget_figure_from_real_runs(datadir, tmp_path, capsys):
    run(datadir, tmp_path / 'r', 'tiny', 'seed=0')
    run(datadir, tmp_path / 'r', 'tiny', 'seed=1')
    runs = bench.load(str(tmp_path / 'r'))
    n = runs[0]['lines'][0]['bytes']                                       # the first log line (updates are 16 bytes)
    report(tmp_path / 'r', plot='budget', at_bytes=n, out=str(tmp_path / 'fig.png'))
    out = capsys.readouterr().out
    s = bench.budget(runs, n)['window_backprop/gpt']
    assert len(s['dots']) == 2 and len(s['line']) == 1                     # two seeds, one configuration
    assert s['line'][0][1] == pytest.approx(sum(r['lines'][0]['bpb'] for r in runs) / 2)
    assert s['line'][0][0] == pytest.approx(runs[0]['cost']['flops_per_update'] / 16)
    assert '2 of 2 runs reached it' in out and os.path.getsize(tmp_path / 'fig.png') > 0
