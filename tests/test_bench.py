"""Test 12: the benchmark compares like with like, and shows what makes runs differ.

Runs on two streams are ranked apart and neither ranking holds the other's runs; a row shows exactly the settings in
which its run differs from the others shown.
"""
import argparse, os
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
