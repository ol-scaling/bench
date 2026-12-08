"""Tests 3, 8, 9: the loop scores honestly, resumes exactly, and every run can be reproduced from its own files.

3  The area train.py logs equals the sum of code lengths recomputed independently (the same algorithm driven by the
   test's own loop), and every log line is consistent with the summary.
8  Stopping and resuming (on purpose or by a signal) gives exactly the log of a run that never stopped.
9  The same command gives the same log; re-running cmd.txt reproduces the run; a tree with no commit or uncommitted
   changes refuses to start; a stopped run still shows in bench.py.
"""
import glob, json, os, shlex, shutil, signal, subprocess, sys, time
import numpy as np
import pytest
import torch
import bench, metrics, train
from conftest import build, run_stream


def args(datadir, out, end, *extra):
    return ['--data.name=tiny', f'--data.root={datadir}', f'--data.end={end}', f'--run.out={out}',
            '--run.allow_dirty=True', '--run.dtype=float64', '--run.log_every=1000', '--run.ckpt_every=2000', *extra]


SMALL = {
    'backprop': ['--model.n_embd=16', '--model.context=16', '--algo.next_n=16'],
    'bptt': ['--model.arch=rnn', '--model.n=8', '--model.cell=tanh', '--algo.name=bptt', '--algo.next_n=4', '--algo.T=8'],
    'rtrl': ['--model.arch=rnn', '--model.n=4', '--model.cell=tanh', '--algo.name=rtrl', '--algo.next_n=2'],
}


def lines(d, kind=None):
    with open(os.path.join(d, 'log.jsonl')) as f:
        out = [json.loads(l) for l in f]
    for l in out:
        l.pop('wall')
    return [l for l in out if kind is None or l['kind'] == kind]


def summary(d):
    with open(os.path.join(d, 'summary.json')) as f:
        return json.load(f)


@pytest.mark.parametrize('algo', list(SMALL))
def test_area_is_recomputed_independently(datadir, tmp_path, algo):
    d = train.main(args(datadir, tmp_path / 'runs', 3000, *SMALL[algo]))
    with open(os.path.join(d, 'config.json')) as f:
        cfg = json.load(f)
    from data import Stream
    s = Stream('tiny', root=datadir, end=3000)
    stream = torch.from_numpy(np.array(s.bytes[:3000], dtype=np.int64))
    _, a = build(cfg, seed=cfg['run']['seed'])
    logits, y = run_stream(a, stream)
    area = metrics.bits(logits, y)
    final = lines(d)[-1]
    assert final['kind'] == 'final' and final['bytes'] == len(y)
    assert abs(final['area_bits'] - area) < 1e-6
    assert summary(d)['status'] == 'done' and summary(d)['area_bits'] == final['area_bits']
    for l in lines(d):
        assert abs(l['bpb'] - l['area_bits'] / l['bytes']) < 1e-12


@pytest.mark.parametrize('algo', list(SMALL))
def test_resume_equals_running_straight_through(datadir, tmp_path, algo):
    straight = train.main(args(datadir, tmp_path / 'a', 6000, *SMALL[algo]))
    first = train.main(args(datadir, tmp_path / 'b', 4001, *SMALL[algo]))
    resumed = train.main([f'--run.resume={first}', '--data.end=6000'])
    assert resumed == first
    assert lines(resumed, 'interval') == lines(straight, 'interval')
    assert lines(resumed)[-1] == lines(straight)[-1]
    with open(os.path.join(first, 'cmd.txt')) as f:
        assert len(f.read().splitlines()) == 2                             # the start and the resume are both recorded


def test_signal_stops_cleanly_and_resume_finishes_exactly(datadir, tmp_path):
    a = args(datadir, tmp_path / 'sig', 60000, *SMALL['bptt'])
    straight = train.main(args(datadir, tmp_path / 'ref', 60000, *SMALL['bptt']))
    p = subprocess.Popen([sys.executable, 'train.py', *a], stdout=subprocess.PIPE, text=True)
    deadline = time.time() + 120
    while not glob.glob(str(tmp_path / 'sig' / '*' / 'summary.json')):   # wait until it has logged once
        assert time.time() < deadline and p.poll() is None
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    d = p.communicate(timeout=60)[0].strip().splitlines()[-1]
    assert summary(d)['status'] == 'preempted'
    assert 0 < summary(d)['bytes'] < 60000 - 1
    runs = bench.load(str(tmp_path / 'sig'))                               # a stopped run still shows in the benchmark
    assert [r['status'] for r in runs] == ['preempted']
    assert bench.at(runs[0]['lines'], 'bytes', 1000) is not None
    train.main([f'--run.resume={d}'])
    assert summary(d)['status'] == 'done'
    assert lines(d, 'interval') == lines(straight, 'interval')
    assert lines(d)[-1] == lines(straight)[-1]


def test_same_command_same_log_and_cmd_txt_reproduces(datadir, tmp_path):
    a = args(datadir, tmp_path / 'r', 4000, *SMALL['backprop'])
    d1, d2 = train.main(a), train.main(a)
    assert lines(d1) == lines(d2)
    with open(os.path.join(d1, 'cmd.txt')) as f:
        cmd = shlex.split(f.read().splitlines()[0])
    assert cmd[:2] == ['python', 'train.py']
    out = subprocess.run([sys.executable, *cmd[1:]], capture_output=True, text=True, check=True).stdout.strip()
    assert lines(out) == lines(d1)
    with open(os.path.join(d1, 'config.json')) as f:
        assert json.load(f)['data']['end'] == 4000


def test_starts_only_from_a_clean_commit(datadir, tmp_path):
    """In a scratch copy of the code: no commit -> refused; clean commit -> runs, and git.txt names the commit;
    an uncommitted change -> refused, unless allowed, in which case the diff is saved."""
    repo = tmp_path / 'repo'
    shutil.copytree(os.getcwd(), repo, ignore=shutil.ignore_patterns('data', 'runs', '.venv', '.git', '__pycache__', '*.pyc'))
    git = lambda *a: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=repo, check=True,
                                    capture_output=True)
    a = [x for x in args(datadir, tmp_path / 'runs', 1000, *SMALL['backprop']) if not x.startswith('--run.allow_dirty')]
    run = lambda *extra: subprocess.run([sys.executable, 'train.py', *a, *extra], cwd=repo, capture_output=True, text=True)
    git('init', '-q')
    assert run().returncode != 0                                           # no commit
    git('add', '-A')
    git('commit', '-qm', 'x')
    ok = run()
    assert ok.returncode == 0, ok.stderr
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
    with open(os.path.join(ok.stdout.strip(), 'git.txt')) as f:
        assert f.read().startswith(f'commit {head}\nuncommitted 0')
    (repo / 'model.py').write_text((repo / 'model.py').read_text() + '\n# a change\n')
    assert run().returncode != 0                                           # uncommitted change
    allowed = run('--run.allow_dirty=True')
    assert allowed.returncode == 0
    with open(os.path.join(allowed.stdout.strip(), 'git.diff')) as f:
        assert '# a change' in f.read()
