"""Tests 3, 8, 9: the loop scores honestly, resumes exactly, and every run can be reproduced from its own files.

3  The area train.py logs equals the sum of code lengths recomputed independently (the same algorithm driven by the
   test's own loop), and every log line is consistent.
8  Stopping and resuming (on purpose or by a signal) gives exactly the log of a run that never stopped.
9  The same command gives the same log; re-running the first command in run.yaml, or starting from run.yaml itself,
   reproduces the run; a tree with no commit or uncommitted changes refuses to start; a stopped run still shows in
   bench.py, and one killed without a final line shows as stale.
"""
import glob, json, os, shlex, shutil, signal, subprocess, sys, time
import numpy as np
import pytest
import torch
import yaml
import bench, metrics, settings, train
from conftest import build, run_stream
from data import Stream


def args(datadir, out, end, *extra):
    return [f"data={os.path.join(datadir, 'tiny')}", f'end={end}', f'out={out}', '--allow_dirty',
            'dtype=float64', 'log_every=1000', 'ckpt_every=2000', *extra]


SMALL = {  # the templates, made small
    'window_backprop': ['--config', 'config/window_backprop_gpt_tiny.yaml', 'algo.net.n_embd=16',
                        'algo.net.context=16', 'algo.next_n=16'],
    'bptt': ['--config', 'config/bptt_rnn256.yaml', 'algo.net.hidden=8', 'algo.next_n=4', 'algo.T=8'],
    'rtrl': ['--config', 'config/rtrl_rnn32.yaml', 'algo.net.hidden=4', 'algo.next_n=2'],
    'uoro': ['--config', 'config/uoro_rnn256.yaml', 'algo.net.hidden=4', 'algo.next_n=2'],
    'eprop': ['--config', 'config/eprop_diag_rnn1024.yaml', 'algo.net.hidden=8', 'algo.next_n=2'],
    'snap2': ['--config', 'config/snap2_sparse_rnn1024.yaml', 'algo.net.hidden=8', 'algo.net.fan_in=3'],
    'onestep': ['--config', 'config/onestep_rnn256.yaml', 'algo.net.hidden=8'],
    'passes': ['--config', 'config/bptt_rnn256.yaml', 'algo.net.hidden=8', 'algo.net.passes=2', 'algo.next_n=4', 'algo.T=8'],
}


def lines(d, kind=None):
    with open(os.path.join(d, 'log.jsonl')) as f:
        out = [json.loads(l) for l in f]
    for l in out:                                                          # timings differ from run to run
        l.pop('wall')
        l.pop('time')
    return [l for l in out if kind is None or l['kind'] == kind]


def run_yaml(d):
    with open(os.path.join(d, 'run.yaml')) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize('algo', list(SMALL))
def test_area_is_recomputed_independently(datadir, tmp_path, algo):
    d = train.main(args(datadir, tmp_path / 'runs', 3000, *SMALL[algo]))
    a, _ = settings.parse(['--config', os.path.join(d, 'run.yaml')])
    s = Stream(os.path.join(datadir, 'tiny'), end=3000)
    stream = torch.from_numpy(np.fromfile(s.path, dtype=np.uint8)[:3000].astype(np.int64))
    _, algo_ = build(a, seed=a.seed)
    logits, y = run_stream(algo_, stream)
    area = metrics.bits(logits, y)
    final = lines(d)[-1]
    assert final['kind'] == 'final' and final['status'] == 'done' and final['bytes'] == len(y)
    assert abs(final['area_bits'] - area) < 1e-6
    for l in lines(d):
        assert abs(l['bpb'] - l['area_bits'] / l['bytes']) < 1e-12


@pytest.mark.parametrize('algo', list(SMALL))
def test_resume_equals_running_straight_through(datadir, tmp_path, algo):
    straight = train.main(args(datadir, tmp_path / 'a', 6000, *SMALL[algo]))
    first = train.main(args(datadir, tmp_path / 'b', 4001, *SMALL[algo]))
    resumed = train.main(['--resume', first, 'end=6000', '--allow_dirty'])
    assert resumed == first
    assert lines(resumed, 'interval') == lines(straight, 'interval')
    assert lines(resumed)[-1] == lines(straight)[-1]
    run = run_yaml(first)
    assert len(run['commands']) == 2                                       # the start and the resume are both recorded
    assert run['config']['end'] == 6000 and run['data']['end'] == 6000      # and the settings show the new end


def test_resume_on_other_data_is_refused(datadir, tmp_path):
    """The file is named by path only; a resume checks that it is still the file the run started on."""
    d = train.main(args(datadir, tmp_path / 'r', 2000, *SMALL['window_backprop']))
    with open(os.path.join(datadir, 'tiny'), 'r+b') as f:
        f.write(b'changed')
    with pytest.raises(SystemExit, match='not the data the run started on'):
        train.main(['--resume', d, 'end=3000', '--allow_dirty'])
    assert len(run_yaml(d)['commands']) == 1                               # and nothing was recorded


def test_signal_stops_cleanly_and_resume_finishes_exactly(datadir, tmp_path):
    a = args(datadir, tmp_path / 'sig', 60000, *SMALL['bptt'])
    straight = train.main(args(datadir, tmp_path / 'ref', 60000, *SMALL['bptt']))
    p = subprocess.Popen([sys.executable, 'train.py', *a], stdout=subprocess.PIPE, text=True)
    deadline = time.time() + 120
    while not glob.glob(str(tmp_path / 'sig' / '*' / 'log.jsonl')):       # wait until it has logged once
        assert time.time() < deadline and p.poll() is None
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    d = p.communicate(timeout=60)[0].strip().splitlines()[-1]
    final = lines(d)[-1]
    assert final['status'] == 'preempted'
    assert 0 < final['bytes'] < 60000 - 1
    runs = bench.load(str(tmp_path / 'sig'))                               # a stopped run still shows in the benchmark
    assert [r['status'] for r in runs] == ['preempted']
    assert bench.at(runs[0]['lines'], 'bytes', 1000) is not None
    train.main(['--resume', d, '--allow_dirty'])
    assert lines(d)[-1]['status'] == 'done'
    assert lines(d, 'interval') == lines(straight, 'interval')
    assert lines(d)[-1] == lines(straight)[-1]


def test_same_command_same_log_and_run_yaml_reproduces(datadir, tmp_path):
    a = args(datadir, tmp_path / 'r', 4000, *SMALL['window_backprop'])
    d1, d2 = train.main(a), train.main(a)
    assert lines(d1) == lines(d2)
    cmd = shlex.split(run_yaml(d1)['commands'][0]['command'])
    assert cmd[:2] == ['python', 'train.py']
    out = subprocess.run([sys.executable, *cmd[1:]], capture_output=True, text=True, check=True).stdout.strip()
    assert lines(out) == lines(d1)
    again = train.main(['--config', os.path.join(d1, 'run.yaml'), '--allow_dirty'])   # its settings alone
    assert lines(again) == lines(d1)
    assert run_yaml(again)['config'] == run_yaml(d1)['config']


def test_starts_only_from_a_clean_commit(datadir, tmp_path):
    """In a scratch copy of the code: no commit -> refused; clean commit -> runs, and run.yaml names the commit;
    an uncommitted change -> refused, unless allowed, in which case the diff is saved, new files included, and applied to
    the commit it gives back the code that ran. A resume on other code than the
    run started with is refused the same way, and recorded with its own diff when allowed."""
    repo = tmp_path / 'repo'
    skip = shutil.ignore_patterns('data', 'runs', '.venv', '.git', '__pycache__', '*.pyc')
    shutil.copytree(os.getcwd(), repo, ignore=skip)
    git = lambda *a: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=repo, check=True,
                                    capture_output=True)
    a = [x for x in args(datadir, tmp_path / 'runs', 1000, *SMALL['window_backprop']) if x != '--allow_dirty']
    run = lambda *extra: subprocess.run([sys.executable, 'train.py', *a, *extra], cwd=repo, capture_output=True,
                                        text=True)
    git('init', '-q')
    assert run().returncode != 0                                           # no commit
    git('add', '-A')
    git('commit', '-qm', 'x')
    ok = run()
    assert ok.returncode == 0, ok.stderr
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
    d = ok.stdout.strip()
    first = run_yaml(d)['commands'][0]
    assert (first['commit'], first['uncommitted']) == (head, [])
    (repo / 'data.py').write_text((repo / 'data.py').read_text() + '\n# a change\n')
    (repo / 'models' / 'new_net.py').write_text('# a new file\n')            # untracked
    assert run().returncode != 0                                           # uncommitted change
    allowed = run('--allow_dirty')
    assert allowed.returncode == 0
    clone = tmp_path / 'clone'
    subprocess.run(['git', 'clone', '-q', str(repo), str(clone)], check=True)
    subprocess.run(['git', 'apply', os.path.join(allowed.stdout.strip(), 'git.diff')], cwd=clone, check=True)
    for f in ('data.py', 'models/new_net.py'):
        assert (clone / f).read_text() == (repo / f).read_text(), f
    resume = lambda *extra: subprocess.run([sys.executable, 'train.py', '--resume', d, 'end=1500', *extra], cwd=repo,
                                           capture_output=True, text=True)
    assert resume().returncode != 0                                        # resume on changed code
    assert resume('--allow_dirty').returncode == 0
    second = run_yaml(d)['commands'][1]
    assert second['uncommitted'] == [' M data.py', '?? models/new_net.py'] and os.path.exists(os.path.join(d, 'git-1.diff'))


def test_checkpoints_also_follow_the_clock(datadir, tmp_path, monkeypatch):
    saves = []
    save = torch.save
    monkeypatch.setattr(torch, 'save', lambda *a, **kw: (saves.append(1), save(*a, **kw)))
    a = args(datadir, tmp_path / 'r', 1001, *SMALL['window_backprop'])
    train.main(a + ['ckpt_every=1e12', 'ckpt_minutes=0'])       # by bytes never; by the clock every update
    assert len(saves) == 1000 // 16 + 1                                    # each update, and once at the end


def test_a_run_killed_without_a_final_line_shows_as_stale(datadir, tmp_path):
    d = train.main(args(datadir, tmp_path / 'r', 3000, *SMALL['window_backprop']))
    with open(os.path.join(d, 'log.jsonl')) as f:
        kept = [l for l in f if json.loads(l)['kind'] == 'interval']
    with open(os.path.join(d, 'log.jsonl'), 'w') as f:                    # as if killed before the final line
        f.writelines(kept)
    assert bench.load(str(tmp_path / 'r'))[0]['status'] == 'running'
    old = time.time() - 2 * 60 * 30 - 1                                    # two default checkpoint intervals ago
    for f in glob.glob(os.path.join(d, '*')):
        os.utime(f, (old, old))
    assert bench.load(str(tmp_path / 'r'))[0]['status'] == 'stale'


def test_no_checkpoints_when_asked(datadir, tmp_path):
    """--ckpt_every 0: no ckpt.pt, not even at the end, and the run still ends with its final line."""
    d = train.main(args(datadir, tmp_path / 'r', 3000, *SMALL['bptt'], 'ckpt_every=0', 'ckpt_minutes=0'))
    assert not os.path.exists(os.path.join(d, 'ckpt.pt'))
    assert lines(d)[-1]['status'] == 'done'


def test_a_run_above_the_divergence_bound_stops_as_diverged(datadir, tmp_path):
    """With a bound no model gets under, the run stops at the first logged window past --diverged_after, as diverged."""
    d = train.main(args(datadir, tmp_path / 'r', 5000, *SMALL['bptt'], 'log_every=500', 'ckpt_every=0',
                        'diverged_bpb=0.01', 'diverged_after=2000'))
    log = lines(d)
    assert log[-1]['status'] == 'diverged' and 2000 <= log[-1]['bytes'] < 3000
    assert all(l['bpb_window'] > 0.01 for l in log[:-1]) and len(log) == 5    # 500 .. 2000, then the final line


def test_divergence_needs_the_asked_number_of_bad_windows_in_a_row(datadir, tmp_path):
    """With --diverged_windows 3 the same run lasts two more logged windows before it stops as diverged."""
    d = train.main(args(datadir, tmp_path / 'r', 5000, *SMALL['bptt'], 'log_every=500', 'ckpt_every=0',
                        'diverged_bpb=0.01', 'diverged_after=2000', 'diverged_windows=3'))
    log = lines(d)
    assert log[-1]['status'] == 'diverged' and 3000 <= log[-1]['bytes'] < 4000
    assert len(log) == 7                                                      # 500 .. 3000, then the final line


def test_log_lines_say_where_the_time_went(datadir, tmp_path):
    """Every line splits the wall time since the line before into phases that add up to it; on CPU, gpu and gpu_busy
    are None."""
    d = train.main(args(datadir, tmp_path / 'r', 4000, *SMALL['bptt']))
    with open(os.path.join(d, 'log.jsonl')) as f:
        log = [json.loads(l) for l in f]
    walls = [0.0] + [l['wall'] for l in log]
    for l, before in zip(log, walls):
        assert l['time']['gpu'] is None and l['time']['gpu_busy'] is None
        t = l['time']['host']
        assert {'data', 'predict', 'score', 'learn', 'optimizer'} <= set(t) and min(t.values()) >= 0
        assert abs(sum(t.values()) - (l['wall'] - before)) < 0.01 + 0.05 * (l['wall'] - before)


def test_phases_are_timed_exclusively(monkeypatch):
    clock = iter(range(100))
    monkeypatch.setattr(metrics.timer.time, 'perf_counter', lambda: float(next(clock)))
    t = metrics.Timer.active = metrics.Timer('cpu')                         # clock reads 0
    try:
        with metrics.phase('learn'):                                       # 1
            with metrics.phase('optimizer'):                               # 2 .. 3
                pass
        with metrics.phase('data'):                                        # 5 .. 6  (4 is the exit of learn)
            pass
        assert t.line() == dict(host=dict(learn=2.0, optimizer=1.0, data=1.0, other=3.0), gpu=None, gpu_busy=None)
    finally:
        metrics.Timer.active = None


class FakeEvent:
    """A CUDA event on a scripted GPU clock: the GPU reaches the i-th recorded event at GPU_TIMES[i] seconds."""
    times, ready, made = None, True, 0

    def record(self, stream):
        self.t = next(FakeEvent.times)

    def query(self):
        return FakeEvent.ready

    def synchronize(self):
        FakeEvent.ready = True

    def elapsed_time(self, end):
        return 1e3 * (end.t - self.t)

    def __init__(self, enable_timing):
        FakeEvent.made += 1


def test_gpu_time_goes_to_the_phase_that_queued_it(monkeypatch):
    """The GPU's time between two phase boundaries goes to the phase between them, whatever the host's clock says;
    unfinished events are left for later, and the log line waits for them; events are reused."""
    clock = iter(range(100))
    monkeypatch.setattr(metrics.timer.time, 'perf_counter', lambda: float(next(clock)))
    # GPU reaches: start 0, enter learn 0, enter optimizer 1, exit optimizer 6, exit learn 7, line 8 (host: 0..5)
    FakeEvent.times, FakeEvent.ready, FakeEvent.made = iter([0.0, 0.0, 1.0, 6.0, 7.0, 8.0, 8.5, 9.0, 9.5]), False, 0
    monkeypatch.setattr(metrics.timer.torch.cuda, 'Event', FakeEvent)
    monkeypatch.setattr(metrics.timer.torch.cuda, 'current_stream', lambda device: None)
    monkeypatch.setattr(metrics.timer.torch.cuda, 'utilization', lambda device: 97)
    t = metrics.Timer.active = metrics.Timer('cuda')
    try:
        with metrics.phase('learn'):
            with metrics.phase('optimizer'):
                pass
        t.sample()                                                         # nothing finished yet: nothing read, no wait
        assert not t.gpu_secs and len(t.events) == 4
        out = t.line()
        assert out['gpu'] == dict(other=1.0, learn=2.0, optimizer=5.0) and out['gpu_busy'] == 0.97
        assert out['host'] == dict(learn=2.0, optimizer=1.0, other=4.0)       # sample() read the clock twice
        with metrics.phase('data'):
            pass
        assert t.line()['gpu'] == dict(other=1.0, data=0.5) and FakeEvent.made <= 6   # the interval goes on from 8
    finally:
        metrics.Timer.active = None
    with metrics.phase('anything'):                                        # no loop: nothing is timed, nothing fails
        pass


# ---------------------------------------------------------------- the wandb mirror

class FakeWandb:
    """Stands in for the wandb module: records what a run sends."""

    def __init__(self):
        self.inits, self.metrics, self.logged, self.summary, self.finished = [], [], [], {}, []

    def init(self, **kw):
        self.inits.append(kw)
        return self

    def define_metric(self, *a, **kw):
        self.metrics.append((a, kw))

    def log(self, d, step):
        assert step == d['bytes']                                          # so that wandb drops what a resume repeats
        self.logged.append(d)

    def finish(self, exit_code=0):
        self.finished.append(exit_code)


def test_wandb_mirrors_the_log_and_changes_nothing(datadir, tmp_path, monkeypatch):
    """With wandb=<project>, every line of log.jsonl is also sent to wandb (bytes as the x axis, the settings as the
    config, the run folder's name as the run's), and log.jsonl is that of the same run without it. A resume continues
    the same wandb run."""
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, 'wandb', fake)
    plain = train.main(args(datadir, tmp_path / 'a', 3000, *SMALL['bptt']))
    assert fake.inits == []                                                # off unless asked for
    d = train.main(args(datadir, tmp_path / 'b', 3000, *SMALL['bptt'], 'wandb=proj'))
    assert lines(d) == lines(plain)
    init = fake.inits[0]
    assert (init['project'], init['id'], init['name'], init['dir']) == ('proj', *[os.path.basename(d)] * 2, os.path.abspath(d))
    assert init['config']['algo']['T'] == 8 and init['config']['cost']['params'] > 0 and init['resume'] == 'allow'
    assert fake.metrics == [(('*',), dict(step_metric='bytes'))]
    with open(os.path.join(d, 'log.jsonl')) as f:
        written = [json.loads(l) for l in f]
    assert fake.logged == [{k: v for k, v in l.items() if k not in ('kind', 'status')} for l in written]
    assert 'learn' in fake.logged[0]['time']['host']                       # the time breakdown goes too, nested
    assert fake.summary == dict(status='done') and fake.finished == [0]
    train.main(['--resume', d, 'end=4000', '--allow_dirty'])
    assert len(fake.inits) == 2 and fake.inits[1]['id'] == init['id'] and fake.finished == [0, 0]


def test_wandb_offline_writes_into_the_run_folder(datadir, tmp_path, monkeypatch):
    """The real wandb, offline: its files land in the run folder, and the run is the same."""
    monkeypatch.setenv('WANDB_MODE', 'offline')
    monkeypatch.setenv('WANDB_SILENT', 'true')
    d = train.main(args(datadir, tmp_path / 'r', 2000, *SMALL['bptt'], 'wandb=proj'))
    assert glob.glob(os.path.join(d, 'wandb', 'offline-run-*', 'run-*.wandb'))
    assert lines(d)[-1]['status'] == 'done'
    assert bench.load(str(tmp_path / 'r'))[0]['status'] == 'done'           # bench reads the folder as before
