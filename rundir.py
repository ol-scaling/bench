"""A run folder, runs/<run id>/: creating or resuming it, recording the code that ran, and, while the run goes, its log
and checkpoint.

    run.yaml      every command that ran it, each with its commit and uncommitted changes; settings; costs; data; env
    git*.diff     the uncommitted changes of the start (git.diff) and of resume i (git-i.diff), when there were any
    log.jsonl     one line per interval, then a final line with the status: done, preempted, diverged or failed; each
                  line with where its wall time went (`time`: seconds per phase on the host and the GPU, gpu_busy; metrics.Timer)
    ckpt.pt       everything needed to resume exactly
"""
import datetime, math, os, platform, signal, socket, subprocess, sys, tempfile, time
from contextlib import contextmanager
from dataclasses import asdict
from typing import NamedTuple, Optional
import torch
import yaml
import metrics

REPO = os.path.dirname(os.path.abspath(__file__))


@contextmanager
def replacing(path):
    """Write a file whole or not at all: the block writes to the path this gives, which then takes the file's place."""
    yield path + '.tmp'
    os.replace(path + '.tmp', path)


def write(path, text):
    with replacing(path) as tmp, open(tmp, 'w') as f:
        f.write(text)


# ---------------------------------------------------------------- the code that ran

class Code(NamedTuple):
    """The code a command runs: its commit (None without one), the uncommitted changes as git status lists them, and
    their diff against the commit."""
    commit: Optional[str]
    changes: list
    diff: str

    @property
    def clean(self):
        return self.commit is not None and not self.changes


def git_state():
    """The Code of the repo as it is now. The diff holds every change git status lists, new untracked files included
    (staged into a throwaway index, so the real one is untouched): applied to the commit with `git apply`, it gives
    back the code that ran."""
    def git(*a, env=None):
        r = subprocess.run(['git', *a], cwd=REPO, capture_output=True, text=True, env=env)
        return r.stdout if r.returncode == 0 else None
    head = (git('rev-parse', 'HEAD') or '').strip() or None
    status = git('status', '--porcelain') or ''
    with tempfile.TemporaryDirectory() as t:
        env = dict(os.environ, GIT_INDEX_FILE=os.path.join(t, 'index'))
        if head:
            git('read-tree', head, env=env)
        git('add', '-A', env=env)
        diff = git('diff', '--cached', '--binary', *([head] if head else []), env=env)
    return Code(head, [l for l in status.splitlines() if l], diff or '')


# ---------------------------------------------------------------- the folder and its run.yaml

def new_folder(args, commit):
    """An empty folder for a new run, named <time>-<pid>-<commit>-<name>."""
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    rid = f"{stamp}-{os.getpid()}-{commit[:7] if commit else 'nocommit'}-{args.name or args.algo['name']}"
    d, i = os.path.join(args.out, rid), 1
    while os.path.exists(d):                                               # two runs started in the same second
        i += 1
        d = os.path.join(args.out, f'{rid}-{i}')
    os.makedirs(d)
    return d


def environment(device):
    return dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                host=socket.gethostname(), platform=platform.platform(),
                gpu=torch.cuda.get_device_name() if device.startswith('cuda') else None)


def open_folder(args, launch, command, cost, stream):
    """The run's folder, with this command recorded in its run.yaml: a new folder, or on --resume the run's own.

    A new run wants a clean commit, and a resume the commit the run started on, clean. --allow_dirty overrides both;
    the uncommitted changes are then saved beside run.yaml. A resume on other data is refused whatever the flags."""
    code = git_state()
    if launch.resume:
        d = launch.resume
        with open(os.path.join(d, 'run.yaml')) as f:
            run = yaml.safe_load(f)
        start = run['commands'][0]['commit']
        if not (code.clean and code.commit == start) and not launch.allow_dirty:
            sys.exit(f'refusing to resume: the code is not commit {start} with a clean tree '
                     '(check it out, or pass --allow_dirty)')
        if stream.sha256 != run['data']['sha256']:                         # no flag overrides this: it is another run
            sys.exit(f"refusing to resume: {stream.path} is not the data the run started on "
                     f"(sha256 {run['data']['sha256']})")
    else:
        if not code.clean and not launch.allow_dirty:
            sys.exit('refusing to start: no commit or uncommitted changes (commit first, or pass --allow_dirty)')
        d = new_folder(args, code.commit)
        run = dict(commands=[])
    i = len(run['commands'])                                               # 0: the start; i: resume i
    if not code.clean:
        write(os.path.join(d, 'git.diff' if i == 0 else f'git-{i}.diff'), code.diff)
    run['commands'].append(dict(command=command, commit=code.commit, uncommitted=code.changes))
    run.update(config=asdict(args), cost=cost,                             # a resume may have moved the end
               data=dict(name=stream.name, sha256=stream.sha256, start=stream.start, end=stream.end))
    run.setdefault('env', environment(args.device))
    write(os.path.join(d, 'run.yaml'), yaml.safe_dump(run, sort_keys=False, width=1 << 20))
    return d


# ---------------------------------------------------------------- a run as it goes

class Run:
    """One run while it goes: its folder, where it is in the stream, its running totals, and when to log and checkpoint.

    Opening a run creates its folder (or, on --resume, reopens it and restores the algorithm, totals and position from
    the checkpoint, dropping log lines written after it). SIGTERM and SIGINT set `stopped`, so the loop ends after the
    current update and the run is checkpointed as preempted. diverged_windows logged windows in a row above
    diverged_bpb (or one that is NaN) set it too, and the run ends as diverged.

    The loop runs inside `with Run(...) as run:`; leaving the block writes the final line, with the run's status."""

    def __init__(self, args, launch, algo, stream, command):
        cost = algo.cost()
        self.dir = open_folder(args, launch, command, cost, stream)
        self.args, self.algo = args, algo
        self.logger = metrics.Logger(self.dir, wandb_project=args.wandb, config=dict(asdict(args), cost=cost))
        self.ckpt_path = os.path.join(self.dir, 'ckpt.pt')
        self.meter = metrics.Meter(cost['flops_per_update'])
        self.pos, self.wall0 = stream.start, 0.0                           # wall time of earlier sessions of this run
        if launch.resume:
            self.restore()
        self.t0 = self.last_ck = time.time()
        self.timer = metrics.Timer.active = metrics.Timer(args.device)
        self.next_log = self.after(args.log_every)
        self.next_ck = self.after(args.ckpt_every) if args.ckpt_every else None
        self.stopped = self.diverged = False
        self.bad_windows = 0
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self.stop)

    def stop(self, *_):
        self.stopped = True

    def after(self, every):
        """The next multiple of `every` bytes past the bytes scored so far."""
        return (self.meter.bytes // every + 1) * every

    def wall(self):
        return self.wall0 + time.time() - self.t0

    def score(self, n, bits):
        """n bytes predicted, at a code length of `bits` in all."""
        self.meter.add(n, bits)

    def advance(self, n):
        """After the algorithm has learned from the n bytes: move on, and log or checkpoint if one is due."""
        self.pos += n
        self.timer.sample()
        if self.meter.bytes >= self.next_log:
            window = self.log('interval')['bpb_window']
            self.next_log = self.after(self.args.log_every)
            if self.diverging(window):
                self.stopped = self.diverged = True
        if self.args.ckpt_every and (self.meter.bytes >= self.next_ck
                                     or time.time() - self.last_ck >= 60 * self.args.ckpt_minutes):
            self.checkpoint()
            self.next_ck = self.after(self.args.ckpt_every)

    def diverging(self, window):
        """Whether the run has diverged, given the bits per byte of the window just logged: it is NaN, or it is the
        diverged_windows-th in a row above diverged_bpb (which applies from diverged_after bytes on)."""
        a = self.args
        over = bool(a.diverged_bpb) and self.meter.bytes >= a.diverged_after and window > a.diverged_bpb
        self.bad_windows = self.bad_windows + 1 if over else 0
        return math.isnan(window) or self.bad_windows >= a.diverged_windows

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        """The end of the run: a last checkpoint, then the final line with its status. An exception in the loop makes
        the status failed, and goes on up."""
        if error is not None:
            self.log('final', status='failed', error=repr(error))
        else:
            if self.args.ckpt_every:
                self.checkpoint()                                          # before the final line, which resets the window
            status = 'diverged' if self.diverged else 'preempted' if self.stopped else 'done'
            self.log('final', status=status)
        metrics.Timer.active = None

    def log(self, kind, **extra):
        with metrics.phase('log'):
            line = self.meter.line(self.wall())                            # waits for the GPU to finish what is queued
            line = dict(kind=kind, **line, **extra, time=self.timer.line())
            self.logger.write(line)
        return line

    def checkpoint(self):
        with metrics.phase('checkpoint'):
            self.last_ck = time.time()
            with replacing(self.ckpt_path) as tmp:
                torch.save(dict(algo=self.algo.state_dict(), meter=self.meter.state_dict(), pos=self.pos,
                                wall=self.wall(), rng=torch.get_rng_state()), tmp)

    def restore(self):
        ck = torch.load(self.ckpt_path, weights_only=False)
        self.algo.load_state_dict(ck['algo'])
        self.meter.load_state_dict(ck['meter'])
        self.pos, self.wall0 = ck['pos'], ck['wall']
        torch.set_rng_state(ck['rng'])
        self.logger.rewind(self.meter.bytes)                               # drop what was logged after the checkpoint
