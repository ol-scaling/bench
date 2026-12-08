"""The one loop: hand the stream to an algorithm, score every prediction before its target is learned from, log, checkpoint.

    python train.py [config/<file>.py ...] [--section.key=value ...]
    python train.py --run.resume=runs/<run id> [--data.end=...]          # continue a stopped run exactly

Settings: the defaults below; then each config file in order (a file replaces whole sections, e.g. `model = dict(...)`);
then --section.key=value flags, which set single keys. Every run writes runs/<run id>/ (see README.md for the files).
"""
import ast, copy, datetime, json, os, platform, shlex, signal, socket, subprocess, sys, time
import torch
import algos, data, metrics
import model as M
from prepare import sha256

DEFAULTS = dict(
    model=dict(arch='gpt', n_layer=2, n_head=2, n_embd=64, context=128),
    opt=dict(name='adamw', lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1, schedule='warmup_constant', warmup=100, clip=1.0),
    algo=dict(name='backprop', next_n=128),
    data=dict(name='enwik8', root='data', start=0, end=None),
    run=dict(seed=0, device='cpu', dtype='float32', log_every=100_000, ckpt_every=10_000_000, name=None, out='runs',
             allow_dirty=False, resume=None),
)
REPO = os.path.dirname(os.path.abspath(__file__))


def parse(argv):
    """Settings from config files and flags, applied in order."""
    resume = next((a.split('=', 1)[1] for a in argv if a.startswith('--run.resume=')), None)
    if resume:
        with open(os.path.join(resume, 'config.json')) as f:
            cfg = json.load(f)
    else:
        cfg = copy.deepcopy(DEFAULTS)
    for a in argv:
        if a.startswith('--'):
            key, val = a[2:].split('=', 1)
            section, k = key.split('.', 1)
            assert section in cfg, f'unknown section {section}'
            try:
                val = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                pass                                                       # a plain string
            cfg[section][k] = val
        else:
            ns = {}
            with open(a) as f:
                exec(f.read(), ns)
            for section in DEFAULTS:
                if section in ns:
                    cfg[section] = copy.deepcopy(ns[section])
    return cfg


def git_state():
    """(commit or None, list of uncommitted changes, diff against the commit)."""
    def git(*args):
        r = subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    head = git('rev-parse', 'HEAD')
    status = git('status', '--porcelain') or ''
    diff = git('diff', 'HEAD') if head else git('diff')
    return head, [l for l in status.splitlines() if l], diff or ''


def write(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def new_run(cfg, argv, stream):
    head, changes, diff = git_state()
    if (head is None or changes) and not cfg['run']['allow_dirty']:
        sys.exit('refusing to start: no commit or uncommitted changes (commit first, or pass --run.allow_dirty=True)')
    name = cfg['run']['name'] or f"{cfg['algo']['name']}-{cfg['model']['arch']}"
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    rid = f"{stamp}-{os.getpid()}-{head[:7] if head else 'nocommit'}-{name}"
    d, i = os.path.join(cfg['run']['out'], rid), 1
    while os.path.exists(d):                                               # two runs started in the same second
        i += 1
        d = os.path.join(cfg['run']['out'], f'{rid}-{i}')
    os.makedirs(d)
    write(os.path.join(d, 'cmd.txt'), shlex.join(['python', 'train.py', *argv]) + '\n')
    write(os.path.join(d, 'git.txt'), f"commit {head}\nuncommitted {len(changes)}\n" + ''.join(c + '\n' for c in changes))
    if changes or head is None:
        write(os.path.join(d, 'git.diff'), diff)
    write(os.path.join(d, 'config.json'), cfg)
    write(os.path.join(d, 'env.json'), dict(
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda, host=socket.gethostname(),
        gpu=torch.cuda.get_device_name() if cfg['run']['device'].startswith('cuda') else None, platform=platform.platform()))
    write(os.path.join(d, 'data.json'), dict(name=stream.meta['name'], sha256=stream.meta['sha256'],
                                             start=stream.start, end=stream.end))
    return d


def main(argv):
    cfg = parse(argv)
    r = cfg['run']
    stream = data.Stream(**cfg['data'])
    assert sha256(stream.path) == stream.meta['sha256'], 'data file does not match its recorded sha256'
    if r['resume']:
        d = r['resume']
        with open(os.path.join(d, 'cmd.txt'), 'a') as f:
            f.write(shlex.join(['python', 'train.py', *argv]) + '\n')
    else:
        d = new_run(cfg, argv, stream)

    dtype, dev = getattr(torch, r['dtype']), r['device']
    torch.set_default_dtype(dtype)                                         # initial weights are drawn in this precision
    torch.manual_seed(r['seed'])
    mdl = M.make(cfg['model']).to(dev)
    algo = algos.make(mdl, cfg)
    meter = metrics.Meter(algos.cost(cfg))
    pos, wall0 = stream.start, 0.0
    log_path, ckpt_path = os.path.join(d, 'log.jsonl'), os.path.join(d, 'ckpt.pt')
    if r['resume']:
        ck = torch.load(ckpt_path, weights_only=False)
        mdl.load_state_dict(ck['model'])
        algo.load_state_dict(ck['algo'])
        meter.load_state_dict(ck['meter'])
        pos, wall0 = ck['pos'], ck['wall']
        torch.set_rng_state(ck['rng'])
        with open(log_path) as f:                                          # drop what was logged after the checkpoint
            keep = [l for l in map(json.loads, f) if l['bytes'] <= meter.bytes and l['kind'] == 'interval']
        write(log_path, ''.join(json.dumps(l) + '\n' for l in keep))

    t0 = time.time()
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))

    def log(kind):
        line = dict(kind=kind, **meter.line(wall0 + time.time() - t0))
        with open(log_path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        return line

    def summary(status, line):
        write(os.path.join(d, 'summary.json'), dict(run=os.path.basename(d.rstrip('/')), status=status,
                                                    params=M.n_params(cfg['model']), **line))

    def checkpoint():
        torch.save(dict(model=mdl.state_dict(), algo=algo.state_dict(), meter=meter.state_dict(), pos=pos,
                        wall=wall0 + time.time() - t0, rng=torch.get_rng_state()), ckpt_path + '.tmp')
        os.replace(ckpt_path + '.tmp', ckpt_path)

    every, ck_every = r['log_every'], r['ckpt_every']
    next_log, next_ck = (meter.bytes // every + 1) * every, (meter.bytes // ck_every + 1) * ck_every
    status = 'done'
    try:
        while True:
            n = algo.next_n()
            if pos + n + 1 > stream.end:
                break
            x, y = (t.to(dev) for t in stream.get(pos, n))
            logits = algo.predict(x)
            meter.add(n, metrics.bits(logits, y))                          # scored before the algorithm learns from y
            algo.learn(y)
            pos += n
            if meter.bytes >= next_log:
                summary('running', log('interval'))
                next_log = (meter.bytes // every + 1) * every
            if meter.bytes >= next_ck:
                checkpoint()
                next_ck = (meter.bytes // ck_every + 1) * ck_every
            if stop:
                status = 'preempted'
                break
    except BaseException as e:
        summary('failed', dict(meter.line(wall0 + time.time() - t0), error=repr(e)))
        raise
    checkpoint()                                                           # before the final line, which resets the window
    summary(status, log('final'))
    return d


if __name__ == '__main__':
    print(main(sys.argv[1:]))
