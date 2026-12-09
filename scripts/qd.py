"""A queue daemon for a node without a scheduler: keeps every GPU full from a shared to-do file, relaunches diverged runs
at a third of the rate, and leaves a record of everything.

    python scripts/qd.py daemon ROOT [--gpus 0,1,...] [--node NAME]      # one per node, forever (setsid nohup it)
    python scripts/qd.py status ROOT                                     # what runs, what ended how, what waits

ROOT holds   todo.txt     one run per line: <weight> <name> <train.py flags...>; weight is the share of a GPU it needs
                          (1 = alone, 0.25 = four such runs share a GPU). Shared by the nodes; edited under a lock.
             running/     one JSON per live run (node, gpu, pid, weight, command) and its stdout as <name>.out
             ended.jsonl  one line per run that ended: name, status (done, diverged, failed, lost), bytes, bpb, relaunch
             runs/        the run folders train.py writes (--out)
             alive-<node> touched every loop, so a watcher can tell the daemon is up
             run_flags.txt (optional) replaces RUN_FLAGS for every launch from then on

A run that ends `diverged` (train.py's own check, --diverged_bpb) is put back on the to-do list with the learning rate
divided by 3, up to 3 times, as <name>-r1, -r2, -r3. A run that ends `failed` (an exception) or `lost` (no final line) is
recorded and not retried: something is wrong that a smaller step will not fix. GPUs holding a process that is not one of its
runs (another user's, or another session's) are left alone. Every minute.
"""
import argparse
import fcntl
import glob
import json
import os
import shlex
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYTHON = sys.executable
RUN_FLAGS = ['--device', 'cuda', '--allow_dirty', '--ckpt_every', '0', '--log_every', '10000',
             '--diverged_bpb', '8', '--diverged_after', '200000']        # every run of the sweep gets these
RETRIES = 3


def locked(path):
    """A context manager: an exclusive lock on path (created if missing)."""
    class Lock:
        def __enter__(self):
            self.f = open(path, 'a+')
            fcntl.flock(self.f, fcntl.LOCK_EX)
            return self.f

        def __exit__(self, *a):
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()
    return Lock()


def take(todo, capacity):
    """Pop the first to-do line whose weight fits capacity; (weight, name, flags) or None."""
    with locked(todo + '.lock'):
        lines = open(todo).read().splitlines() if os.path.exists(todo) else []
        for i, line in enumerate(lines):
            parts = shlex.split(line)
            if not parts or line.startswith('#'):
                continue
            w = float(parts[0])
            if w <= capacity + 1e-9:
                del lines[i]
                with open(todo, 'w') as f:
                    f.write('\n'.join(lines) + ('\n' if lines else ''))
                return w, parts[1], parts[2:]
    return None


def append(todo, weight, name, flags):
    with locked(todo + '.lock'):
        with open(todo, 'a') as f:
            f.write(f'{weight} {name} {" ".join(shlex.quote(x) for x in flags)}\n')


def gpu_pids(gpus):
    """GPU index -> set of pids with a process on it (nvidia-smi), to leave GPUs that someone else uses alone."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout
    uuids = subprocess.run(['nvidia-smi', '--query-gpu=index,gpu_uuid', '--format=csv,noheader'],
                           capture_output=True, text=True).stdout
    index = {u.strip(): int(i) for i, u in (l.split(',') for l in uuids.splitlines() if l.strip())}
    pids = {g: set() for g in gpus}
    for line in out.splitlines():
        pid, uuid = (x.strip() for x in line.split(','))
        if index.get(uuid) in pids:
            pids[index[uuid]].add(int(pid))
    return pids


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return open(f'/proc/{pid}/stat').read().split()[2] != 'Z'


def final(root, name):
    """(status, bytes, bpb) of the run folder of `name`, from its log's last line; status `lost` without a final line."""
    dirs = sorted(glob.glob(os.path.join(root, 'runs', f'*-{name}')))
    if not dirs:
        return 'lost', 0, None
    try:
        with open(os.path.join(dirs[-1], 'log.jsonl')) as f:
            last = json.loads(f.readlines()[-1])
    except (OSError, IndexError, ValueError):
        return 'lost', 0, None
    if last.get('kind') != 'final':
        return 'lost', last.get('bytes', 0), last.get('bpb')
    return last['status'], last['bytes'], last['bpb']


def lr_third(flags):
    """The flags with --algo.optimizer.lr divided by 3 (the flag must be there)."""
    out = list(flags)
    for i, f in enumerate(out):
        if f == '--algo.optimizer.lr':
            out[i + 1] = f'{float(out[i + 1]) / 3:.3g}'
            return out
        if f.startswith('--algo.optimizer.lr='):
            out[i] = f'--algo.optimizer.lr={float(f.split("=", 1)[1]) / 3:.3g}'
            return out
    raise ValueError('no --algo.optimizer.lr among the flags')


def reap(root, node):
    """Remove the records of runs that ended; log how; put diverged ones back with a smaller step."""
    for path in glob.glob(os.path.join(root, 'running', '*.json')):
        r = json.load(open(path))
        if r['node'] != node or alive(r['pid']):
            continue
        status, nbytes, bpb = final(root, r['name'])
        entry = dict(name=r['name'], status=status, bytes=nbytes, bpb=bpb, node=node, gpu=r['gpu'],
                     ended=time.strftime('%Y-%m-%d %H:%M:%S'), hours=round((time.time() - r['started']) / 3600, 2))
        if status == 'diverged' and r['retries'] < RETRIES:
            base = r['name'].rsplit('-r', 1)[0] if r['retries'] else r['name']
            new = f'{base}-r{r["retries"] + 1}'
            entry['relaunch'] = new
            append(os.path.join(root, 'todo.txt'), r['weight'], new, lr_third(r['flags']))
        with open(os.path.join(root, 'ended.jsonl'), 'a') as f:
            f.write(json.dumps(entry) + '\n')
        os.remove(path)


def run_flags(root):
    """RUN_FLAGS, or the contents of ROOT/run_flags.txt when it exists (changed without restarting the daemon)."""
    p = os.path.join(root, 'run_flags.txt')
    return shlex.split(open(p).read()) if os.path.exists(p) else RUN_FLAGS


def launch(root, node, gpu, weight, name, flags):
    retries = int(name.rsplit('-r', 1)[1]) if '-r' in name and name.rsplit('-r', 1)[1].isdigit() else 0
    cmd = [PYTHON, 'train.py', *flags, *run_flags(root), '--out', os.path.join(root, 'runs'), '--name', name]
    out = open(os.path.join(root, 'running', f'{name}.out'), 'a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    rec = dict(name=name, node=node, gpu=gpu, pid=p.pid, weight=weight, flags=flags, retries=retries,
               started=time.time(), command=' '.join(shlex.quote(x) for x in cmd))
    with open(os.path.join(root, 'running', f'{name}.json'), 'w') as f:
        json.dump(rec, f)
    return rec


def fill(root, node, gpus):
    """Give every GPU of this node work until its weight is full or the to-do list has nothing that fits."""
    load, mine = {g: 0.0 for g in gpus}, set()
    for path in glob.glob(os.path.join(root, 'running', '*.json')):
        r = json.load(open(path))
        if r['node'] == node:
            load[r['gpu']] = load.get(r['gpu'], 0.0) + r['weight']
            mine.add(r['pid'])
    others = gpu_pids(gpus)
    for g in gpus:
        if others[g] - mine:
            continue                                                       # a process that is not one of ours: hands off
        while True:
            got = take(os.path.join(root, 'todo.txt'), 1.0 - load[g])
            if got is None:
                break
            w, name, flags = got
            launch(root, node, g, w, name, flags)
            load[g] += w


def daemon(root, gpus, node):
    for d in ('running', 'runs'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    while True:
        try:
            reap(root, node)
            fill(root, node, gpus)
            with open(os.path.join(root, f'alive-{node}'), 'w') as f:
                f.write(time.strftime('%Y-%m-%d %H:%M:%S\n'))
        except Exception as e:                                             # keep going; the status shows the error
            with open(os.path.join(root, f'errors-{node}.txt'), 'a') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {e!r}\n')
        time.sleep(60)


def status(root):
    now = time.time()
    for a in sorted(glob.glob(os.path.join(root, 'alive-*'))):
        age = now - os.path.getmtime(a)
        print(f'{os.path.basename(a)}: {"up" if age < 180 else "DOWN"} ({age / 60:.0f} min since last loop)')
    running = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, 'running', '*.json')))]
    print(f'\nrunning: {len(running)}')
    for r in sorted(running, key=lambda r: (r['node'], r['gpu'])):
        st, nbytes, bpb = final(root, r['name'])
        print(f"  {r['node']:6s} gpu{r['gpu']} w{r['weight']:<5} {(now - r['started']) / 3600:5.1f} h "
              f"{nbytes / 1e6:7.2f} MB  bpb {bpb if bpb is None else round(bpb, 3)}  {r['name']}")
    ended = [json.loads(l) for l in open(os.path.join(root, 'ended.jsonl'))] \
        if os.path.exists(os.path.join(root, 'ended.jsonl')) else []
    counts = {}
    for e in ended:
        counts[e['status']] = counts.get(e['status'], 0) + 1
    print(f'\nended: {counts}')
    for e in ended:
        if e['status'] != 'done':
            print(f"  {e['status']:8s} {e['name']:32s} {e['bytes'] / 1e6:7.2f} MB  bpb {e['bpb']}  "
                  f"{'-> ' + e['relaunch'] if 'relaunch' in e else ''}")
    todo = os.path.join(root, 'todo.txt')
    lines = [l for l in open(todo).read().splitlines() if l.strip() and not l.startswith('#')] \
        if os.path.exists(todo) else []
    print(f'\nto do: {len(lines)} (weight {sum(float(l.split()[0]) for l in lines):.2f})')
    for l in lines:
        print('  ' + ' '.join(l.split()[:2]))
    for p in sorted(glob.glob(os.path.join(root, 'errors-*.txt'))):
        print(f'\n{os.path.basename(p)}:')
        print(''.join(open(p).readlines()[-5:]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['daemon', 'status'])
    ap.add_argument('root')
    ap.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--node', default=socket.gethostname().split('.')[0].split('-')[0])
    a = ap.parse_args()
    if a.what == 'daemon':
        daemon(a.root, [int(g) for g in a.gpus.split(',')], a.node)
    else:
        status(a.root)
