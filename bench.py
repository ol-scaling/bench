"""Read every run folder and print or plot the benchmark. Every row and point names its run id.

    python bench.py [runs] --at_bytes 1e6           rank runs by bits per byte over their first 1e6 bytes
    python bench.py [runs] --at_flops 1e15          ... over the bytes they had scored when they had spent 1e15 FLOPs
    python bench.py [runs] --plot flops|bytes        scatter of every logged point (bits per byte so far), saved as a PNG
    filters: --data NAME --algo NAME --status STATUS --min_bytes N

A run is a curve, not a point: every log line gives (bytes so far, FLOPs so far, area so far). Runs that stopped early or
were preempted count up to where they got. Areas over different lengths are never compared: a ranking is always taken at
one common number of bytes (or FLOPs), and only runs that reached it appear. Nor are different streams: runs are grouped
by their data (its sha256) and first byte, and each group is ranked and plotted on its own.

A row shows the settings in which its run differs from the others shown (as run.yaml's config has them: a default
left out counts as not given), the commit included; what they all share is printed once above them. The commit fixes
every default.
"""
import argparse, glob, json, os, time
import yaml


def load(root):
    """Every run folder under root: its id, settings, cost, data, commit, status and log lines. Status is that of the final
    line; without one, 'running' if anything in the folder changed within two checkpoint intervals (ckpt_minutes),
    else 'stale' (a run killed without a chance to write its final line; resume it)."""
    runs = []
    for d in sorted(p for p in glob.glob(os.path.join(root, '*')) if os.path.isdir(p)):
        try:
            with open(os.path.join(d, 'run.yaml')) as f:
                run = yaml.safe_load(f)
            with open(os.path.join(d, 'log.jsonl')) as f:
                lines = [json.loads(l) for l in f if l.strip()]
        except FileNotFoundError:
            continue                                                       # a run that has not logged yet
        cfg = run['config']
        if lines and lines[-1]['kind'] == 'final':
            status = lines[-1]['status']
        else:
            touched = max(os.path.getmtime(f) for f in glob.glob(os.path.join(d, '*')))
            status = 'running' if time.time() - touched < 2 * 60 * cfg.get('ckpt_minutes', 30) else 'stale'
        runs.append(dict(id=os.path.basename(d), cfg=cfg, cost=run['cost'], data=run['data'],
                         commit=run['commands'][0]['commit'], status=status, lines=lines))
    return runs


def stream(r):
    """What a run was scored on: its data and first byte."""
    d = r['data']
    return f"{d['name']} from byte {d['start']} (sha256 {d['sha256'][:12]})"


def at(lines, key, value):
    """Area (bits) and bytes at the point where `key` (bytes or flops) reaches `value`, by linear interpolation between
    log lines; None if the run never got there."""
    pts = [(0.0, 0.0, 0.0)] + [(l[key], l['area_bits'], l['bytes']) for l in lines]
    for (k0, a0, b0), (k1, a1, b1) in zip(pts, pts[1:]):
        if k0 <= value <= k1 and k1 > k0:
            w = (value - k0) / (k1 - k0)
            return a0 + w * (a1 - a0), b0 + w * (b1 - b0)
    return None


def flat(d, prefix=''):
    """A nested dict as dotted keys: {'net': {'hidden': 8}} -> {'net.hidden': 8}."""
    out = {}
    for k, v in d.items():
        out.update(flat(v, f'{prefix}{k}.') if isinstance(v, dict) else {prefix + k: v})
    return out


def identity(r):
    """What a run is: its algorithm with every setting, its seed and precision, and its code."""
    s = r['cfg']
    return dict(flat(s['algo']), seed=s['seed'], dtype=s['dtype'], commit=(r['commit'] or 'none')[:7])


def table(rows):
    """rows: (bpb, bytes, run). What every run shares, once; then one line each: the numbers, status and run id, and the
    settings in which it differs from the others."""
    ids = [identity(r) for _, _, r in rows]
    keys = list(dict.fromkeys(k for i in ids for k in i))
    differ = [k for k in keys if len({repr(i.get(k)) for i in ids}) > 1]
    if ids:
        print('all:', ' '.join(f'{k}={ids[0][k]}' for k in keys if k not in differ))
    print(f"{'bpb':>7s} {'bytes':>11s} {'status':9s} {'run':50s} differs in")
    for (bpb, nbytes, r), i in zip(rows, ids):
        print(f"{bpb:7.4f} {nbytes:11.0f} {r['status']:9s} {r['id']:50s} {' '.join(f'{k}={i.get(k)}' for k in differ)}")


def keep(r, args):
    """Whether a run passes the filters: --data, --algo, --status (each one off when not given) and --min_bytes."""
    scored = r['lines'][-1]['bytes'] if r['lines'] else 0
    return (args.data in (None, r['data']['name']) and args.algo in (None, r['cfg']['algo']['name'])
            and args.status in (None, r['status']) and scored >= args.min_bytes)


def rank(runs, key, value):
    rows = []
    for r in runs:
        hit = at(r['lines'], key, value)
        if hit:
            area, nbytes = hit
            rows.append((area / nbytes, nbytes, r))
    print(f"ranked at {key} = {value:g}; {len(rows)} of {len(runs)} runs reached it")
    table(sorted(rows, key=lambda t: t[0]))


def kind(r):
    """A plot series: the algorithm and the net it trains."""
    a = r['cfg']['algo']
    return f"{a['name']}/{a['net']['name']}" if isinstance(a.get('net'), dict) else a['name']


def plot(runs, x, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, name in enumerate(sorted({kind(r) for r in runs})):
        pts = [(l[x], l['bpb']) for r in runs if kind(r) == name for l in r['lines'] if l['bytes']]
        nruns = sum(kind(r) == name for r in runs)
        if pts:
            ax.scatter(*zip(*pts), s=6, color=f'C{i}', label=f'{name} ({nruns} runs)')
            env, best = [], float('inf')                                   # lower envelope: the frontier
            for px, py in sorted(pts):
                if py < best:
                    best = py
                    env.append((px, py))
            ax.plot(*zip(*env), color=f'C{i}', lw=1)
    ax.set_xscale('log')
    ax.set_xlabel('FLOPs' if x == 'flops' else 'bytes')
    ax.set_ylabel('bits per byte so far (area / bytes)')
    ax.set_title(title, fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print('wrote', path)


def report(runs, args):
    """Each stream on its own: its rankings, table or plot."""
    groups = {}
    for r in runs:
        groups.setdefault(stream(r), []).append(r)
    for g, (name, rs) in enumerate(sorted(groups.items())):
        print(f'== {name}: {len(rs)} runs')
        if args.at_bytes:
            rank(rs, 'bytes', args.at_bytes)
        if args.at_flops:
            rank(rs, 'flops', args.at_flops)
        if args.plot:
            root, ext = os.path.splitext(args.out)
            plot(rs, args.plot, args.out if len(groups) == 1 else f'{root}-{g}{ext}', name)
        if not (args.at_bytes or args.at_flops or args.plot):
            table([(r['lines'][-1]['bpb'], r['lines'][-1]['bytes'], r) for r in rs if r['lines']])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', nargs='?', default='runs')
    p.add_argument('--at_bytes', type=float)
    p.add_argument('--at_flops', type=float)
    p.add_argument('--plot', choices=['flops', 'bytes'])
    p.add_argument('--out', default='bench.png')
    p.add_argument('--data')
    p.add_argument('--algo')
    p.add_argument('--status')
    p.add_argument('--min_bytes', type=float, default=0)
    args = p.parse_args()
    report([r for r in load(args.root) if keep(r, args)], args)
