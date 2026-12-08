"""Read every run folder and print or plot the benchmark. Every row and point names its run id.

    python bench.py [runs] --at-bytes 1e6           rank runs by bits per byte over their first 1e6 bytes
    python bench.py [runs] --at-flops 1e15          ... over the bytes they had scored when they had spent 1e15 FLOPs
    python bench.py [runs] --plot flops|bytes        scatter of every logged point (bits per byte so far), saved as a PNG
    filters: --algo NAME --arch NAME --status STATUS --min-bytes N

A run is a curve, not a point: every log line gives (bytes so far, FLOPs so far, area so far). Runs that stopped early or
were preempted count up to where they got. Areas over different lengths are never compared: a ranking is always taken at
one common number of bytes (or FLOPs), and only runs that reached it appear.
"""
import argparse, glob, json, os


def load(root):
    runs = []
    for d in sorted(p for p in glob.glob(os.path.join(root, '*')) if os.path.isdir(p)):
        try:
            with open(os.path.join(d, 'config.json')) as f:
                cfg = json.load(f)
            with open(os.path.join(d, 'summary.json')) as f:
                summ = json.load(f)
            with open(os.path.join(d, 'log.jsonl')) as f:
                lines = [json.loads(l) for l in f if l.strip()]
        except FileNotFoundError:
            continue                                                       # a run that has not logged yet
        runs.append(dict(id=os.path.basename(d), cfg=cfg, status=summ['status'], lines=lines))
    return runs


def at(lines, key, value):
    """Area (bits) and bytes at the point where `key` (bytes or flops) reaches `value`, by linear interpolation between
    log lines; None if the run never got there."""
    pts = [(0.0, 0.0, 0.0)] + [(l[key], l['area_bits'], l['bytes']) for l in lines]
    for (k0, a0, b0), (k1, a1, b1) in zip(pts, pts[1:]):
        if k0 <= value <= k1 and k1 > k0:
            w = (value - k0) / (k1 - k0)
            return a0 + w * (a1 - a0), b0 + w * (b1 - b0)
    return None


def describe(r):
    m, a, o = r['cfg']['model'], r['cfg']['algo'], r['cfg']['opt']
    size = f"L{m['n_layer']} d{m['n_embd']} k{m['context']}" if m['arch'] == 'gpt' else f"n{m['n']} {m['cell']}"
    extra = f" T{a['T']}" if 'T' in a else ''
    return f"{a['name']:8s} {m['arch']:3s} {size:18s} n{a['next_n']:<5d}{extra:6s} lr {o['lr']:<8g} seed {r['cfg']['run']['seed']}"


def keep(r, args):
    return ((not args.algo or r['cfg']['algo']['name'] == args.algo) and (not args.arch or r['cfg']['model']['arch'] == args.arch)
            and (not args.status or r['status'] == args.status) and (r['lines'] or [{'bytes': 0}])[-1]['bytes'] >= args.min_bytes)


def rank(runs, key, value):
    rows = []
    for r in runs:
        hit = at(r['lines'], key, value)
        if hit:
            area, nbytes = hit
            rows.append((area / nbytes, nbytes, r))
    print(f"ranked at {key} = {value:g}; {len(rows)} of {len(runs)} runs reached it")
    print(f"{'bpb':>7s} {'bytes':>11s}  {'setting':70s} {'status':9s} run")
    for bpb, nbytes, r in sorted(rows, key=lambda t: t[0]):
        print(f"{bpb:7.4f} {nbytes:11.0f}  {describe(r):70s} {r['status']:9s} {r['id']}")


def plot(runs, x, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    names = sorted({r['cfg']['algo']['name'] for r in runs})
    for i, name in enumerate(names):
        pts = [(l[x], l['bpb']) for r in runs if r['cfg']['algo']['name'] == name for l in r['lines'] if l['bytes']]
        nruns = sum(r['cfg']['algo']['name'] == name for r in runs)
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
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print('wrote', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', nargs='?', default='runs')
    p.add_argument('--at-bytes', type=float)
    p.add_argument('--at-flops', type=float)
    p.add_argument('--plot', choices=['flops', 'bytes'])
    p.add_argument('--out', default='bench.png')
    p.add_argument('--algo')
    p.add_argument('--arch')
    p.add_argument('--status')
    p.add_argument('--min-bytes', type=float, default=0)
    args = p.parse_args()
    runs = [r for r in load(args.root) if keep(r, args)]
    if args.at_bytes:
        rank(runs, 'bytes', args.at_bytes)
    if args.at_flops:
        rank(runs, 'flops', args.at_flops)
    if args.plot:
        plot(runs, args.plot, args.out)
    if not (args.at_bytes or args.at_flops or args.plot):
        for r in runs:
            last = r['lines'][-1] if r['lines'] else dict(bytes=0, bpb=float('nan'))
            print(f"{last['bpb']:7.4f} {last['bytes']:11.0f}  {describe(r):70s} {r['status']:9s} {r['id']}")
