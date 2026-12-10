"""Read every run folder and print or plot the benchmark. Every row and point names its run id.

    python bench.py [runs] --at_bytes 1e6           rank runs by bits per byte over their first 1e6 bytes
    python bench.py [runs] --at_flops 1e15          ... over the bytes they had scored when they had spent 1e15 FLOPs
    python bench.py [runs] --plot flops|bytes        scatter of every logged point (bits per byte so far), saved as a PNG
    python bench.py [runs ...] --plot budget         the benchmark figure: what more compute per byte buys (below)
    filters: --data NAME --algo NAME --status STATUS --min_bytes N

A run is a curve, not a point: every log line gives (bytes so far, FLOPs so far, area so far). Runs that stopped early or
were preempted count up to where they got. Areas over different lengths are never compared: a ranking is always taken at
one common number of bytes (or FLOPs), and only runs that reached it appear. Nor are different streams: runs are grouped
by their data (its sha256) and first byte, and each group is ranked and plotted on its own.

The budget figure has one panel per data size (--at_bytes, or else the three largest powers of ten any run reached). A
run that reached the size is one faint dot: its FLOPs per byte against its bits per byte over those first bytes. Each
series (a learning rule on a net) gets a line, its frontier: the best configuration at each budget, where a
configuration is its runs that differ only in seed, averaged (a setting is a choice, so the best counts; a seed is
luck, so it does not), and a point is on the line only if it beats every cheaper one. The same numbers are printed.
Nothing is stored: the figure is recomputed from the run folders, so new or longer runs in any of the folders given
show up the next time it is made.

A row shows the settings in which its run differs from the others shown (as run.yaml's config has them: a default
left out counts as not given), the commit included; what they all share is printed once above them. The commit fixes
every default.
"""
import argparse, glob, json, math, os, time
import yaml

COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']   # series, in name order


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
    """A plot series: the algorithm and the net it trains. BPTT that reaches back one step is its own series, onestep:
    the baseline with no credit through time."""
    a = r['cfg']['algo']
    name = 'onestep' if a['name'] == 'bptt' and (a.get('T') or a['next_n']) == 1 else a['name']
    return f"{name}/{a['net']['name']}" if isinstance(a.get('net'), dict) else name


def frontier(pts):
    """Of (x, y) points, those that beat every point at a smaller x, in order of x: the lower envelope."""
    env, best = [], float('inf')
    for x, y in sorted(pts):
        if y < best:
            best = y
            env.append((x, y))
    return env


def budget(runs, nbytes):
    """What the budget figure shows at one data size, per series: dots, a (FLOPs per byte, bits per byte over the first
    nbytes) per run that got there with a finite score (and had logged by then: nothing is read off before a run's
    first log line); and line, the frontier of its configurations (runs that differ
    only in seed, averaged)."""
    out = {}
    for r in runs:
        hit = at(r['lines'], 'bytes', nbytes)
        if hit and math.isfinite(hit[0]) and r['lines'][0]['bytes'] <= nbytes:
            config = repr(sorted((k, repr(v)) for k, v in identity(r).items() if k != 'seed'))
            point = (r['lines'][-1]['flops'] / r['lines'][-1]['bytes'], hit[0] / hit[1])
            out.setdefault(kind(r), {}).setdefault(config, []).append(point)
    mean = lambda v: sum(v) / len(v)
    return {name: dict(dots=[p for seeds in configs.values() for p in seeds],
                       line=frontier([(mean([x for x, _ in seeds]), mean([y for _, y in seeds])) for seeds in configs.values()]))
            for name, configs in sorted(out.items())}


def sizes(runs, at_bytes):
    """The data sizes of the budget figure: at_bytes if given, else the three largest powers of ten any run reached,
    less those no run had logged by."""
    if at_bytes:
        return [at_bytes]
    most = max((r['lines'][-1]['bytes'] for r in runs if r['lines']), default=0)
    top = int(math.log10(most)) if most >= 1 else -1
    return [n for n in (10.0 ** k for k in range(max(0, top - 2), top + 1)) if budget(runs, n)]


def plot_budget(runs, at_bytes, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ns = sizes(runs, at_bytes)
    names = sorted({kind(r) for r in runs})                                # a series keeps its colour in every panel
    color = {name: COLORS[i] if i < len(COLORS) else '#888888' for i, name in enumerate(names)}
    fig, axes = plt.subplots(1, max(len(ns), 1), figsize=(6.5 * max(len(ns), 1), 5.2), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        series = budget(runs, n)
        reached = sum(len(s['dots']) for s in series.values())
        print(f'budget at bytes = {n:g}; {reached} of {len(runs)} runs reached it')
        print(f"{'series':28s} {'flops/byte':>11s} {'bpb':>7s}")
        for name, s in series.items():
            ax.scatter(*zip(*s['dots']), s=22, color=color[name], alpha=0.32, lw=0)
            ax.plot(*zip(*s['line']), color=color[name], lw=2.2, marker='o', ms=6.5, mec='white', mew=1.5,
                    label=f"{name} ({len(s['dots'])} runs)")
            for x, y in s['line']:
                print(f'{name:28s} {x:11.4g} {y:7.4f}')
        ax.set_xscale('log')
        ax.set_xlabel('compute, FLOPs per byte')
        ax.set_title(f'first {n:g} bytes: {reached} of {len(runs)} runs', fontsize=10, loc='left')
        ax.grid(axis='y', color='#e6e6e6')
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        if series:
            ax.legend(fontsize=8, frameon=False)
    axes[0][0].set_ylabel('bits per byte over those bytes (lower is better)')
    fig.suptitle(f'{title}\ndot: a run; line: the best configuration (seeds averaged) at each budget', fontsize=9, x=0.02, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print('wrote', path)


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
            ax.plot(*zip(*frontier(pts)), color=f'C{i}', lw=1)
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
        root, ext = os.path.splitext(args.out)
        path = args.out if len(groups) == 1 else f'{root}-{g}{ext}'
        if args.plot == 'budget':
            plot_budget(rs, args.at_bytes, path, name)
            continue
        if args.at_bytes:
            rank(rs, 'bytes', args.at_bytes)
        if args.at_flops:
            rank(rs, 'flops', args.at_flops)
        if args.plot:
            plot(rs, args.plot, path, name)
        if not (args.at_bytes or args.at_flops or args.plot):
            table([(r['lines'][-1]['bpb'], r['lines'][-1]['bytes'], r) for r in rs if r['lines']])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', nargs='*', default=['runs'], help='folders of run folders, read together')
    p.add_argument('--at_bytes', type=float)
    p.add_argument('--at_flops', type=float)
    p.add_argument('--plot', choices=['flops', 'bytes', 'budget'])
    p.add_argument('--out', default='bench.png')
    p.add_argument('--data')
    p.add_argument('--algo')
    p.add_argument('--status')
    p.add_argument('--min_bytes', type=float, default=0)
    args = p.parse_args()
    report([r for root in args.root for r in load(root) if keep(r, args)], args)
