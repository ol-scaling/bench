"""The scaling table of a batch of runs: bits per byte so far at fixed data sizes, per run, with its parameter count.

    python scripts/scaling_report.py ROOT/runs [--at 1e5,1e6,1e7,1e8]

A row per run: algorithm, net, parameters, bytes seen, status, and the prequential code length per byte over the first
D bytes for each data size D reached (the cumulative bpb at the first log line at or past D, less a tenth of a percent: a run ends a few bytes short of its --end). Sorted by algorithm and
parameters, so the same column read down one algorithm is its size scaling and read across is its data scaling.
"""
import argparse
import glob
import json
import os
import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('runs')
ap.add_argument('--at', default='1e5,1e6,1e7,1e8')
a = ap.parse_args()
sizes = [int(float(x)) for x in a.at.split(',')]

rows = []
for d in sorted(glob.glob(os.path.join(a.runs, '*'))):
    try:
        cfg = yaml.safe_load(open(os.path.join(d, 'run.yaml')))
        log = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl'))]
    except (OSError, ValueError):
        continue
    if not log:
        continue
    top = cfg.get('resolved') or cfg['config']
    algo = top['algo'] if 'algo' in top else top
    net = algo['net']
    size = net.get('hidden') or f"L{net['n_layer']}d{net['n_embd']}"
    at = {}
    for D in sizes:
        hit = next((l for l in log if l['bytes'] >= 0.999 * D), None)      # a run ends a few bytes short of --end
        if hit:
            at[D] = hit['area_bits'] / hit['bytes']
    last = log[-1]
    rows.append(dict(algo=algo['name'], net=f"{net['name']}-{size}", n=algo.get('next_n'), params=cfg['cost']['params'],
                     lr=algo['optimizer']['lr'], bytes=last['bytes'], status=last.get('status', 'running'), at=at,
                     name=os.path.basename(d).split('-', 4)[-1]))
rows.sort(key=lambda r: (r['algo'], r['n'] or 0, r['params']))
head = f"{'algo':16s} {'net':18s} {'n':>4s} {'params':>8s} {'lr':>8s} {'bytes':>7s} {'status':9s}" + \
       ''.join(f"{'bpb@' + f'{D:.0e}':>10s}" for D in sizes)
print(head)
for r in rows:
    cells = ''.join(f"{r['at'][D]:10.3f}" if D in r['at'] else f"{'':>10s}" for D in sizes)
    print(f"{r['algo']:16s} {r['net']:18s} {r['n']:>4} {r['params'] / 1e6:7.2f}M {r['lr']:8.2g} {r['bytes'] / 1e6:6.2f}M "
          f"{r['status']:9s}{cells}   {r['name']}")
