"""The report: every run folder read, and from them the frontier of each dataset at each rung.

    python -m harness.report                 the frontier tables, printed
    python -m harness.report --out site      and the results files the benchmark page reads, under site/results/

The results files are generated and never committed: index.json lists the datasets, <dataset>.json holds every run
on it (its recipe and its curve) and the points at each rung. FORMAT is raised when a page reading them would have to
change. Nothing here needs PyTorch, so it runs in seconds wherever the repo is checked out.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any
import yaml

FORMAT: int = 1
REPO: Path = Path(__file__).resolve().parent.parent
Json = dict[str, Any]


def finite(x: float) -> float | None:
    """x, or None where it is infinite or not a number: JSON has no way to write those."""
    return x if math.isfinite(x) else None


def read_run(folder: Path, repo: Path) -> Json:
    """One run, from its folder: the recipe of run.yaml and the score lines of log.jsonl as three columns."""
    with open(folder / 'run.yaml') as f:
        recipe = yaml.safe_load(f)
    at, bits, flops, urls, diverged = [], [], [], {}, None
    with open(folder / 'log.jsonl') as f:
        for text in f:
            line = json.loads(text)
            if 'bytes' in line:
                at.append(int(line['bytes']))
                bits.append(finite(float(line['bits'])))
                flops.append(finite(float(line['flops'])))
            elif 'url' in line.get('ckpt', {}):
                urls[int(line['ckpt']['bytes'])] = str(line['ckpt']['url'])
            elif 'diverged' in line:
                diverged = int(line['diverged']['bytes'])
    return {
        'identity': recipe['identity'],
        'folder': folder.relative_to(repo).as_posix(),
        'submission': recipe['submission']['name'],
        'code': recipe['submission']['code'],
        'config': recipe['config']['name'],
        'values': recipe['config']['values'],
        'seed': recipe['seed'],
        'harness': recipe['harness'],
        'dataset': recipe['dataset']['name'],
        'ranked': 'parent' not in recipe,                                  # a run carried on from another is a branch
        'diverged': diverged,                                              # the bytes it scored before it did, or None
        'ckpts': [{'bytes': b, 'url': urls[b]} for b in sorted(urls)],
        'curve': {'bytes': at, 'bits': bits, 'flops': flops},
    }


def read_runs(repo: Path) -> list[Json]:
    """Every run of every submission, in the order of their folders' names."""
    return [read_run(f.parent, repo) for f in sorted(repo.glob('submissions/*/runs/*/run.yaml'))]


def read_datasets(repo: Path) -> dict[str, list[Json]]:
    """The rungs of each dataset, by its name: their bytes, and their true bits where the dataset knows them."""
    found = {}
    for file in sorted(repo.glob('datasets/*.yaml')):
        with open(file) as f:
            d = yaml.safe_load(f)
        found[str(d['name'])] = [{k: r[k] for k in ('bytes', 'bits') if k in r} for r in d['rungs']]
    return found


def at_rung(run: Json, rung: int) -> tuple[float, float] | None:
    """A run's bits per byte and FLOPs per byte over the first `rung` bytes; None if it did not get there or its
    score there is not a number."""
    curve = run['curve']
    if rung not in curve['bytes']:
        return None
    i = curve['bytes'].index(rung)
    if curve['bits'][i] is None or curve['flops'][i] is None:
        return None
    return curve['bits'][i] / rung, curve['flops'][i] / rung


def points(runs: list[Json], rung: int) -> list[Json]:
    """The points of one dataset at one rung, cheapest first. A point is the ranked runs that differ only in their
    seed, at the mean of their scores. `frontier` marks those no other point beats: none is at most as costly and
    at most as many bits, and better in one. `diverged` is how many more of its seeds diverged before the rung: the
    mean is then of those that did not, and flatters the point."""
    groups: dict[str, list[tuple[Json, tuple[float, float]]]] = defaultdict(list)
    lost: dict[str, int] = defaultdict(int)
    for run in runs:
        score = at_rung(run, rung)
        same = json.dumps([run['submission'], run['code'], run['config'], run['values'], run['harness']],
                          sort_keys=True)
        if run['ranked'] and score is not None:
            groups[same].append((run, score))
        elif run['ranked'] and run['diverged'] is not None and run['diverged'] < rung:
            lost[same] += 1
    found: list[Json] = []
    for same, group in groups.items():
        first = group[0][0]
        found.append({
            'submission': first['submission'],
            'config': first['config'],
            'seeds': len(group),
            'diverged': lost[same],
            'runs': [run['identity'] for run, _ in group],
            'bits_per_byte': sum(s[0] for _, s in group) / len(group),
            'flops_per_byte': sum(s[1] for _, s in group) / len(group),
        })
    for p in found:
        p['frontier'] = not any(
            q['bits_per_byte'] <= p['bits_per_byte'] and q['flops_per_byte'] <= p['flops_per_byte']
            and (q['bits_per_byte'] < p['bits_per_byte'] or q['flops_per_byte'] < p['flops_per_byte'])
            for q in found)
    return sorted(found, key=lambda p: (p['flops_per_byte'], p['bits_per_byte']))


def report(repo: Path) -> dict[str, Json]:
    """The results of each dataset that has runs, by its name: its rungs, its runs and the points at each rung."""
    datasets, runs = read_datasets(repo), read_runs(repo)
    for run in runs:
        if run['dataset'] not in datasets:
            raise ValueError(f"{run['folder']} is on {run['dataset']}, which has no file in datasets/")
    results = {}
    for name, rungs in datasets.items():
        mine = [run for run in runs if run['dataset'] == name]
        if mine:
            at = {str(r['bytes']): points(mine, r['bytes']) for r in rungs}
            results[name] = {'format': FORMAT, 'dataset': name, 'rungs': rungs, 'runs': mine, 'points': at}
    return results


def write(results: dict[str, Json], out: Path) -> None:
    """The results files, under out/results/: one per dataset, and index.json, which lists them."""
    folder = out / 'results'
    folder.mkdir(parents=True, exist_ok=True)
    index = {'format': FORMAT, 'datasets': [
        {'name': name, 'file': f'{name}.json', 'rungs': [r['bytes'] for r in result['rungs']],
         'runs': len(result['runs'])} for name, result in results.items()]}
    for name, content in [('index', index), *results.items()]:
        with open(folder / f'{name}.json', 'w') as f:
            json.dump(content, f, allow_nan=False, separators=(',', ':'))


def short(n: float) -> str:
    """A count in three figures with its unit: 1244416 is 1.24 M."""
    for unit, size in (('T', 1e12), ('G', 1e9), ('M', 1e6), ('k', 1e3)):
        if n >= size:
            return f'{n / size:.3g} {unit}'
    return f'{n:.3g}'


def table(results: dict[str, Json]) -> str:
    """The points of every dataset at every rung that has any, as text; a star marks the frontier. Then the runs
    that diverged."""
    lines = []
    for name, result in results.items():
        for rung, found in result['points'].items():
            if found:
                lines += ['', f'{name}, first {short(int(rung))}B']
                lines += ['    bits/byte  FLOPs/byte  seeds  submission, config']
                lines += [f"  {'*' if p['frontier'] else ' '} {p['bits_per_byte']:<9.4f}  "
                          f"{short(p['flops_per_byte']):<10}  {p['seeds']:<5}  {p['submission']}, {p['config']}"
                          for p in found]
    lines.append('')
    for result in results.values():
        lines += [f"diverged after {short(run['diverged'])}B: {run['folder']}"
                  for run in result['runs'] if run['diverged'] is not None]
    return '\n'.join(lines[1:]).rstrip()


def main() -> None:
    parser = argparse.ArgumentParser(description='The frontier of every dataset at every rung, from the run folders.')
    parser.add_argument('--out', type=Path, help='a folder to write the results files to, under results/')
    args = parser.parse_args()
    results = report(REPO)
    print(table(results))
    if args.out is not None:
        write(results, args.out)


if __name__ == '__main__':
    main()
