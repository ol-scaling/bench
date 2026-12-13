"""The report: every run folder read, and from them the frontier of each dataset at each rung.

    python -m harness.report                 the frontier tables, printed
    python -m harness.report --out site      and the results files the benchmark page reads, under site/results/

The results files are generated and never committed: index.json lists the datasets, <dataset>.json holds every run
on it (its recipe and its curve), the points at each rung, and the dataset's reference scores (other people's numbers
and compressors measured here, from datasets/<name>.yaml; shown beside the points, never ranked). FORMAT is raised
when a page reading them would have to change. Nothing here needs PyTorch, so it runs in seconds wherever the repo is
checked out.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any
import yaml

FORMAT: int = 1
KINDS: tuple[str, ...] = ('measured', 'compressor', 'offline', 'human')    # of reference score: see SPEC, Datasets
FIELDS: tuple[str, ...] = ('name', 'kind', 'bytes', 'bits_per_byte', 'flops_per_byte', 'note', 'source')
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


def span(value: Any, what: str) -> float | list[float]:
    """A reference's figure as the yaml gives it: one number, or a low and a high one."""
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if (isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value)
            and value[0] <= value[1] and math.isfinite(value[1])):
        return [float(value[0]), float(value[1])]
    raise ValueError(f'{what} must be a number or a low and a high one, not {value!r}')


def read_reference(entry: Json, rungs: list[int], where: str) -> Json:
    """One reference score of a dataset, checked: a number from outside the run folders, shown beside the points and
    never ranked with them. `bytes` is the rung it is a score at; one without it is not a score at any rung (what a
    person needs, say) and is shown at all of them. `flops_per_byte` is there only where it is known."""
    what = f"{where}: the reference {entry.get('name')!r}"
    for key in ('name', 'kind', 'bits_per_byte', 'note', 'source'):
        if key not in entry:
            raise ValueError(f'{what} has no {key}')
    unknown = sorted(set(entry) - set(FIELDS))
    if unknown:
        raise ValueError(f"{what} has {', '.join(unknown)}; a reference has {', '.join(FIELDS)}")
    if entry['kind'] not in KINDS:
        raise ValueError(f"{what} is of kind {entry['kind']!r}; the kinds are {', '.join(KINDS)}")
    if entry.get('bytes') is not None and entry['bytes'] not in rungs:
        raise ValueError(f"{what} is at {entry['bytes']} bytes, which is not a rung")
    flops = entry.get('flops_per_byte')
    return {
        'name': str(entry['name']), 'kind': entry['kind'], 'bytes': entry.get('bytes'),
        'bits_per_byte': span(entry['bits_per_byte'], f"{what}'s bits_per_byte"),
        'flops_per_byte': None if flops is None else span(flops, f"{what}'s flops_per_byte"),
        'note': ' '.join(str(entry['note']).split()), 'source': str(entry['source']),
    }


def read_datasets(repo: Path) -> dict[str, Json]:
    """Each dataset, by its name: its rungs (their bytes, and their true bits where the dataset knows them) and its
    reference scores."""
    found = {}
    for file in sorted(repo.glob('datasets/*.yaml')):
        with open(file) as f:
            d = yaml.safe_load(f)
        rungs = [{k: r[k] for k in ('bytes', 'bits') if k in r} for r in d['rungs']]
        at = [r['bytes'] for r in rungs]
        references = [read_reference(e, at, file.name) for e in d.get('references') or []]
        found[str(d['name'])] = {'rungs': rungs, 'references': references}
    return found


def lowest(reference: Json) -> float:
    """A reference's bits per byte, or the low end of them."""
    bits = reference['bits_per_byte']
    return float(bits[0] if isinstance(bits, list) else bits)


def references_at(result: Json, rung: int) -> list[Json]:
    """The references of a dataset that are shown at a rung, fewest bits first."""
    return sorted((r for r in result['references'] if r['bytes'] in (None, rung)), key=lowest)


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
    """The results of each dataset that has runs, by its name: its rungs, its runs, the points at each rung and its
    reference scores."""
    datasets, runs = read_datasets(repo), read_runs(repo)
    for run in runs:
        if run['dataset'] not in datasets:
            raise ValueError(f"{run['folder']} is on {run['dataset']}, which has no file in datasets/")
    results = {}
    for name, dataset in datasets.items():
        mine = [run for run in runs if run['dataset'] == name]
        if mine:
            at = {str(r['bytes']): points(mine, r['bytes']) for r in dataset['rungs']}
            results[name] = {'format': FORMAT, 'dataset': name, 'rungs': dataset['rungs'], 'runs': mine,
                             'points': at, 'references': dataset['references']}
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


def figure(value: float | list[float] | None, one: str) -> str:
    """A reference's figure as text: a number in the format `one`, a low and a high one, or a dash where unknown."""
    if value is None:
        return '-'
    if isinstance(value, list):
        return f'{value[0]:.3g} to {value[1]:.3g}'
    return format(value, one)


def table(results: dict[str, Json]) -> str:
    """The points of every dataset at every rung that has any, as text; a star marks the frontier. Under them the
    reference scores shown at that rung, which are not points. Then the runs that diverged."""
    lines = []
    for name, result in results.items():
        for rung, found in result['points'].items():
            if found:
                lines += ['', f'{name}, first {short(int(rung))}B']
                lines += ['    bits/byte  FLOPs/byte  seeds  submission, config']
                lines += [f"  {'*' if p['frontier'] else ' '} {p['bits_per_byte']:<9.4f}  "
                          f"{short(p['flops_per_byte']):<10}  {p['seeds']:<5}  {p['submission']}, {p['config']}"
                          for p in found]
                lines += [f"    {figure(r['bits_per_byte'], '.4f'):<9}  {figure(r['flops_per_byte'], '.3g'):<10}  "
                          f"reference ({r['kind']}): {r['name']}" for r in references_at(result, int(rung))]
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
