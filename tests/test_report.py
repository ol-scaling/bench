"""The report reads run folders and nothing else: scores at rungs, seeds as one point, the frontier, valid JSON."""
import json
from pathlib import Path
from typing import Any
import pytest
import yaml
from harness import report

RUNG: int = 1000


def dataset(repo: Path, name: str = 'toy', references: list[dict[str, Any]] | None = None) -> None:
    (repo / 'datasets').mkdir(exist_ok=True)
    rungs = [{'bytes': RUNG, 'sha256': 'x', 'bits': 500.0}, {'bytes': 10 * RUNG, 'sha256': 'y'}]
    d = {'name': name, 'source': 's', 'rungs': rungs, **({} if references is None else {'references': references})}
    (repo / 'datasets' / f'{name}.yaml').write_text(yaml.safe_dump(d))


def reference(**more: Any) -> dict[str, Any]:
    """A reference entry as a dataset's yaml holds one: a compressor's published score at the first rung."""
    return {'name': 'zip', 'kind': 'compressor', 'bytes': RUNG, 'bits_per_byte': 2.5, 'note': 'a  note\nof two lines',
            'source': 'https://somewhere', **more}


def run(repo: Path, submission: str, config: str, bits: float, flops: float, seed: int = 0, end: int = RUNG,
        dataset: str = 'toy', **more: Any) -> str:
    """A run folder whose log has a line at 10 bytes and one at `end`, there at `bits` and `flops` a byte."""
    identity = f'{submission}-{config}-{seed}-{dataset}'
    folder = repo / 'submissions' / submission / 'runs' / identity
    folder.mkdir(parents=True)
    recipe = {'identity': identity, 'harness': 1, 'seed': seed, 'submission': {'name': submission, 'code': 'c'},
              'config': {'name': config, 'values': {'width': 8}}, 'dataset': {'name': dataset}, **more}
    (folder / 'run.yaml').write_text(yaml.safe_dump(recipe))
    lines = [{'env': {'device': 'cpu'}}, {'bytes': 10, 'bits': 80.0, 'flops': 10 * flops},
             {'ckpt': {'bytes': 0, 'sha256': 'h'}}, {'bytes': end, 'bits': bits * end, 'flops': flops * end},
             {'ckpt': {'bytes': 0, 'sha256': 'h', 'url': 'https://somewhere/0.pt'}}]
    (folder / 'log.jsonl').write_text(''.join(json.dumps(line) + '\n' for line in lines))
    return identity


def points(repo: Path, rung: int = RUNG) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = report.report(repo)['toy']['points'][str(rung)]
    return found


def test_a_run_is_its_recipe_and_its_curve(tmp_path: Path) -> None:
    dataset(tmp_path)
    identity = run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    result = report.report(tmp_path)['toy']
    [one] = result['runs']
    assert one['identity'] == identity and one['folder'] == f'submissions/a/runs/{identity}'
    assert (one['submission'], one['config'], one['values'], one['seed']) == ('a', 'tiny', {'width': 8}, 0)
    assert one['curve'] == {'bytes': [10, RUNG], 'bits': [80.0, 3000.0], 'flops': [1000.0, 100000.0]}
    assert one['ckpts'] == [{'bytes': 0, 'url': 'https://somewhere/0.pt'}]
    assert result['rungs'] == [{'bytes': RUNG, 'bits': 500.0}, {'bytes': 10 * RUNG}]


def test_a_point_is_per_byte_at_the_rung(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    [p] = points(tmp_path)
    assert (p['bits_per_byte'], p['flops_per_byte'], p['seeds'], p['frontier']) == (3.0, 100.0, 1, True)
    assert points(tmp_path, 10 * RUNG) == []                               # it did not get to the second rung


def test_the_frontier_is_the_points_nothing_beats(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    run(tmp_path, 'a', 'small', bits=2.0, flops=900.0)
    run(tmp_path, 'b', 'tiny', bits=3.5, flops=200.0)                      # a's tiny is cheaper and better
    run(tmp_path, 'b', 'same', bits=3.0, flops=100.0)                      # a tie beats neither
    got = {(p['submission'], p['config']): p['frontier'] for p in points(tmp_path)}
    assert got == {('a', 'tiny'): True, ('a', 'small'): True, ('b', 'tiny'): False, ('b', 'same'): True}
    assert [p['flops_per_byte'] for p in points(tmp_path)] == [100.0, 100.0, 200.0, 900.0]


def test_seeds_of_one_config_are_one_point_at_their_mean(tmp_path: Path) -> None:
    dataset(tmp_path)
    ids = [run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0, seed=0), run(tmp_path, 'a', 'tiny', 4.0, 100.0, seed=1)]
    [p] = points(tmp_path)
    assert (p['bits_per_byte'], p['seeds'], sorted(p['runs'])) == (3.5, 2, sorted(ids))


def test_a_run_with_a_parent_is_listed_but_not_ranked(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=1.0, flops=1.0, parent={'run': 'p', 'bytes': 0})
    assert points(tmp_path) == [] and len(report.report(tmp_path)['toy']['runs']) == 1


def test_a_score_that_is_not_a_number_is_no_point_and_still_valid_json(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=float('nan'), flops=100.0)
    assert points(tmp_path) == []
    report.write(report.report(tmp_path), tmp_path / 'site')
    text = (tmp_path / 'site' / 'results' / 'toy.json').read_text()
    assert 'NaN' not in text and json.loads(text)['runs'][0]['curve']['bits'] == [80.0, None]


def test_the_files_written_are_an_index_and_one_per_dataset_with_runs(tmp_path: Path) -> None:
    dataset(tmp_path)
    dataset(tmp_path, 'empty')
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    results = report.report(tmp_path)
    report.write(results, tmp_path / 'site')
    folder = tmp_path / 'site' / 'results'
    assert sorted(f.name for f in folder.iterdir()) == ['index.json', 'toy.json']
    assert json.loads((folder / 'index.json').read_text()) == {'format': report.FORMAT, 'datasets': [
        {'name': 'toy', 'file': 'toy.json', 'rungs': [RUNG, 10 * RUNG], 'runs': 1}]}
    assert json.loads((folder / 'toy.json').read_text()) == results['toy']
    assert '* 3.0000' in report.table(results) and 'a, tiny' in report.table(results)


def test_a_run_on_a_dataset_without_a_file_is_refused(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0, dataset='gone')
    with pytest.raises(ValueError, match='gone'):
        report.report(tmp_path)


def test_it_needs_no_pytorch() -> None:
    assert 'torch' not in Path(report.__file__).read_text().replace('PyTorch', '')


def test_a_run_that_diverged_says_so_and_has_no_point_past_it(tmp_path: Path) -> None:
    dataset(tmp_path)
    identity = run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    with open(tmp_path / 'submissions' / 'a' / 'runs' / identity / 'log.jsonl', 'a') as f:
        f.write(json.dumps({'diverged': {'bytes': 1500}}) + '\n')
    run(tmp_path, 'b', 'tiny', bits=3.0, flops=100.0)
    results = report.report(tmp_path)
    assert [r['diverged'] for r in results['toy']['runs']] == [1500, None]
    assert len(points(tmp_path)) == 2 and points(tmp_path, 10 * RUNG) == []
    assert f'diverged after 1.5 kB: submissions/a/runs/{identity}' in report.table(results)


def test_a_point_says_how_many_of_its_seeds_diverged_before_the_rung(tmp_path: Path) -> None:
    dataset(tmp_path)
    identity = run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0, seed=0)   # reaches the first rung, then diverges
    with open(tmp_path / 'submissions' / 'a' / 'runs' / identity / 'log.jsonl', 'a') as f:
        f.write(json.dumps({'diverged': {'bytes': 1500}}) + '\n')
    run(tmp_path, 'a', 'tiny', bits=2.0, flops=100.0, seed=1, end=10 * RUNG)
    [early], [late] = points(tmp_path), points(tmp_path, 10 * RUNG)
    assert (early['seeds'], early['diverged']) == (1, 0)                   # it had not diverged yet
    assert (late['seeds'], late['diverged'], late['bits_per_byte']) == (1, 1, 2.0)


def test_references_are_listed_with_the_dataset_and_are_not_points(tmp_path: Path) -> None:
    human = reference(name='human', kind='human', bytes=None, bits_per_byte=[0.6, 1.3], flops_per_byte=[1e12, 1e16])
    dataset(tmp_path, references=[reference(), human])
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0, end=10 * RUNG)
    result = report.report(tmp_path)['toy']
    assert result['references'] == [
        {'name': 'zip', 'kind': 'compressor', 'bytes': RUNG, 'bits_per_byte': 2.5, 'flops_per_byte': None,
         'note': 'a note of two lines', 'source': 'https://somewhere'},
        {'name': 'human', 'kind': 'human', 'bytes': None, 'bits_per_byte': [0.6, 1.3],
         'flops_per_byte': [1e12, 1e16], 'note': 'a note of two lines', 'source': 'https://somewhere'}]
    assert len(points(tmp_path, 10 * RUNG)) == 1                           # the run alone: a reference is no point
    assert [r['name'] for r in report.references_at(result, RUNG)] == ['human', 'zip']        # fewest bits first
    assert [r['name'] for r in report.references_at(result, 10 * RUNG)] == ['human']         # one with no rung: at all
    text = report.table({'toy': result})
    assert '0.6 to 1.3  1e+12 to 1e+16  reference (human): human' in text
    assert 'reference (compressor): zip' not in text                       # its rung has no point, so is not printed


def test_a_dataset_without_references_has_none(tmp_path: Path) -> None:
    dataset(tmp_path)
    run(tmp_path, 'a', 'tiny', bits=3.0, flops=100.0)
    assert report.report(tmp_path)['toy']['references'] == []


@pytest.mark.parametrize('wrong, said', [
    ({'kind': 'guess'}, 'kind'), ({'bytes': 7}, 'not a rung'), ({'byte': RUNG}, 'has byte; a reference has'),
    ({'bits_per_byte': [2.0, 1.0]}, 'low and a high'), ({'bits_per_byte': 'two'}, 'low and a high'),
    ({'flops_per_byte': float('inf')}, 'low and a high')])
def test_a_reference_that_is_not_in_order_is_refused(tmp_path: Path, wrong: dict[str, Any], said: str) -> None:
    dataset(tmp_path, references=[reference(**wrong)])
    with pytest.raises(ValueError, match=said):
        report.report(tmp_path)


def test_a_reference_must_say_where_it_is_from(tmp_path: Path) -> None:
    entry = reference()
    del entry['source']
    dataset(tmp_path, references=[entry])
    with pytest.raises(ValueError, match='no source'):
        report.report(tmp_path)
