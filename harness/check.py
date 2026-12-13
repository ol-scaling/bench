"""The gate: what a submission passes before a scored run, on a short stretch of the real dataset with a real config.

    python -m harness.check submissions/<name> <config> <dataset> [--bytes 1e5] [--seed 0] [--device cpu] [--data FILE]

It runs the first --bytes of the stream four times, each on a copy of the submission in a temporary folder, so nothing
is written to the submission's runs/ and no checkpoint is kept. The first run is the one the others are held against:

    runs          it gets to the end: it builds, predicts and learns, and does not diverge
    determinism   a second run from scratch gives the same log, to the last digit
    resume        a run stopped half way and carried on from its checkpoint gives the same log; not applicable to a
                  submission without state_dict and load_state_dict, whose runs are done again from byte 0
    flops         a run with FLOPs counted (harness/flops.py) gives the same log, and the count is not far above
                  what the submission reports. This run is always on the CPU, where every step is seen: on a GPU a
                  submission may play back steps it recorded (a CUDA graph), which the counter cannot look into.
                  With --device a GPU it is therefore over a shorter stretch, and its log, the arithmetic of
                  another device, is not held against the first run's

One line is printed for each, and the command fails if any check did. A stretch as short as this shows what repeats
every so many bytes; it does not show a cost that grows with the stream.
"""
import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from harness import flops, loop
from harness.run import REPO, count, execute

STRETCH: int = 100_000                                                     # bytes of the stream a check runs over
COUNTED: int = 16 * loop.BLOCK                                             # at most, where the count is not on --device


@dataclass(frozen=True)
class Result:
    name: str
    passed: Optional[bool]                                                 # None: the check does not apply
    detail: str


def events(run_dir: Path) -> list[dict[str, Any]]:
    """Every line of a run's log."""
    return [json.loads(line) for line in (run_dir / 'log.jsonl').read_text().splitlines()]


def scores(run_dir: Path) -> list[dict[str, Any]]:
    """The score lines of a run's log."""
    return [e for e in events(run_dir) if 'bytes' in e]


def differs(got: list[dict[str, Any]], want: list[dict[str, Any]]) -> str:
    """Where two logs part, in words; empty if they are the same."""
    for a, b in zip(got, want):
        if a != b:
            return f"at {b['bytes']} bytes the log has {a['bits']!r} bits where the first run has {b['bits']!r}"
    return '' if len(got) == len(want) else f'the log has {len(got)} lines where the first run has {len(want)}'


def attempt(folder: Path, config: str, dataset_file: Path, data_file: Path, seed: int, device: str, place: Path,
            ends: list[int], count_flops: bool = False) -> tuple[Optional[Path], str]:
    """A run of a copy of the submission made in `place`, in one sitting to each of `ends`. Returns its run folder;
    or None and what the run command said, where it stopped the run."""
    copy = place / folder.name                                             # the same name: it is in the recipe
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns('runs', '__pycache__'))
    run_dir = None
    try:
        for end in ends:
            run_dir = execute(copy, config, dataset_file, data_file, end, seed, device, place / 'ckpts',
                              count_flops=count_flops)
    except SystemExit as stop:
        return None, str(stop.code)
    return run_dir, ''


def check(folder: Path, config: str, dataset_file: Path, data_file: Path, stretch: int = STRETCH, seed: int = 0,
          device: str = 'cpu') -> list[Result]:
    """The checks of a submission's config over the first `stretch` bytes of a dataset, in the module's order. If
    the first run does not get to the end, that is the only result."""
    folder = Path(folder).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        def run(name: str, ends: list[int], count_flops: bool = False, on: str = device) -> tuple[Optional[Path], str]:
            return attempt(folder, config, dataset_file, data_file, seed, on, Path(tmp) / name, ends, count_flops)

        first, why = run('first', [stretch])
        if first is None:
            return [Result('runs', False, why)]
        want = scores(first)
        results = [Result('runs', True, f'{stretch} bytes, {want[-1]["bits"] / want[-1]["bytes"]:.4f} bits per byte')]

        again, why = run('again', [stretch])
        why = why or differs(scores(again), want) if again is not None else why
        results.append(Result('determinism', not why, why or 'a second run from scratch gave the same log'))

        if not any('ckpt' in e for e in events(first)):
            results.append(Result('resume', None, 'no state_dict and load_state_dict: runs are done again from byte 0'))
        else:
            half = stretch // 2 // loop.BLOCK * loop.BLOCK
            carried, why = run('carried', [stretch // 2, stretch])
            why = why or differs(scores(carried), want) if carried is not None else why
            results.append(Result('resume', not why, why or f'stopped and carried on from {half} bytes: the same log'))

        same = device == 'cpu'                                             # is the count on the device of the others?
        length = stretch if same else min(stretch, COUNTED)
        counted, why = run('counted', [length], count_flops=True, on='cpu')
        if counted is None:                                                # the count was far above the report
            results.append(Result('flops', False, why))
        elif same and differs(scores(counted), want):
            results.append(Result('flops', False, f'counting changed the run: {differs(scores(counted), want)}'))
        else:
            blocks = [(c['from'], c['to'], c['flops']) for c in
                      (e['counted'] for e in events(counted) if 'counted' in e)]
            rate, reported = flops.estimate(blocks, length, loop.BLOCK) or 0.0, want[-1]['flops'] / want[-1]['bytes']
            fine = rate <= flops.TOLERANCE * reported                      # a run waits for more blocks; this does not
            where = '' if same else f', on the CPU over {length} bytes'
            results.append(Result('flops', fine, f'reported {reported:.4g} FLOPs per byte, the harness counted '
                                                 f'{rate:.4g} ({rate / reported:.2f} times) over {len(blocks)} blocks'
                                                 + where
                                                 + ('' if fine else f': more than {flops.TOLERANCE} times as much')))
    return results


def main(argv: list[str]) -> bool:
    p = argparse.ArgumentParser(prog='python -m harness.check', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('submission', type=Path, help='the submission folder')
    p.add_argument('config', help='one of its configs, by name: configs/<config>.yaml')
    p.add_argument('dataset', help='a dataset, by name: datasets/<dataset>.yaml')
    p.add_argument('--bytes', type=count, default=STRETCH, help='bytes of the stream to check over')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu', help='cpu, cuda, cuda:1, ...')
    p.add_argument('--data', type=Path, help='the file of the stream; default: data/<dataset>')
    a = p.parse_args(argv)
    results = check(a.submission, a.config, REPO / 'datasets' / f'{a.dataset}.yaml',
                    a.data or REPO / 'data' / a.dataset, a.bytes, a.seed, a.device)
    for r in results:
        print(f"{r.name:<12} {'n/a ' if r.passed is None else 'ok  ' if r.passed else 'FAIL'}  {r.detail}")
    return all(r.passed is not False for r in results)


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1:]) else 1)
