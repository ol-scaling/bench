"""A run: one submission, with one of its configs, on one dataset, from one seed.

    python -m harness.run submissions/<name> <config> <dataset> --end 1e6 [--seed 0] [--device cpu] [--data FILE]
                          [--replay] [--ckpts DIR] [--ckpt_minutes 30] [--push HF_REPO] [--pull]
                          [--count_flops]

It writes submissions/<name>/runs/<run id>/, two files:

    run.yaml    the recipe, what the run is: the submission and its code's hash, the config and its values, the
                dataset, the seed, the harness's version. Written once, when the run is first started, never again
    log.jsonl   what happened, only ever added to. Five kinds of line:
                  {"diverged": {"bytes"}}      the run ended: a byte after those was given a code length that is
                                               not a finite number (harness/loop.py). Such a run is not started again
                  {"bytes", "bits", "flops"}   the score at a log point (harness/loop.py); up to the run's end
                  {"env": {...}}               where the lines after it were made: python, torch, device, threads.
                                               At the start, and again wherever that changes
                  {"counted": {"from", "to", "flops"}}  with --count_flops: the FLOPs the harness counted over
                                               those bytes, one block of a sample (harness/flops.py)
                  {"ckpt": {"bytes", "sha256"}}  a checkpoint was written: where it stands, and its file's hash;
                                               and again with "url" once it has been sent somewhere (--push)

A run is known by its identity: a hash of the submission's code, the config's values, the dataset's name, the seed
and the harness's version. Where it stops and where it runs are not part of it. So running the same thing again, or
further, is the same run in the same folder, carried on:

    with a checkpoint   (the submission has state_dict and load_state_dict, and the file of one of the log's ckpt
                        lines is in the folder of checkpoints) from the latest: the lines up to it are kept
    without, or with    from byte 0: each score line is checked against the one already in the log
    --replay

Either way the lines past the old end are added, and a score line that differs from the log stops the run: it is not
the one in the folder (code that is not deterministic, or another machine).

Checkpoints are ckpts/<identity>-<bytes>.pt, always at a multiple of 1024 bytes: at the last block of the run, at each
rung of the dataset (these are kept), and every --ckpt_minutes on the way (these go when a later one is written).

    --push <repo>   send the checkpoints at the end and at rungs to a Hugging Face model repo, in the background, as
                    <identity>/<bytes>.pt; also those of earlier sittings not sent yet (harness/remote.py)
    --pull          where no checkpoint is in the folder, fetch the latest the log gives an address for

    --count_flops   count the FLOPs of a sample of the blocks this sitting adds, to hold against the figure the
                    submission reports: into the log, a summary at the end, and the run stopped if, from its
                    first megabyte on, the count so far is far above the report. Off unless asked for: it is
                    for a check now and then, by a submission's author on a short run (the first ten blocks are
                    all counted) or by someone looking into a run.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, cast
import torch
import yaml
from torch import Tensor
from harness import VERSION, checkpoint, dataset, flops, guard, loop, remote, submission
from harness.api import Line, Resumable
from harness.vocabulary import Vocabulary

REPO: Path = Path(__file__).parent.parent
THREADS: int = 1                                                           # of a CPU, for PyTorch's arithmetic


def identity(code: str, config: dict[str, Any], dataset_name: str, seed: int) -> str:
    """The hash that names a run: what it is, and nothing about where it stops or where it ran."""
    what = dict(code=code, config=config, dataset=dataset_name, seed=seed, harness=VERSION)
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    """The same draws every time: a submission takes its randomness from torch or random, and does not seed them.
    And the same arithmetic: with more threads a sum is added up in another order, and comes out different in its last
    digits, so a run would match its log only where it had the same number of them."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')            # what CUDA needs to be deterministic
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    random.seed(seed)


def environment(device: str) -> dict[str, Any]:
    """Where a run is being made: what may change its numbers without changing what it is."""
    gpu = torch.cuda.get_device_name(device) if device.startswith('cuda') else None
    return dict(python=platform.python_version(), torch=str(torch.__version__), device=device, gpu=gpu,
                platform=platform.platform(), threads=torch.get_num_threads())


def execute(folder: Path, config_name: str, dataset_file: Path, data_file: Path, end: int, seed: int, device: str,
            ckpts: Path, ckpt_minutes: float = 30.0, replay: bool = False, push: Optional[str] = None,
            pull: bool = False, count_flops: bool = False) -> Path:
    """Run the submission in folder to `end` bytes; returns the run's folder. ckpts: the folder of checkpoints.
    replay: from byte 0 even where there is a checkpoint. push: the Hugging Face repo checkpoints are sent to.
    pull: fetch a checkpoint that is not in ckpts from the address the log gives. count_flops: count the FLOPs of a
    sample of blocks and hold them against the submission's own figure."""
    if push is not None:
        remote.check(push)
    pusher = remote.Pusher(push) if push is not None else None
    try:
        return carry_on(folder, config_name, dataset_file, data_file, end, seed, device, ckpts, ckpt_minutes, replay,
                        pusher, pull, count_flops)
    finally:
        if pusher is not None:
            pusher.close()                                                 # the last checkpoint is on its way


def carry_on(folder: Path, config_name: str, dataset_file: Path, data_file: Path, end: int, seed: int, device: str,
             ckpts: Path, ckpt_minutes: float, replay: bool, pusher: Optional[remote.Pusher], pull: bool,
             count_flops: bool) -> Path:
    guard.protect(REPO, data_file, ckpts, Path(folder).parent)             # what the submission's code may not open
    sub = submission.load(folder)
    config = sub.config(config_name)
    ds = dataset.read(dataset_file)
    data = dataset.load(ds, data_file, end, device)
    run_id = identity(sub.code, config, ds.name, seed)
    run_dir = sub.folder / 'runs' / f'{ds.name}-{config_name}-s{seed}-{run_id[:8]}'
    log_file = run_dir / 'log.jsonl'
    seed_everything(seed)
    algo = sub.build(device, config)                                       # before anything is written
    with guard.watch():
        cost = algo.cost()
    declared = getattr(algo, 'vocabulary', None)                           # one that works in tokens says how many
    if declared is not None and (not isinstance(declared, int) or isinstance(declared, bool)):
        sys.exit(f'{folder}: vocabulary must be a whole number, the most tokens there will be, not {declared!r}')
    tokens: Optional[Vocabulary] = None if declared is None else Vocabulary(declared)
    rung = ds.covering(end)
    if not (run_dir / 'run.yaml').exists():                                # written once: a run carried on leaves it
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / 'run.yaml').write_text(yaml.safe_dump(dict(
            identity=run_id, harness=VERSION, seed=seed,
            submission=dict(name=sub.name, code=sub.code),
            config=dict(name=config_name, values=config),
            dataset=dict(name=ds.name, checked=dict(bytes=rung.bytes, sha256=rung.sha256)),
            cost=dict(cost),
        ), sort_keys=False))
    lines = log_file.read_text().splitlines() if log_file.exists() else []
    events: list[dict[str, Any]] = [json.loads(l) for l in lines]
    old: list[Line] = [cast(Line, e) for e in events if 'bytes' in e]      # the score lines
    saved: dict[int, str] = {e['ckpt']['bytes']: e['ckpt']['sha256'] for e in events if 'ckpt' in e}
    urls: dict[int, str] = {e['ckpt']['bytes']: e['ckpt']['url'] for e in events
                            if 'url' in e.get('ckpt', {}) and e['ckpt']['sha256'] == saved[e['ckpt']['bytes']]}
    ended: Optional[int] = next((e['diverged']['bytes'] for e in events if 'diverged' in e), None)
    if ended is not None and end > ended and not replay:
        sys.exit(f'{run_dir}: this run diverged after {ended} bytes, and the same recipe would again. Another config '
                 'or seed is another run; --replay runs this one again from byte 0')
    lock = threading.Lock()                                                # the log is also written to after a send
    here = environment(device)
    logged_env: Optional[dict[str, Any]] = next((e['env'] for e in reversed(events) if 'env' in e), None)

    def append(event: dict[str, Any]) -> None:
        """Add a line to the log; before it, where it was made, if the log does not say so already."""
        nonlocal logged_env
        with lock, open(log_file, 'a') as f:
            if logged_env != here:
                f.write(json.dumps(dict(env=here)) + '\n')
                logged_env = here
            f.write(json.dumps(event) + '\n')

    def ckpt_file(at: int) -> Path:
        return ckpts / f'{run_id}-{at}.pt'

    def sent(at: int, digest: str, url: str) -> None:
        if saved.get(at) == digest:                                        # still the checkpoint there
            urls[at] = url
            append(dict(ckpt=dict(bytes=at, sha256=digest, url=url)))

    def send(at: int) -> None:
        if pusher is not None and at not in urls:
            pusher.push(ckpt_file(at), f'{run_id}/{at}.pt', at, saved[at])

    can_resume = hasattr(algo, 'state_dict') and hasattr(algo, 'load_state_dict')
    resumable: Optional[Resumable] = cast(Resumable, algo) if can_resume else None
    done: int = 0
    total: Optional[Tensor] = None
    if pusher is not None:
        pusher.sent = sent
    latest = max(saved, default=0)
    if pull and resumable is not None and not replay and latest in urls and not ckpt_file(latest).exists():
        try:
            remote.fetch(urls[latest], ckpt_file(latest))
        except OSError as error:
            print(f'the checkpoint at {latest} bytes could not be fetched from {urls[latest]}: {error}',
                  file=sys.stderr)
    held = [at for at in sorted(saved, reverse=True) if ckpt_file(at).exists()]      # latest first
    for at in held if resumable is not None else []:
        send(at)                                                           # those of earlier sittings, not sent yet
    if resumable is not None and held and not replay:
        if held[0] > end:
            return run_dir                                                 # the run has been further than this already
        done, total = checkpoint.load(ckpt_file(held[0]), saved[held[0]], run_id, resumable, tokens)
    written = sum(l['bytes'] <= done for l in old)                         # the lines the checkpoint stands for
    last, clock = end // loop.BLOCK * loop.BLOCK, time.time()              # last: where the run can be carried on from
    kept = {r.bytes // loop.BLOCK * loop.BLOCK for r in ds.rungs}          # the checkpoints at rungs stay

    def after_block(at: int, bits: Tensor) -> None:
        if meter.on:
            with guard.pause():
                record(at)
        due = at == last or at in kept or (at < last and time.time() - clock >= 60 * ckpt_minutes)
        if resumable is None or not due or at % loop.BLOCK:                # never the part block at the end
            return
        with guard.pause():
            keep(at, bits, resumable)

    def keep(at: int, bits: Tensor, resumable: Resumable) -> None:
        nonlocal clock
        digest = checkpoint.save(ckpt_file(at), run_id, resumable, at, bits, tokens)
        if saved.get(at) != digest:
            saved[at] = digest
            urls.pop(at, None)
            append(dict(ckpt=dict(bytes=at, sha256=digest)))
        if at == last or at in kept:
            send(at)
        for other in ckpts.glob(f'{run_id}-*.pt'):                         # the earlier ones not at a rung go
            earlier = int(other.stem.rsplit('-', 1)[1])
            if earlier < at and earlier not in kept:
                other.unlink()
        clock = time.time()

    reported = cost['flops_per_byte']
    counted: list[tuple[int, int, int]] = [(c['from'], c['to'], c['flops']) for c in
                                           (e['counted'] for e in events if 'counted' in e)]
    covered = old[-1]['bytes'] if old else 0                               # only what is new to the log is counted
    meter, sampler = flops.Meter(algo), flops.Sampler()

    def before_block(start: int) -> None:
        meter.on = count_flops and start >= covered and sampler.counts(start // loop.BLOCK)

    def record(at: int) -> None:
        """The block that ends at byte `at` was counted: into the log, and held against the reported figure."""
        start = (at - 1) // loop.BLOCK * loop.BLOCK
        counted.append((start, at, meter.take()))
        append(dict(counted={'from': start, 'to': at, 'flops': counted[-1][2]}))
        rate = flops.estimate(counted, at, loop.BLOCK)
        if rate is not None and at >= flops.FROM and rate > flops.TOLERANCE * reported:
            sys.exit(f'{run_dir}: the submission reports {reported:.4g} FLOPs per byte and the harness counted '
                     f'{rate:.4g} over the first {at} bytes ({len(counted)} blocks): more than {flops.TOLERANCE} '
                     'times as much')

    def write(line: Line) -> None:
        nonlocal written
        if written < len(old):
            if line != old[written]:
                sys.exit(f"{run_dir}: this is not the run in the folder. At {line['bytes']} bytes the log has "
                         f"{old[written]} and this run gives {line}")
        else:
            with guard.pause():
                append(dict(line))
        written += 1

    try:
        with guard.watch():
            loop.run(meter if count_flops else algo, data, ds.points(), write, done, total, after_block, before_block,
                     tokens)
    except loop.Diverged as stop:                                          # into the log, and the run ends here
        if ended != stop.bytes:
            append(dict(diverged=dict(bytes=stop.bytes)))
        sys.exit(f'{run_dir}: diverged: {stop}. The log ends there')
    rate = flops.estimate(counted, end, loop.BLOCK)
    if count_flops and rate is not None:
        print(f'FLOPs per byte: reported {reported:.4g}, counted {rate:.4g} ({rate / reported:.2f} times) over '
              f'{len(counted)} blocks of the first {end} bytes', file=sys.stderr)
    return run_dir


def count(text: str) -> int:
    """A whole number, which may be written like 1e6."""
    value = float(text)
    if not value.is_integer():
        raise argparse.ArgumentTypeError(f'not a whole number: {text}')
    return int(value)


def main(argv: list[str]) -> Path:
    p = argparse.ArgumentParser(prog='python -m harness.run', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('submission', type=Path, help='the submission folder')
    p.add_argument('config', help='one of its configs, by name: configs/<config>.yaml')
    p.add_argument('dataset', help='a dataset, by name: datasets/<dataset>.yaml')
    p.add_argument('--end', type=count, required=True, help='bytes of the stream to run to')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu', help='cpu, cuda, cuda:1, ...')
    p.add_argument('--data', type=Path, help='the file of the stream; default: data/<dataset>')
    p.add_argument('--ckpts', type=Path, default=REPO / 'ckpts', help='the folder of checkpoints')
    p.add_argument('--ckpt_minutes', type=float, default=30.0, help='also checkpoint after this long')
    p.add_argument('--replay', action='store_true', help='from byte 0, even where there is a checkpoint')
    p.add_argument('--push', metavar='HF_REPO', help='send checkpoints to this Hugging Face model repo (user/name)')
    p.add_argument('--pull', action='store_true', help='fetch a checkpoint that is missing from its address in the log')
    p.add_argument('--count_flops', action='store_true', help='count FLOPs on a sample of blocks, against the report')
    a = p.parse_args(argv)
    return execute(a.submission, a.config, REPO / 'datasets' / f'{a.dataset}.yaml', a.data or REPO / 'data' / a.dataset,
                   a.end, a.seed, a.device, a.ckpts, a.ckpt_minutes, a.replay, a.push, a.pull, a.count_flops)


if __name__ == '__main__':
    print(main(sys.argv[1:]))
