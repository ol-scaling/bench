"""A run: one submission, with one of its configs, on one dataset, from one seed.

    python -m harness.run submissions/<name> <config> <dataset> --end 1e6 [--seed 0] [--device cpu] [--data FILE]
                          [--replay] [--ckpts DIR] [--ckpt_minutes 30]

It writes submissions/<name>/runs/<run id>/:

    run.yaml          what the run is: the submission and its code's hash, the config and its values, the dataset, the
                      seed, the harness's version. Written once, when the run is first started, and never again: the
                      bytes checked and where it ran are those of that first start
    log.jsonl         a line at each of the dataset's log points up to the run's end (harness/loop.py: what it holds)
    checkpoint.yaml   the bytes the run's checkpoint stands at and its file's sha256 (harness/checkpoint.py)

A run is known by its identity: a hash of the submission's code, the config's values, the dataset's name, the seed
and the harness's version. Where it stops is not part of it. So running the same thing again, or further, is the same
run in the same folder, carried on:

    with a checkpoint   (the submission has state_dict and load_state_dict, and ckpts/<identity>.pt is there) from the
                        checkpoint: the lines up to it are kept as they are
    without, or with    from byte 0: each line is checked against the one already in the log
    --replay

Either way the lines past the old end are added, and a line that differs from the log stops the run: it is not the one
in the folder (code that is not deterministic, or another machine). A checkpoint is written at the last block of the
run and every --ckpt_minutes on the way.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional, cast
import torch
import yaml
from torch import Tensor
from harness import VERSION, checkpoint, dataset, loop, submission
from harness.api import Line, Resumable

REPO: Path = Path(__file__).parent.parent


def identity(code: str, config: dict[str, Any], dataset_name: str, seed: int) -> str:
    """The hash that names a run: what it is, and nothing about where it stops or where it ran."""
    what = dict(code=code, config=config, dataset=dataset_name, seed=seed, harness=VERSION)
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    """The same draws every time: a submission takes its randomness from torch or random, and does not seed them."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')            # what CUDA needs to be deterministic
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    random.seed(seed)


def execute(folder: Path, config_name: str, dataset_file: Path, data_file: Path, end: int, seed: int, device: str,
            ckpts: Path, ckpt_minutes: float = 30.0, replay: bool = False) -> Path:
    """Run the submission in folder to `end` bytes; returns the run's folder. ckpts: the folder of checkpoints.
    replay: from byte 0 even where there is a checkpoint."""
    sub = submission.load(folder)
    config = sub.config(config_name)
    ds = dataset.read(dataset_file)
    data = dataset.load(ds, data_file, end, device)
    run_id = identity(sub.code, config, ds.name, seed)
    run_dir = sub.folder / 'runs' / f'{ds.name}-{config_name}-s{seed}-{run_id[:8]}'
    log_file = run_dir / 'log.jsonl'
    seed_everything(seed)
    algo = sub.build(device, config)                                       # before anything is written
    rung = ds.covering(end)
    if not (run_dir / 'run.yaml').exists():                                # written once: a run carried on leaves it
        run_dir.mkdir(parents=True, exist_ok=True)
        gpu = torch.cuda.get_device_name(device) if device.startswith('cuda') else None
        (run_dir / 'run.yaml').write_text(yaml.safe_dump(dict(
            identity=run_id, harness=VERSION, seed=seed,
            submission=dict(name=sub.name, code=sub.code),
            config=dict(name=config_name, values=config),
            dataset=dict(name=ds.name, checked=dict(bytes=rung.bytes, sha256=rung.sha256)),
            cost=dict(algo.cost()),
            environment=dict(python=platform.python_version(), torch=str(torch.__version__), device=device, gpu=gpu,
                             platform=platform.platform()),
        ), sort_keys=False))
    old: list[Line] = [json.loads(l) for l in log_file.read_text().splitlines()] if log_file.exists() else []
    ckpt_file, note = ckpts / f'{run_id}.pt', run_dir / 'checkpoint.yaml'
    can_resume = hasattr(algo, 'state_dict') and hasattr(algo, 'load_state_dict')
    resumable: Optional[Resumable] = cast(Resumable, algo) if can_resume else None
    done: int = 0
    total: Optional[Tensor] = None
    if resumable is not None and ckpt_file.exists() and not replay:
        done, total = checkpoint.load(ckpt_file, note, run_id, resumable)
        if done > end:
            return run_dir                                                 # the run has been further than this already
    written = sum(l['bytes'] <= done for l in old)                         # the lines the checkpoint stands for
    last, saved = end // loop.BLOCK * loop.BLOCK, time.time()              # last: where the run can be carried on from

    def after_block(at: int, bits: Tensor) -> None:
        nonlocal saved
        due = at == last or (at < last and time.time() - saved >= 60 * ckpt_minutes)   # never the part block at the end
        if resumable is not None and due:
            checkpoint.save(ckpt_file, note, run_id, resumable, at, bits)
            saved = time.time()

    def write(line: Line) -> None:
        nonlocal written
        if written < len(old):
            if line != old[written]:
                sys.exit(f"{run_dir}: this is not the run in the folder. At {line['bytes']} bytes the log has "
                         f"{old[written]} and this run gives {line}")
        else:
            with open(log_file, 'a') as f:
                f.write(json.dumps(line) + '\n')
        written += 1

    loop.run(algo, data, ds.points(), write, done, total, after_block)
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
    a = p.parse_args(argv)
    return execute(a.submission, a.config, REPO / 'datasets' / f'{a.dataset}.yaml', a.data or REPO / 'data' / a.dataset,
                   a.end, a.seed, a.device, a.ckpts, a.ckpt_minutes, a.replay)


if __name__ == '__main__':
    print(main(sys.argv[1:]))
