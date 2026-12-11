"""A checkpoint: what a run needs to be carried on from where it stopped, instead of being run again from byte 0.

It holds the algorithm's state (its state_dict), the bytes done and their bits, and the state of the random number
generators, so the run goes on exactly as if it had never stopped. A checkpoint is a cache, not a record: it is kept
outside git (ckpts/<run identity>.pt), one per run, the latest; losing it costs time, not results.

It is read with weights_only, which takes tensors, numbers, strings and lists, tuples and dicts of them, and runs no
code: a checkpoint may come from somewhere else. What the run folder keeps, and git with it, is checkpoint.yaml: the
bytes the checkpoint stands at and the sha256 of its file, so a checkpoint that is not the one the run made is refused.
"""
import hashlib
import os
import random
from pathlib import Path
import torch
import yaml
from torch import Tensor
from harness.api import Resumable


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with open(file, 'rb') as f:
        for part in iter(lambda: f.read(1 << 22), b''):
            h.update(part)
    return h.hexdigest()


def save(file: Path, note: Path, identity: str, algo: Resumable, done: int, total: Tensor) -> None:
    """Write the checkpoint of run `identity` at `done` bytes to file, and what it is to note (checkpoint.yaml)."""
    file.parent.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    state = dict(identity=identity, done=done, total=total.cpu(), algo=algo.state_dict(),
                 torch_rng=torch.get_rng_state(), cuda_rng=cuda, python_rng=random.getstate())
    tmp = file.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, file)                                                  # whole, or the one before
    note.write_text(yaml.safe_dump(dict(bytes=done, sha256=sha256(file)), sort_keys=False))


def load(file: Path, note: Path, identity: str, algo: Resumable) -> tuple[int, Tensor]:
    """Put algo and the random number generators where the checkpoint left them; returns the bytes done and their
    bits. The file must be the one the run folder's note describes."""
    expected = yaml.safe_load(note.read_text()) if note.exists() else None
    if expected is None or sha256(file) != expected['sha256']:
        raise ValueError(f'{file} is not the checkpoint {note} describes; remove it to run again from the first byte')
    state = torch.load(file, weights_only=True)
    if state['identity'] != identity or state['done'] != expected['bytes']:
        raise ValueError(f'{file} is a checkpoint of another run')
    algo.load_state_dict(state['algo'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    version, internal, gauss = state['python_rng']
    random.setstate((version, tuple(internal), gauss))
    return state['done'], state['total']
