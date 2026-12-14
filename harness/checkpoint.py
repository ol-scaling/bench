"""A checkpoint: what a run needs to be carried on from where it stopped, instead of being run again from byte 0.

It holds the algorithm's state (its state_dict), the bytes done and their bits, and the state of the random number
generators, so the run goes on exactly as if it had never stopped. A checkpoint is a cache, not a record: it is kept
outside git (ckpts/<run identity>-<bytes>.pt); losing it costs time, not results.

It is read with weights_only, which takes tensors, numbers, strings and lists, tuples and dicts of them, and runs no
code: a checkpoint may come from somewhere else. What the run folder keeps, and git with it, is a line in the run's
log for each checkpoint: the bytes it stands at and the sha256 of its file, so a file that is not the one the run
made is refused.
"""
import hashlib
import os
import random
from pathlib import Path
from typing import Optional
import torch
from torch import Tensor
from harness import guard
from harness.api import Resumable
from harness.vocabulary import Vocabulary


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with open(file, 'rb') as f:
        for part in iter(lambda: f.read(1 << 22), b''):
            h.update(part)
    return h.hexdigest()


def save(file: Path, identity: str, algo: Resumable, done: int, total: Tensor,
         vocabulary: Optional[Vocabulary] = None) -> str:
    """Write the checkpoint of run `identity` at `done` bytes to file; returns the file's sha256. vocabulary: the
    tokens of an algorithm that works in tokens, which the harness keeps."""
    file.parent.mkdir(parents=True, exist_ok=True)
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    with guard.watch():
        held = algo.state_dict()
    state = dict(identity=identity, done=done, total=total.cpu(), algo=held,
                 torch_rng=torch.get_rng_state(), cuda_rng=cuda, python_rng=random.getstate())
    if vocabulary is not None:
        state['vocabulary'] = vocabulary.state_dict()
    tmp = file.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, file)                                                  # whole, or the one before
    return sha256(file)


def load(file: Path, expected: str, identity: str, algo: Resumable,
         vocabulary: Optional[Vocabulary] = None) -> tuple[int, Tensor]:
    """Put algo, its tokens if it works in tokens, and the random number generators where the checkpoint left them;
    returns the bytes done and their bits. expected: the sha256 the run's log gives for this file."""
    if sha256(file) != expected:
        raise ValueError(f'{file} is not the checkpoint the run\'s log describes; remove it to run again from an '
                         'earlier one, or from the first byte')
    state = torch.load(file, weights_only=True)
    if state['identity'] != identity:
        raise ValueError(f'{file} is a checkpoint of another run')
    with guard.watch():
        algo.load_state_dict(state['algo'])
    if vocabulary is not None:
        vocabulary.load_state_dict(state['vocabulary'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    version, internal, gauss = state['python_rng']
    random.setstate((version, tuple(internal), gauss))
    return state['done'], state['total']
