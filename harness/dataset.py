"""A dataset: one stream of raw bytes, read from byte 0, and its rungs (datasets/<name>.yaml).

The yaml says what the bytes must be, not where they are: each rung carries the sha256 of the stream up to it. A file
is accepted for a run if its bytes up to the rung that covers the run have that hash, whatever the file is called and
however much longer it is. So enwik8 serves every run on enwik9 up to its own length.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
import torch
import yaml
from torch import Tensor
from harness.points import log_points


@dataclass(frozen=True)
class Rung:
    bytes: int                                                             # the stream up to here
    sha256: str                                                            # of those bytes


@dataclass(frozen=True)
class Dataset:
    name: str
    source: str                                                            # where the stream comes from
    rungs: tuple[Rung, ...]                                                # in rising order

    def points(self) -> list[int]:
        """The byte counts at which every run on this dataset is logged."""
        return log_points([r.bytes for r in self.rungs])

    def covering(self, end: int) -> Rung:
        """The first rung of at least `end` bytes: the one a run to `end` is checked against."""
        for rung in self.rungs:
            if rung.bytes >= end:
                return rung
        raise ValueError(f'{self.name} has no rung of {end} bytes or more (its last is {self.rungs[-1].bytes})')


def read(path: Path) -> Dataset:
    """The dataset a yaml file describes."""
    with open(path) as f:
        d = yaml.safe_load(f)
    rungs = tuple(Rung(bytes=int(r['bytes']), sha256=str(r['sha256'])) for r in d['rungs'])
    if not rungs or any(a.bytes >= b.bytes for a, b in zip(rungs, rungs[1:])):
        raise ValueError(f'{path}: rungs must be given, in rising order')
    return Dataset(name=str(d['name']), source=str(d['source']), rungs=rungs)


def load(dataset: Dataset, file: Path, end: int, device: str) -> Tensor:
    """The first `end` bytes of the dataset, from file, on device (uint8). The file is checked first: its bytes up to
    the rung covering `end` must have that rung's hash."""
    rung = dataset.covering(end)
    stream = bytearray(rung.bytes)
    with open(file, 'rb') as f:
        got = f.readinto(stream)
    if got < rung.bytes:
        raise ValueError(f'{file} has {got} bytes; a run of {end} bytes on {dataset.name} is checked against the '
                         f'first {rung.bytes}')
    if hashlib.sha256(stream).hexdigest() != rung.sha256:
        raise ValueError(f'{file} is not {dataset.name}: its first {rung.bytes} bytes do not have the hash recorded')
    return torch.frombuffer(stream, dtype=torch.uint8)[:end].clone().to(device)
