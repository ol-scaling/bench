"""The one stream: any file, read as raw bytes, once, in order. No preparation and no tokenizer: data=<path> is the file.

stream.get(pos, n) returns the n inputs x = bytes[pos : pos+n] and their targets y = bytes[pos+1 : pos+n+1]. Byte number
`start` is only ever an input; every later byte is a target exactly once.
"""
import hashlib, os
import numpy as np
import torch

V = 256  # vocabulary: raw bytes


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


class Stream:
    """The file at `path`. Bytes start .. end are loaded once onto `device` (as uint8), so an update copies nothing from
    the host. name (the file's name) and sha256 (of the whole file) go into run.yaml: they say which data a run read."""

    def __init__(self, path, start=0, end=None, device='cpu'):
        self.path, self.name, self.sha256 = path, os.path.basename(path), sha256(path)
        file = np.memmap(path, dtype=np.uint8, mode='r')
        self.start = start
        self.end = len(file) if end is None else min(end, len(file))
        self.bytes = torch.from_numpy(np.array(file[start:self.end])).to(device)

    def get(self, pos, n):
        """x, y: (n,) int64. Requires pos + n + 1 <= end."""
        assert self.start <= pos and pos + n + 1 <= self.end, (pos, n, self.end)
        chunk = self.bytes[pos - self.start:pos - self.start + n + 1].long()
        return chunk[:-1], chunk[1:]
