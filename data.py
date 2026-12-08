"""The one stream: a flat file of bytes, read once, in order.

stream.get(pos, n) returns the n inputs x = bytes[pos : pos+n] and their targets y = bytes[pos+1 : pos+n+1]. Byte number
`start` is only ever an input; every later byte is a target exactly once.
"""
import json, os
import numpy as np
import torch

V = 256  # vocabulary: raw bytes


class Stream:
    """Bytes start .. end are loaded once onto `device` (as uint8), so an update copies nothing from the host."""

    def __init__(self, name, root='data', start=0, end=None, device='cpu'):
        folder = os.path.join(root, name)
        with open(os.path.join(folder, 'meta.json')) as f:
            self.meta = json.load(f)
        self.path = os.path.join(folder, name + '.bin')
        file = np.memmap(self.path, dtype=np.uint8, mode='r')
        self.start = start
        self.end = len(file) if end is None else min(end, len(file))
        self.bytes = torch.from_numpy(np.array(file[start:self.end])).to(device)

    def get(self, pos, n):
        """x, y: (n,) int64. Requires pos + n + 1 <= end."""
        assert self.start <= pos and pos + n + 1 <= self.end, (pos, n, self.end)
        chunk = self.bytes[pos - self.start:pos - self.start + n + 1].long()
        return chunk[:-1], chunk[1:]
