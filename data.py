"""The one stream: a flat file of bytes, read once, in order.

stream.get(pos, n) returns the n inputs x = bytes[pos : pos+n] and their targets y = bytes[pos+1 : pos+n+1]. Byte number
`start` is only ever an input; every later byte is a target exactly once.
"""
import json, os
import numpy as np
import torch


class Stream:
    def __init__(self, name, root='data', start=0, end=None):
        folder = os.path.join(root, name)
        with open(os.path.join(folder, 'meta.json')) as f:
            self.meta = json.load(f)
        self.path = os.path.join(folder, name + '.bin')
        self.bytes = np.memmap(self.path, dtype=np.uint8, mode='r')
        self.start = start
        self.end = len(self.bytes) if end is None else min(end, len(self.bytes))

    def get(self, pos, n):
        """x, y: (n,) int64. Requires pos + n + 1 <= end."""
        assert self.start <= pos and pos + n + 1 <= self.end, (pos, n, self.end)
        chunk = torch.from_numpy(np.array(self.bytes[pos:pos + n + 1], dtype=np.int64))
        return chunk[:-1], chunk[1:]
