"""Scoring and cost accounting. Only train.py calls these; an algorithm never scores itself.

area: the sum, over every byte predicted so far, of -log2 P(byte), each taken before the byte was learned from
(prequential code length, in bits). Dividing by the bytes gives bits per byte.
"""
import math
import torch.nn.functional as F


def bits(logits, y):
    """Total code length of the targets y (n,) under logits (n, 256), in bits."""
    return F.cross_entropy(logits.double(), y, reduction='sum').item() / math.log(2)


class Meter:
    """Running totals of one run: bytes scored, area (bits), FLOPs, updates; and the window since the last log line."""

    def __init__(self, cost):
        self.cost = cost
        self.bytes = self.updates = 0
        self.area = self.flops = 0.0
        self.win_bytes, self.win_bits = 0, 0.0

    def add(self, n, b):
        self.bytes += n
        self.area += b
        self.updates += 1
        self.flops += self.cost['flops_per_update']
        self.win_bytes += n
        self.win_bits += b

    def line(self, wall):
        out = dict(bytes=self.bytes, area_bits=self.area, bpb=self.area / max(self.bytes, 1),
                   bpb_window=self.win_bits / max(self.win_bytes, 1), flops=self.flops, updates=self.updates,
                   pred_memory=self.cost['pred_memory'], learn_memory=self.cost['learn_memory'], wall=round(wall, 3))
        self.win_bytes, self.win_bits = 0, 0.0
        return out

    def state_dict(self):
        return dict(bytes=self.bytes, area=self.area, flops=self.flops, updates=self.updates,
                    win_bytes=self.win_bytes, win_bits=self.win_bits)

    def load_state_dict(self, d):
        self.__dict__.update(d)
