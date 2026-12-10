"""Scoring and cost accounting.

area: the sum, over every byte predicted so far, of -log2 P(byte), each taken before the byte was learned from
(prequential code length, in bits). Dividing by the bytes gives bits per byte.
"""
import math
import torch.nn.functional as F


def bits(logits, y):
    """Total code length of the targets y (n,) under logits (n, 256), in bits: a float64 tensor on their device, so
    scoring never waits for the device; Meter reads it out only when a line is logged."""
    return F.cross_entropy(logits.double(), y, reduction='sum') / math.log(2)


class Meter:
    """Running totals of one run: bytes scored, area (bits), FLOPs, updates; and the window since the last log line.
    Memory is not here: it is a function of the settings, recorded once in run.yaml under cost."""

    def __init__(self, flops_per_update):
        self.flops_per_update = flops_per_update
        self.bytes = self.updates = 0
        self.area = self.flops = 0.0
        self.win_bytes, self.win_bits = 0, 0.0

    def add(self, n, b):
        self.bytes += n
        self.area += b
        self.updates += 1
        self.flops += self.flops_per_update
        self.win_bytes += n
        self.win_bits += b

    def line(self, wall):
        area, win = float(self.area), float(self.win_bits)
        out = dict(bytes=self.bytes, area_bits=area, bpb=area / max(self.bytes, 1),
                   bpb_window=win / max(self.win_bytes, 1), flops=self.flops, updates=self.updates, wall=round(wall, 3))
        self.win_bytes, self.win_bits = 0, 0.0
        return out

    def state_dict(self):
        return dict(bytes=self.bytes, area=float(self.area), flops=self.flops, updates=self.updates,
                    win_bytes=self.win_bytes, win_bits=float(self.win_bits))

    def load_state_dict(self, d):
        self.__dict__.update(d)
