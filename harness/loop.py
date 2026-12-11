"""The one loop: hand a stream to a submission a byte at a time, and score every prediction before its byte is given.

For each byte the submission predicts (predict) and is then given the byte (learn). It never holds a byte it has yet to
predict, so a prediction cannot use its own answer. The harness does the scoring, so the log is written at exact byte
counts (harness/points.py).

What a log line counts, after `bytes` bytes of the stream:

    bits      the length of a code for those bytes: -log2 of the probability the submission gave each one before
              seeing it, added up
    flops     the FLOPs spent on them: the FLOPs per byte the submission reports, times the bytes

The harness keeps its own work per byte small: it copies each prediction as it is made (so nothing the submission does
later can change it), and works out code lengths a block of bytes at a time. It waits for the device only to write a
line.
"""
import math
from collections.abc import Callable
import torch
import torch.nn.functional as F
from torch import Tensor
from harness.api import Algorithm, Line

BLOCK: int = 1024                                                          # bytes scored at a time
VALUES: int = 256                                                          # what a byte may be


def bits(logits: Tensor, y: Tensor) -> Tensor:
    """The code length of each byte in y (n,) under logits (n, 256), in bits: (n,), float64."""
    return F.cross_entropy(logits.double(), y, reduction='none') / math.log(2)


def run(algo: Algorithm, data: Tensor, points: list[int], write: Callable[[Line], None]) -> None:
    """Run algo over data, calling write(line) at each log point.

    algo: a submission's algorithm (harness/api.py). data: the stream up to the run's end, a uint8 tensor.
    points: byte counts in rising order; those past the end of data are left out.
    """
    flops_per_byte = algo.cost()['flops_per_byte']
    points = [p for p in points if p <= len(data)]
    total = torch.zeros((), dtype=torch.float64, device=data.device)       # bits so far, kept on the device
    predictions = torch.empty(BLOCK, VALUES, dtype=torch.float64, device=data.device)
    for start in range(0, len(data), BLOCK):
        block = data[start:start + BLOCK].long()
        for i, byte in enumerate(block):
            logits = algo.predict()
            if logits.shape != (VALUES,):
                raise ValueError(f'predict must return logits of shape ({VALUES},), not {tuple(logits.shape)}')
            predictions[i].copy_(logits)                                   # fixed now, before the byte is given
            algo.learn(byte)
        per_byte = bits(predictions[:len(block)], block)
        while points and points[0] <= start + len(block):
            p = points.pop(0)
            write(Line(bytes=p, bits=float(total + per_byte[:p - start].sum()), flops=flops_per_byte * p))
        total = total + per_byte.sum()
