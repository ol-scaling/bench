"""The one loop: hand a stream to a submission a byte at a time, and score every prediction before its byte is given.

For each byte the submission predicts (predict) and is then given the byte (learn). It never holds a byte it has yet to
predict, so a prediction cannot use its own answer. The harness does the scoring, so the log is written at exact byte
counts (harness/points.py).

What a log line counts, after `bytes` bytes of the stream:

    bits      the length of a code for those bytes: -log2 of the probability the submission gave each one before
              seeing it, added up
    flops     the FLOPs spent on them: the FLOPs per byte the submission reports, times the bytes

The harness keeps its own work per byte small: it copies each prediction as it is made (so nothing the submission does
later can change it), and works out code lengths a block of bytes at a time. It waits for the device once a block.

A run that diverges is stopped. A code length that is infinite or not a number can never be made up for: the total
stays so for good. So at the first byte with one the loop raises Diverged, having written the log points before it.

Blocks start at multiples of BLOCK bytes of the stream, and a run is carried on only from the end of one. So the bytes
are added up in the same groups whether a run goes straight through or stops and goes on, and the log is the same to
the last digit.
"""
import math
from collections.abc import Callable
from typing import Optional
import torch
import torch.nn.functional as F
from torch import Tensor
from harness.api import Algorithm, Line

BLOCK: int = 1024                                                          # bytes scored at a time
VALUES: int = 256                                                          # what a byte may be


def bits(logits: Tensor, y: Tensor) -> Tensor:
    """The code length of each byte in y (n,) under logits (n, 256), in bits: (n,), float64."""
    return F.cross_entropy(logits.double(), y, reduction='none') / math.log(2)


class Diverged(Exception):
    """A byte was given a code length that is infinite or not a number. bytes: how many were scored before it."""
    def __init__(self, scored: int) -> None:
        super().__init__(f'the code length of byte {scored + 1} is infinite or not a number')
        self.bytes: int = scored


def run(algo: Algorithm, data: Tensor, points: list[int], write: Callable[[Line], None], done: int = 0,
        total: Optional[Tensor] = None, after_block: Optional[Callable[[int, Tensor], None]] = None,
        before_block: Optional[Callable[[int], None]] = None) -> None:
    """Run algo over data, calling write(line) at each log point.

    algo: a submission's algorithm (harness/api.py). data: the stream up to the run's end, a uint8 tensor.
    points: byte counts in rising order; those past the end of data are left out.
    done, total: to carry a run on, the bytes algo has learned already (a multiple of BLOCK) and their bits.
    after_block(done, total): called at the end of every block, where a run may be carried on from.
    Raises Diverged at the first byte whose code length is not a finite number; its block has no after_block.
    before_block(start): called before every block, with the byte it starts at.
    """
    if done % BLOCK:
        raise ValueError(f'a run is carried on from a multiple of {BLOCK} bytes, not {done}')
    flops_per_byte = algo.cost()['flops_per_byte']
    points = [p for p in points if done < p <= len(data)]
    total = torch.zeros((), dtype=torch.float64) if total is None else total
    total = total.to(data.device)                                          # bits so far, kept on the device
    predictions = torch.empty(BLOCK, VALUES, dtype=torch.float64, device=data.device)
    for start in range(done, len(data), BLOCK):
        if before_block is not None:
            before_block(start)
        block = data[start:start + BLOCK].long()
        for i, byte in enumerate(block):
            logits = algo.predict()
            if logits.shape != (VALUES,):
                raise ValueError(f'predict must return logits of shape ({VALUES},), not {tuple(logits.shape)}')
            predictions[i].copy_(logits)                                   # fixed now, before the byte is given
            algo.learn(byte)
        per_byte = bits(predictions[:len(block)], block)
        finite = torch.isfinite(per_byte)
        good = len(block) if bool(finite.all()) else int((~finite).nonzero()[0])     # bytes before the first bad one
        while points and points[0] <= start + good:
            p = points.pop(0)
            write(Line(bytes=p, bits=float(total + per_byte[:p - start].sum()), flops=flops_per_byte * p))
        if good < len(block):
            raise Diverged(start + good)
        total = total + per_byte.sum()
        if after_block is not None:
            after_block(start + len(block), total)
