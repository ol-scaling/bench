"""The one loop: hand a stream to a submission, and score every prediction before its target is learned from.

Each update the submission says how many bytes it wants (next_n), predicts them from the bytes before (predict), and
only then is given them to learn from (learn). The harness does the scoring, byte by byte, so the log is written at
exact byte counts (harness/points.py) wherever they fall in an update.

What a log line counts, after `bytes` bytes of the stream:

    bits      the length of a code for those bytes: 8 for the first, which nothing predicts, then -log2 of the
              probability the submission gave each byte before seeing it
    flops     the FLOPs spent predicting and learning them: the FLOPs per update the submission reports, by the byte

A run reads only the bytes up to its end. When the last update would reach past it, the bytes that are missing are
given as zeros, their predictions are not scored, and the submission does not learn from that update.
"""
import math
from collections.abc import Callable
from typing import Optional
import torch
import torch.nn.functional as F
from torch import Tensor
from harness.api import Algorithm, Line

FIRST_BYTE_BITS: float = 8.0                                               # byte 0 has no prediction: 256 equal chances


def bits(logits: Tensor, y: Tensor) -> Tensor:
    """The code length of each target in y (n,) under logits (n, 256), in bits: (n,), float64."""
    return F.cross_entropy(logits.double(), y, reduction='none') / math.log(2)


def run(algo: Algorithm, data: Tensor, points: list[int], write: Callable[[Line], None]) -> None:
    """Run algo over data, calling write(line) at each log point.

    algo: a submission's algorithm (harness/api.py). data: the stream up to the run's end, a uint8 tensor.
    points: byte counts in rising order; those past the end of data are left out.
    """
    end, flops_per_update = len(data), algo.cost()['flops_per_update']
    points = [p for p in points if p <= end]
    done = 1                                                               # bytes coded so far: byte 0, at 8 bits
    total = torch.tensor(FIRST_BYTE_BITS, dtype=torch.float64, device=data.device)
    flops = 0.0

    def log(until: int, per_byte: Optional[Tensor] = None, n: int = 1) -> None:
        """Write the points up to `until` bytes. per_byte: the bits of the bytes after `done`, n of them an update."""
        while points and points[0] <= until:
            p = points.pop(0)
            extra = per_byte[:p - done].sum() if per_byte is not None else 0.0
            write(Line(bytes=p, bits=float(total + extra), flops=flops + flops_per_update * (p - done) / n))

    log(done)
    while done < end:
        n = algo.next_n()
        m = min(n, end - done)                                             # targets that are in the data
        chunk = data[done - 1:done + m].long()                             # the byte before, then the m targets
        if m < n:
            chunk = F.pad(chunk, (0, n - m))                               # the end is inside this update: zeros after
        x, y = chunk[:-1], chunk[1:]
        logits = algo.predict(x)
        per_byte = bits(logits, y)[:m]                                     # scored before the submission learns from y
        log(done + m, per_byte, n)
        if m < n:
            break                                                          # the end fell inside this update
        algo.learn(y)
        total, flops = total + per_byte.sum(), flops + flops_per_update
        done += n
